# M4-B、BSR-T2 与同次前向 NCKD 方案审阅

日期：2026-12-07。当前分支 RGF-CMX。本轮仅阅读代码、核对已有服务器报告、做模块参数计数与研究讨论；没有实现新架构、启动/停止训练、修改环境或服务器文件。现有未提交 B1 工作保留。

审阅采用 research-review：新鲜 Codex reviewer 请求模型 gpt-6-astra、ultra；实际服务模型/effort 未回报。review_independence=same-family，acceptance_status=provisional。这是研究建议，不是实验或方法已通过验证。

## 结论

M4-B 的接线可行，值得作为结构候选；不支持“保住 RGB 上限”“Thermal 必涨”“恢复 Clean”“55% 加速”的预先保证。先完成无蒸馏、对称任务权重的共同预算比较。相同前向融合到单流的 NCKD 也适用于现有 M4-A，可以独立验证。BSR-T2 作为继承现有训练成果的工程路线后置，不是隔离 FRM 效果的科学对照。

## 已核实结果与诊断

单位为 mIoU 百分数；缺失均值=(RGB-only+Thermal-only)/2。

| 模型/权重 | split | Clean | RGB-only | Thermal-only | 缺失均值 |
|---|---|---:|---:|---:|---:|
| RGF P-Clean best，epoch225 | val392 | 60.8910 | 59.7090 | 48.9441 | 54.3265 |
| 同一 RGF 权重 | test393 | 57.2379 | 53.7406 | 50.5875 | 52.1640 |
| CMX+B1 epoch500 | val392 | 61.2901 | 57.8183 | 52.9825 | 55.4004 |
| 同一 CMX+B1 权重 | test393 | 58.3251 | 53.8462 | 52.3933 | 53.1198 |

RGF：400epoch、FP32/TF32=True、P-Clean、按 val_missing_only_mean 选 best。CMX+B1：500epoch、FP32/TF32=False、50%Clean/20%Missing/30%Degraded、固定 epoch500。上述不是统一训练预算/选模方式的结构消融。

RGF证据：reports/rgf_pclean_val_test_epoch225_verified_20261207.json，源为服务器 outputs/eval_rgf_cmx_400ep_best_{val,test}_v1/missing_eval_summary.json 与 run.json。
CMX+B1证据：reports/cmx_b1_ep500_verified_20261207.json，源为 outputs/eval_cmx_base_b1rob_ep500_{val,test}_missing_v1/missing_eval_summary.json。每行 checkpoint 明确为 mfnet_b2_official_b1rob_fp32_seed12345_v1/epoch_500.pth，run.json 确认 strong_augment 与500epoch。此前仅按命令顺序推定的身份，现在已由原始报告核实。

提案把 val 的 RGB59.7/T48.94 与 test 的 Clean57.24 放在同一性能预期中。应按 split 分开讨论。独立 Thermal52.07 在本次可读材料中未找到对应实验记录，不能作为已验证下限。

RGB val→test 并非所有类别同步下降：overall guardrail38.02→9.08，对总9类宏平均下降贡献约3.22pp；白天 bump60.94→0.04、color_cone77.46→32.03、car_stop57.46→34.06。白天car89.78→89.32，person66.20→69.05、bike55.21→71.20。白天bump GT像素315399→22782，其中test的22748被预测成背景。两个split昼夜数量相近，不能仅解释为夜间更多。证据支持类别/场景组成与泛化差异，尚不能证明共享decoder或投影导致失败。test R−T仅3.15pp，远小于val10.76pp。

## M4-B 接线与需要修正的解释

- 双 MiT-B2 独立生成金字塔，再并行 FFM 融合，不通过 FRM 回写编码器，这一结构成立。独立 D_R/T 消除了解码参数直接共享，但融合 CE 仍反传两个编码器；不能锁定 RGB 精度，也不能保证优于独立训练的单模态模型。
- 移除外部 Proj_R/T 不是消除全部压缩。原 MLPDecoder 仍有四个 C_s→256 的线性映射，320/512依然降维，64/128则升维。可以检验是否不需要外部 Conv+GN+GELU，但不应声称零投影瓶颈。
- FFM 的原实现输入来自 FRM 后的特征；改接原始独立金字塔需要重新训练，不能认为取回相同模块就会恢复原CMX分数。
- 当前 RGF 全网没有 BN。四个原版 FFM 共8个BN，融合解码头1个BN。若两个单模态头沿用默认BN，则总计11个；只有单头明确用GN时才是9个。P-Clean避免人为missing/退化混合进入BN，但不能消灭自然昼夜差异、小batch或train/eval统计差异。为延续A的归一化习惯可使用GN；若保留原FFM的BN/SyncBN，应将归一化变化一并记录，不能说是在修复A已有BN漂移。
- 当前 RGF P-Clean 已对每张图同时训练F/R/T。RGF+B1每路单头在模态可用时训练，期望覆盖90%=50%Clean+30%Degraded+10%对应单模态；融合头覆盖80%，跳过missing。“B1单头只训练10%”不符合现有实现。裸CMX+B1没有独立单头。
- 缺失推理跳过死编码器和融合路径，在现有RGF已经实现，不是B新增优势。CPU模块计数：候选B约57,602,459参数，A为51,592,602；不能用参数量推导延迟或55%加速。

代码依据：rgbt/rgf_cmx.py、rgbt/b1_official.py、vendor/cmx/models/net_utils.py、vendor/cmx/models/decoders/MLPDecoder.py。

## 同次前向 NCKD

现有A和候选B均可使用 sg(logits_F) 对 logits_R/T 蒸馏，零额外编码器前向、零新增推理参数；KL、mask、保存张量与反传仍有训练成本，时间/显存必须实测。

建议与结构改动分开。固定T=2、ignore255、教师正确/置信掩码和warmup；在CE对照上增加一个预先固定的蒸馏权重。P-Clean不具有Missing/Degraded训练样本类别，不应机械沿用那两类样本的lambda。可写为：
L=CE_F+0.5CE_R+0.5CE_T+beta(t)*(NCKD(sg(F),R)+NCKD(sg(F),T))/2。
是否采用前景加权应固定并明确归一化口径，不按test反馈反复调整。

严格排除GT类时 dL_NCKD/dz_GT=0 成立，但不等于没有Person幻觉：GT=background时，Person属于非目标类；即使教师背景正确且置信度>0.5，其非目标Person比例若偏高，仍会把学生Person logit抬高。共享参数更新也可间接改变GT输出。

detach仅阻断这项损失通过教师输出的反传，不冻结模型。train-mode同次教师仍受Dropout/DropPath及可能的BN批统计影响，与先前eval/no_grad的clean教师协议不同。应称在线融合→单流logit蒸馏；只用P-Clean不能据此声称已训练对合成质量退化鲁棒。

原始来源：[DKD论文](https://arxiv.org/html/2203.08679v2)、[作者实现](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/DKD.py)。

## BSR-T2 的定位

检查历史版本99c5e26:rgbt/bsr_cmx.py：T1构造时冻结base；train()无条件让base.eval()；训练forward(label)只算两路单模态CE。T2必须明确修改阶段模式、requires_grad、优化器参数组及融合CE，而非只改学习率。

只有stage1可以复用，随后融合FRM轨迹和单流Comp轨迹分别执行stage2–4。因此额外200–300epoch未必是耗时最低路线。0.2倍主体LR可作启发式设置，但没有Clean保底机制。其500epoch训练base+400epochT1初始化与ImageNet起点400epoch的M4-B不同；若前阶段用全量train，即使T2用1/3数据，也不能作为相同数据暴露的子集实验。它适合单列warm-start结果，不可将差值归因于FRM。

## 最小实验顺序与结果能支持的结论

1. 在已准备的train261/val131上比较A与无KD的B，均同一ImageNet起点、P-Clean、400epoch、TF32、seed、几何增强、更新预算和val选模规则；lambdaR=lambdaT=0.5。不要同时改成0.5/0.8。共同子集训练结果才能比较，不拿全量训练A对比子集B。
2. 若要验证“共享头干扰”，增加A_split：保留A的Proj、RGF与GN，仅把共享D_sep拆成两个同宽独立头。没有该对照，完整B好于A只支持整体配置改进，不能归因于某一个模块。
3. 结构候选固定后增加一次匹配NCKD对照。也可直接在现有A上先验证KD收益；不能把零额外前向称为B独占。若只对一个候选有效，只能声称该配置下有效。
4. 独立 RGB/T 模型仍是必要强对照：同输入预处理、同单路编码器/头、同ImageNet初始化、同训练图与优化预算；跨模态训练的单路结果优于此对照，才支持跨模态训练收益。胜过双模态补零不够。
5. BSR-T2后置，分列新增微调成本和完整训练管线成本。子集val筛选方向，test不用于继续选结构、权重或超参；保留方案再放完整数据。

成本：现有RGF P-Clean三轮测速steady32.7175s/epoch，400epoch约3.635h，排除验证/存盘且只适用于当次服务器。子集每轮33步，不直接线性承诺A/B耗时；B、A_split、KD、T2均未测速，不能写实测小时数。

## 审阅轮次与跟踪

首轮从代码与当时报告快照指出上述问题；当时快照缺T/mean及CMX+B1身份， reviewer将其标为未核验。随后只读查询服务器原始JSON，补齐字段与训练身份，第二轮明确撤回这两项未核验表述，核心建议不变。

完整审阅请求/原始答复及更正：.aris/traces/research-review/2026-12-07_m4b/。同族审阅仅为provisional，不构成方法有效性确认。

