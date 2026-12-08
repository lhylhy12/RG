结论：**M4-B 值得做小规模结构筛选，OM-ST 可以先在现有 A 上验证；BSR-T2 暂列第二优先级。当前证据不支持指定精度、保留 RGB/Clean、55% 加速或“无夜间 Person 幻觉”的保证。** 本次为 same-family / provisional 审阅，不是独立方法验证；没有修改代码、训练或访问服务器。

1. **先纠正证据口径。** 实读结果 JSON 后，确认 val/test 都是 epoch225，同一 checkpoint；Clean 为 **60.8910 / 57.2379**，RGB-only 为 **59.7090 / 53.7406**。但是该文件实际没有 `thermal_only` 或缺失均值字段，因此 T48.9441/50.5875、mean54.3265/52.1640 只能标作提案提供值，不能说由这份快照独立核验。`52.07` 在所搜本地材料中仅见于提案，没有独立单模态实验来源。CMX+B1 的55.4004身份也未落实。因此 `(59.7+53)/2=56.35` 只是正确算术，不是结果预测，更不能与来源不明或不同 split 的55.40建立胜负关系。[结果文件](F:/RGBT/RGBT_CMX/reports/rgf_pclean_val_test_epoch225_verified_20261207.json)

2. **现有问题并不能归因于共享头或统一“RGB失效”。** 混淆矩阵显示 RGB 白天 bump 的 IoU 从60.94跌到0.038，但 GT像素也由315399降为22782，其中22748被预测为背景；与此同时 car基本稳定、person和bike上升。整体guardrail下降主要应查看夜间，白天两split都没有该类GT。它们支持“类别与split间差异显著”，不证明共享decoder干扰，更不证明换头就能改善。若采用提案给出的T值，test的R−T差仅3.15点，远小于val约10.76点，更不能把val差距当成稳定机制。

3. **M4-B结构可行，但一次改变了多个因素。**
   - 当前A的两个编码器已经独立、没有FRM写回；拆分 `D_sep` 可消除单模态解码参数的直接共享，但不能保证共享原来有害。融合损失仍反传两个编码器；独立头并不“锁住”RGB。
   - 移除 `Proj_R/T` 是移除一层 `Conv+GN+GELU`，**不是消除压缩**：raw MLP256仍有四个 `C_s→256` 线性映射，其中320/512仍压到256；原64/128→256反而是扩维。
   - 原CMX的FFM输出本来不回写下一stage，真正的前向跨模态写回来自FRM。B采用“raw独立金字塔→FFM→融合头”合理，但FFM在原CMX接受的是FRM后的特征，不能保证移植后恢复58.5。
   - 当前A没有任何BN。原FFM每层2个BN，四层8个，加融合头1个：**9仅在两个单头用GN时成立；默认两个DecoderHead还会再加2个，合计11。** P-Clean可避免人为缺失/退化混合进入这些BN，却不是修复A已有的BN漂移，因为A根本没有BN。[RGF实现](F:/RGBT/RGBT_CMX/rgbt/rgf_cmx.py)、[FFM实现](F:/RGBT/RGBT_CMX/vendor/cmx/models/net_utils.py)、[Decoder实现](F:/RGBT/RGBT_CMX/vendor/cmx/models/decoders/MLPDecoder.py)

4. **覆盖率与速度卖点需改写。** A的P-Clean已对每个样本训练F/R/T三个任务；当前B1按可用性计算损失，单头期望覆盖90%，融合头覆盖80%，其中退化样本也参与，10%只是某一种missing事件的概率。A已经在缺失推理跳过死编码器和融合路径，因此这个机制不是B新增。父代理的本地计数给出B约57.60M参数、A约51.59M；参数量不能推导延迟，55%需要明确参照模型及实测。[B1配置](F:/RGBT/RGBT_CMX/configs/mfnet_rgf_b1_400.json)、[可用性标记](F:/RGBT/RGBT_CMX/rgbt/b1_official.py)

5. **OM-ST的低成本理由成立，但数学保证不成立。** A已经同次生成融合及两路单模态logits，因此**A和B都能零额外编码器前向、零新增推理参数地做此蒸馏**。KL、mask和反传仍有时间与内存成本，不能先写1.0×。

   对严格排除GT类的NCKD，数学上
   \[
   \partial L/\partial z_y=0,\qquad
   \partial L/\partial z_j=\tau(q_j^S-q_j^T),\ j\ne y.
   \]
   但在GT为背景的夜间像素，person属于非GT类：teacher若高估person，这个梯度会提高student的person logit。共享参数更新还会间接改变GT输出。因此“无幻觉”推论错误。`detach`只阻止该KL通过teacher输出反传，不冻结模型、BN状态或随机层；现有decoder有Dropout，编码器有DropPath，B还可能有BN，故同次train-mode teacher不同于先前eval-clean mentor。分割实现需按有效像素计算并排除255，不能直接照搬分类版的batch归一化。[DKD原论文](https://arxiv.org/html/2203.08679v2)、[作者实现](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/DKD.py)

6. **BSR-T2是warm-start工程候选，不是“完美科学对照”。** 它继承500epoch分割底座及400epoch T1经历，再加200–300epoch；若这些前阶段用全量train，后续在1/3子集微调也不具有与ImageNet起点A/B相同的数据暴露。预算应报告额外微调成本和完整管线成本。0.2×LR只是启发式，解冻后没有保留Clean的机制保证。

   我读取的`99c5e26:rgbt/bsr_cmx.py`还显示：`train()`无条件令base回到eval；训练`forward(label)`只计算两单路CE。T2不能只改`requires_grad`和LR，必须明确训练mode及融合损失。`forward_all`仅复用stage1，随后FRM融合轨迹和Comp单流轨迹分别执行stages2–4，所以三头联合训练存在额外阶段计算。FRM、Comp、初始化、训练阶段、BN、增强和预算同时变化，不能将差值归因于FRM。

最小有用计划建议：

- **第一轮仅A与B、均不加KD。** 都从同一ImageNet权重开始，用既有train261/val131，固定P-Clean、`.5/.5`、seed、精度、几何、更新预算及选模规则；首轮不同时改为`.5/.8`。使用同样的短程预算筛选，仍明显上升的曲线不能用来判最终上限。按val缺失均值选模，同时报告同一checkpoint的Clean/R/T、昼夜逐类结果及训练时间；不拿full-train A对subset-train B，也不据test继续调参。
- **第二轮只给保留候选增加一次匹配的NCKD实验。** 温度、权重和warmup预先固定，先证明“相对该候选CE基线有用”。若要声称B特有的蒸馏优势，再补A+KD；现阶段不必启动整个矩阵。
- 若需要论文中的“共享头干扰”因果表述，再补**仅拆D_sep、保留原投影/融合/GN**的控制；否则只能称B为整体结构改进。
- **BSR-T2后置。** 可单列为继承已有训练成果的实用路线，待A/B方向明确后再决定是否值得承担其额外实现与算力成本。
