# Messages appendix

Archived in receipt/send order. Later evidence correction in 002-evidence-correction.response.md supersedes the initial Thermal/CMX+B1 evidence-status statements.

## Message 1: /root/m4b_design_review → /root

已发现证据范围细节：实际读取 reports/rgf_pclean_val_test_epoch225_verified_20261207.json，val/test 顶层均只有 rgb_only、clean，无 thermal_only 或 missing_only_mean；因此该快照能独立核验 Clean/R 和混淆矩阵，不能独立核验 brief 中 T48.9441/50.5875 与 mean。需要在最终区分转述值与本地原始快照可验证值。全仓 rg 搜 52.07 仅命中 review_input，未找到独立 Thermal 基线主记录。

## Message 2: /root → /root/m4b_design_review

Local module count checked without training: original FFM total6,572,032 params, removed FRM10,019,848, FFMs8 BN + fusion decoder1 BN. If raw-pyramid independent heads use GN, M4-B total57,602,459 params versus RGF51,592,602. Default independent DecoderHead BN adds2 =>11 total rather than9. Timing not measured. Please include no speed/accuracy guarantee; no model implementation requested. Also emphasize existingA already allows same-forward fused-to-single KD, currentPclean eachmodality100% andB1 eachavailablehead90% expectation.

## Message 3: /root/m4b_design_review → /root

BSR 实码另有关键：99c5e26 rgbt/bsr_cmx.py 的 train() 无条件 self.base.eval()；训练 forward(label) 只算两单路 CE、没有 fused CE。所以 T2 不是 requires_grad_(True)+分组LR 即成，需显式重设训练 mode/损失。其 forward_all 只复用 stage1，随后 Clean 的 FRM 轨迹与单路 Comp 轨迹各算 stages2–4；训练 all-head 的算力不能按新 A/B 一次双编码估算。可作工程warm-start对照，不能称 FRM 的单变量科学消融。

## Message 4: /root/m4b_design_review → /root

NCKD原论文/原实现已查。可给明确反例：在 GT=background 的夜间像素，person 仍在非GT集合；若 fused teacher 的 q_person 高于 student，梯度 τ(qS−qT)<0 会把 student person logit 抬高。故 ∂L_NCKD/∂z_GT=0 不推出无person假阳性；共享参数还会间接改变GT logit。same-forward detach 仅阻该KL反传teacher输出，不冻结teacher参数/BN状态/Dropout/DropPath，和eval-clean mentor不同。
