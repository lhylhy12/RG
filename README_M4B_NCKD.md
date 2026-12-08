# M4-B + NCKD：三分之一 MFNet，P-Clean，400轮

全量 MFNet、M4-B纯CE、300轮的新实验使用 `configs/mfnet_m4b_full_pclean_300.json`，运行命令见 [README_M4B_FULL.md](README_M4B_FULL.md)。本页仍为三分之一数据的NCKD对照。

## 2026-12-08 用户回传结果

用户回传的同一三分之一数据评估中，纯CE使用best ep350，NCKD使用best ep300。NCKD相对纯CE的val缺失均值提高0.6105个百分点（47.2210→47.8315），test缺失均值下降0.3970个百分点（47.7281→47.3311）；test Clean提高0.5421个百分点，test白天/夜间缺失均值分别变化-0.8565/+0.6103个百分点。当前单次对照尚未展示总体测试缺失鲁棒性的提升。

完整对照及来源限制见 [结果分析](reports/m4b_nckd_third_comparison_20261208.md)，原始数值转录见 [结构化记录](reports/m4b_nckd_third_user_reported_20261208.json)。以下实现和CPU检查说明保留开发完成时的状态；服务器训练产物尚未在本地独立核验。

在当前 `RGF-CMX` 分支给M4-B新增可选训练损失。原纯CE配置 `configs/mfnet_m4b_third_pclean_400.json` 保留，不覆盖已有输出。本次未同步或启动服务器训练，未安装/修改环境。

## 本次固定配方

每张P-Clean成对图像仍只编码一次RGB、一次Thermal，同时得到F/R/T三路logits：

`L = CE_F + 0.5 CE_R + 0.5 CE_T + alpha(e) * (NCKD_R + NCKD_T) / 2`

- 教师：同次 **train-mode** 融合logits的detach；没有第二次teacher forward，没有EMA，也不切eval再切train。它与之前eval-clean教师协议不同。
- 学生：独立RGB、Thermal分支。只加纯NCKD，没有TCKD或特征损失。
- 教师筛选：原始T=1 softmax下，预测等于GT且置信度严格大于0.5；ignore255完全排除。对选中像素，物理移除GT通道，再对其余8类以T=2计算 `T² * KL(teacher || student)`。
- 像素权重：GT=0背景为0.25，GT=1..8前景为4。每路损失用 **所有有效GT像素数** 做分母，不除以筛选数、前景数或权重和。
- NCKD采用DDP全局有效像素分母；本rank分子乘world_size以抵消DDP梯度平均。某rank没有选中像素仍参与同一collective并贡献可微零值。原P-Clean CE保持与纯CE基线一致。
- `alpha`最大0.5。用累计完成的epoch数计算：前20轮为0，第21～60轮线性增加；完成40轮为0.25，完成60轮为0.5。不是B1的Missing/Degraded分类型lambda；本实验仍只用P-Clean。
- 网络、优化器、几何增强和选模不改：400轮、seed12345、globalBS8、FP32/TF32、33步/轮，train261/val131/test131；每25轮val按缺失均值选best。
- 无新增参数、buffer或推理步骤，state_dict与纯CE版严格兼容，推理路由不变。KL/筛选/反传仍有额外训练时间和显存开销，不承诺固定倍率。GT-logit的直接NCKD梯度为0，不代表更新后GT输出不变，也不保证没有Person假阳性。

## 同步文件

基于已同步的M4-B版本，本次新增 `rgbt/nckd.py`、`configs/mfnet_m4b_third_pclean_nckd_400.json`、本说明；修改 `rgbt/m4b_cmx.py`、`rgbt/model.py`、`train_baseline.py`、`tools/eval_rgf_missing.py` 和项目文档。评估仍使用 `tools/eval_m4b_missing.py`，摘要会标记M4-B+NCKD并保留训练蒸馏设置。vendor不改。

若纯CE训练正在运行，保留它的输出和启动时代码版本；新实验使用独立输出目录，从相同ImageNet起点重训，不用纯CE best或测速last作为起点。

## 服务器命令

在已有rgbt-cmx环境中同步完整代码后：

```bash
cd /home/data/disk3/lhy/RGBT/RG
export PYTHONPATH="$PWD"
```

三轮 **启用NCKD** 测速（新配置的benchmark模式会令alpha=0.5，避免只测到前20轮的零权重路径；`run.json`会标记 `benchmark_nckd_active=true`）：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc_per_node=2 train_baseline.py \
  --config configs/mfnet_m4b_third_pclean_nckd_400.json \
  --data /home/data/disk3/lhy/RGBT/ir_seg_dataset_third_seed12345_v1 \
  --pretrained ../weights/mit_b2.pth \
  --output ../outputs/m4b_cmx_third_pclean_nckd_fp32_tf32_seed12345_benchmark3 \
  --benchmark-epochs 3
```

教师置信筛选数量随训练变化，早期测速仍不能精确代表后期耗时/显存。benchmark只供测速，不选模、不访问val/test图像，不作为正式实验权重。

正式400轮，保留正常20～60轮渐进启用：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc_per_node=2 train_baseline.py \
  --config configs/mfnet_m4b_third_pclean_nckd_400.json \
  --data /home/data/disk3/lhy/RGBT/ir_seg_dataset_third_seed12345_v1 \
  --pretrained ../weights/mit_b2.pth \
  --output ../outputs/m4b_cmx_third_pclean_nckd_fp32_tf32_seed12345_400ep_v1
```

训练结果目录：`/home/data/disk3/lhy/RGBT/outputs/m4b_cmx_third_pclean_nckd_fp32_tf32_seed12345_400ep_v1/`。

同一best的验证/测试：

```bash
for split in val test; do
  CUDA_VISIBLE_DEVICES=0 python tools/eval_m4b_missing.py \
    --data /home/data/disk3/lhy/RGBT/ir_seg_dataset_third_seed12345_v1 \
    --checkpoint ../outputs/m4b_cmx_third_pclean_nckd_fp32_tf32_seed12345_400ep_v1/best.pth \
    --split "$split" \
    --output "../outputs/eval_m4b_third_nckd_400ep_best_${split}_v1"
done
```

单独新目录写JSON、CSV和文本，含Clean/RGB-only/Thermal-only、缺失均值、昼夜及JSON逐类IoU；test不选模。恢复正式NCKD训练沿用启动时代码及配置，在正式命令后追加 `--resume ../outputs/m4b_cmx_third_pclean_nckd_fp32_tf32_seed12345_400ep_v1/last.pth`。

## 日志与已做的必要检查

常规step行增加当前rank的 `nckd`（加权前）和 `alpha`。epoch的 `distillation` 字段记录跨rank平均的CE_F/CE_R/CE_T、NCKD、alpha、加权NCKD，以及全局选中像素数/有效像素数。前20轮不计算教师筛选，`teacher_selected_fraction=null`，不把它误报成真实筛选率0。原 `rank0_mean_loss` 仍为rank0总loss均值。

CPU检查通过：逐像素C−1类KL参考公式；直接教师/融合头蒸馏梯度为空；学生GT-logit直接梯度精确为0；ignore255、空筛选集与全ignore的NCKD为有限零；模拟不等有效像素及空mask rank后，DDP平均梯度与全局batch参考一致。实际M4-B启用KD前反传有限，每路编码一次，9层BN各更新一次；初始化、参数数目57,602,459、state_dict和推理输出与纯CE版一致，alpha=0时CE完全一致。没有新增测试文件或逐轮审计；真实CUDA/DDP训练、开销和精度尚待运行。
