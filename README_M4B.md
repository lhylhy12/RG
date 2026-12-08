# M4-B：三分之一 MFNet，P-Clean，400轮

全量 MFNet、纯 CE、300轮的新实验使用 `configs/mfnet_m4b_full_pclean_300.json`，训练及验证/测试命令见 [README_M4B_FULL.md](README_M4B_FULL.md)。本页保留原三分之一数据实验。

在 `RGF-CMX` 分支新增独立模型选择，不覆盖 RGF P-Clean / RGF+B1 配置。原始数据集、已划分子集和虚拟环境均不修改。本次只完成本地代码与必要CPU检查，未同步代码或启动服务器训练。

## 实现与协议

- 两路独立 MiT-B2，RGB/T 都完整加载同一份 ImageNet `mit_b2.pth`；删除 FRM，不走原 backbone 的融合前向。
- 每路直接输出 `[64,128,320,512]` 原始四尺度特征。没有外部 Proj，也没有共享 D_sep；独立 `D_R/D_T` 均为原 MLPDecoder、embed_dim=256、GN16。
- 保留原版四个 FFM，各自融合对应尺度的 R/T 特征，输出供独立 MLP512 融合头使用。融合结果不回写任何编码器 stage。FFM和融合头保留BN，共9层；双卡自动转为SyncBN，单模态头仍为GN。
- 每张几何增强后的成对图像只编码一次RGB、一次T，同时训练三路：`CE_F + 0.5 CE_R + 0.5 CE_T`，ignore255。不加B1、不丢模态、不加蒸馏。
- 400轮，FP32 / TF32=True，global batch8（双卡每卡4），seed12345，AdamW6e-5 / WD0.01，warmup10轮 / poly0.9；沿用BGR/OpenCV几何增强。新模块使用各模块构造初始化；不是从已训练CMX/RGF/BSR分割权重微调。
- 三分之一数据为train261 / val131 / test131；按现有采样公式 `261//8+1=33` 步/轮，每轮264个采样位置，共13200步，不是原完整集99步/轮。
- 每25轮及最终轮验证val131，按 `(RGB-only + Thermal-only)/2` 的overall mIoU选 `best.pth`。训练不读取test图像；同一best再分别评val和test。零并集类别沿用上游nanmean排除。
- 推理沿用逐通道空间std守卫，兼容normalized-zero和raw-black：缺T只走RGB编码器+D_R，缺RGB只走T编码器+D_T；两路正常才走融合。两路都为空时报错；空间常量的有效图像也可能被该启发式视为缺失。评估复用独立特征得到三路等价预测，减少重复编码。

## 同步文件

本次新增：`rgbt/m4b_cmx.py`、`configs/mfnet_m4b_third_pclean_400.json`、`tools/eval_m4b_missing.py`、本说明。

本次修改：`rgbt/model.py`、`train_baseline.py`、`tools/eval_rgf_missing.py`、`rgbt/rgf_eval.py`（注释）、`README_运行说明.md`、`project_rgbt.md`。其中训练入口已有尚未提交的RGF+B1改动，请将其依赖的 `rgbt/b1_official.py` 与RGF/B1文件一起保留，不要回退覆盖。没有改vendor。

## 服务器命令

使用现有可运行CMX的环境，先把代码同步至服务器RG；以下卡号按空闲情况替换。所有输入和输出均在 `/home/data/disk3/lhy/RGBT` 内。

```bash
cd /home/data/disk3/lhy/RGBT/RG
export PYTHONPATH="$PWD"
```

三轮测速（只测速，不选模、不额外跑val/test）：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc_per_node=2 train_baseline.py \
  --config configs/mfnet_m4b_third_pclean_400.json \
  --data /home/data/disk3/lhy/RGBT/ir_seg_dataset_third_seed12345_v1 \
  --pretrained ../weights/mit_b2.pth \
  --output ../outputs/m4b_cmx_third_pclean_fp32_tf32_seed12345_benchmark3 \
  --benchmark-epochs 3
```

正式400轮，从ImageNet重新开始，不恢复测速权重：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc_per_node=2 train_baseline.py \
  --config configs/mfnet_m4b_third_pclean_400.json \
  --data /home/data/disk3/lhy/RGBT/ir_seg_dataset_third_seed12345_v1 \
  --pretrained ../weights/mit_b2.pth \
  --output ../outputs/m4b_cmx_third_pclean_fp32_tf32_seed12345_400ep_v1
```

输出为 `/home/data/disk3/lhy/RGBT/outputs/m4b_cmx_third_pclean_fp32_tf32_seed12345_400ep_v1/`，包括 `best.pth`、`last.pth`、`epochs.jsonl`、`run.json`、`timing_summary.json`；保留现有周期权重机制。run.json记录数据根目录、261/131/131数量、每轮33步、两路预训练覆盖及精度。若中断，沿用启动时的代码和配置，在正式命令末尾增加 `--resume ../outputs/m4b_cmx_third_pclean_fp32_tf32_seed12345_400ep_v1/last.pth`。

训练完成，验证集评估：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_m4b_missing.py \
  --data /home/data/disk3/lhy/RGBT/ir_seg_dataset_third_seed12345_v1 \
  --checkpoint ../outputs/m4b_cmx_third_pclean_fp32_tf32_seed12345_400ep_v1/best.pth \
  --split val \
  --output ../outputs/eval_m4b_third_400ep_best_val_v1
```

同一个best，测试集评估：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_m4b_missing.py \
  --data /home/data/disk3/lhy/RGBT/ir_seg_dataset_third_seed12345_v1 \
  --checkpoint ../outputs/m4b_cmx_third_pclean_fp32_tf32_seed12345_400ep_v1/best.pth \
  --split test \
  --output ../outputs/eval_m4b_third_400ep_best_test_v1
```

两份评估均输出 `missing_eval_summary.json`（含昼夜、逐类IoU和混淆矩阵）、`missing_eval_summary.csv`、`source_summary.txt`。输出目录需新建；不根据test重新挑权重。

## 已完成的必要检查

CPU真实MiT-B2/FFM前向与反传通过：两路ImageNet各332项、共664项加载；三路输出与1/0.5/0.5 CE；全部可训练参数梯度有限；9层融合BN每步各更新一次；单头参数独立；两种缺失填充及混合batch路由能跳过另一编码器/融合；BN与SyncBN状态严格兼容。参数57,602,459。另用少量真实原图核对三路评估函数和指标可序列化，命令行入口可加载；这些随机初始化CPU检查不作为实验分数。服务器仅只读确认子集目录和数量；CUDA/DDP训练、显存和速度以三轮测速为准，没有添加额外逐轮审计或修改环境。

子集分数不能直接与此前全量训练的RGF/CMX+B1分数当作公平胜负对照。

## 可选NCKD对照

新增独立 `configs/mfnet_m4b_third_pclean_nckd_400.json`，复用同次融合logits蒸馏到R/T单流头，无额外编码前向或推理参数。本页纯CE配置与输出保留。NCKD参数、启用蒸馏的测速、正式训练和val/test命令见 [README_M4B_NCKD.md](README_M4B_NCKD.md)。
