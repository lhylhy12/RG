# M4-B：全量 MFNet，P-Clean，300轮

独立单模200轮 + 三臂及CE续训100轮的新阶段见 [README_M4B_STAGED.md](README_M4B_STAGED.md)。本页保留端到端300轮工程基线。

在本地 `RGF-CMX` 分支新增 `configs/mfnet_m4b_full_pclean_300.json`，使用此前已跑通的 M4-B 纯 CE 实现。网络与原三分之一数据纯 CE 实验一致，训练预算改为300轮，数据参数改为完整整理数据集。本次仅准备本地文件，服务器训练由用户执行。

## 配置与数据

- M4-B：独立双 MiT-B2、独立 GN MLP256 单模态头、四个原版并行 FFM 和 MLP512 融合头。双卡训练融合侧使用 SyncBN。
- P-Clean，损失 `CE_F + 0.5 CE_R + 0.5 CE_T`；本配置为纯 CE。
- 从同一份 ImageNet `mit_b2.pth` 初始化双编码器，重新开始训练。
- 300轮、seed12345、global batch8（双卡每卡4）、FP32、TF32开启、AdamW lr6e-5、weight decay0.01、warmup10轮、poly0.9；沿用原几何增强与数据加载设置。学习率按300轮的总步数衰减。
- 服务器数据使用 `/home/data/disk3/lhy/RGBT/datasets/MFNet`，包含 `manifest.json`、`RGB/`、`Thermal/`、`Label/`。完整划分为 train784 / val392 / test393；“全量”指使用全部官方训练划分，val/test仍独立。
- 按当前采样公式 `784 // 8 + 1 = 99` 步/轮，300轮共29,700次计划更新。每轮792个采样位置，来自784个训练样本加8个补齐位置。
- 每25轮在val392上按 `(RGB-only + Thermal-only) / 2` 的overall mIoU选 `best.pth`，包括最终第300轮。`checkpoint_start_epoch=250`控制额外周期存档，不限制best从哪一轮开始选择。训练不读取test图像。

## 同步与正式训练

若服务器 `RG` 仍是刚完成三分之一 M4-B 评估的同一代码版本，本次只需同步新增配置 `configs/mfnet_m4b_full_pclean_300.json`；本说明用于保存运行命令。模型、训练入口及评估脚本复用现有版本。

在服务器已有 `rgbt-cmx` 环境中，按空闲情况替换卡号：

```bash
cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx
export PYTHONPATH="$PWD"

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc_per_node=2 train_baseline.py \
  --config configs/mfnet_m4b_full_pclean_300.json \
  --data /home/data/disk3/lhy/RGBT/datasets/MFNet \
  --pretrained ../weights/mit_b2.pth \
  --output ../outputs/m4b_cmx_full_pclean_fp32_tf32_seed12345_300ep_v1
```

该命令直接进行正式300轮训练。输出目录中的 `run.json` 应记录 `split_sample_counts` 为 train784 / val392 / test393、`steps_per_epoch=99`、`planned_updates=29700`。数据路径决定实际划分，务必使用上述完整数据目录。

结果目录保存 `best.pth`、`last.pth`、`epochs.jsonl`、`run.json` 与 `timing_summary.json`。若需要断点续训，保持本次代码、配置、数据及双卡进程数一致，在上面的正式训练命令末尾追加：

```bash
  --resume ../outputs/m4b_cmx_full_pclean_fp32_tf32_seed12345_300ep_v1/last.pth
```

## 验证和测试

训练完成后，用同一个val所选best依次评估val392和test393：

```bash
for split in val test; do
  CUDA_VISIBLE_DEVICES=0 python tools/eval_m4b_missing.py \
    --data /home/data/disk3/lhy/RGBT/datasets/MFNet \
    --checkpoint ../outputs/m4b_cmx_full_pclean_fp32_tf32_seed12345_300ep_v1/best.pth \
    --split "$split" \
    --output "../outputs/eval_m4b_full_300ep_best_${split}_v1"
done
```

评估为FP32/TF32、BGR、原分辨率单尺度、无翻转，输出Clean、RGB-only、Thermal-only及缺失均值，并保留昼夜、逐类IoU、混淆矩阵的JSON、CSV与文本。评估输出目录应为空；重复评估可将目录末尾 `_v1` 换为 `_v2`。

## 本地核验与比较范围

本地完整MFNet清单已确认train784 / val392 / test393。配置与原三分之一纯CE配置仅 `protocol`、`purpose`、`epochs` 不同，复用原模型和训练实现。本次不启动本地或服务器训练。

全量300轮与此前全量RGF的400轮、CMX+B1的500轮预算不同；本次结果可以列出比较，但不能把差异全部归因于模型结构。三分之一数据结果另见 [M4-B原实验](README_M4B.md) 和 [NCKD对照](README_M4B_NCKD.md)。
