# RGF-CMX：独立双编码器、共享单流头、区域门控融合

本方案在main分支实现，未引入BSR分支。模型名暂记`RGF-CMX`，入口沿用`train_baseline.py`，由新配置`configs/mfnet_rgf_pclean_400.json`选择。原CMX配置默认仍构建原CMX，vendor源码未修改。

## 模型与训练

- 双MiT-B2严格独立，每路用同一份`mit_b2.pth`初始化。FRM/FFM从新模型删除，无闲置可训练参数。
- 每路四尺度各自投影为256维：Conv1×1无bias、GN16、GELU。
- 两路共享一个原版MLP256单流解码头，GN16，无BN。实现把R/T沿batch维合并，调用一次共享解码头；GN不跨样本混合统计量。
- 每尺度区域softmax门控，加零初始化的Conv1×1拼接残差。独立融合解码头MLP512、GN32。零残差只保证初始是门控加权和，不保证Clean分数不下降。
- 每张P-Clean图像一次RGB编码、一次Thermal编码，计算三路任务损失`CE_F + 0.5CE_R + 0.5CE_T`。两路单流GT相同，因此合并2B后的单个CE等价于这两项加权单流CE。
- 推理沿用逐通道空间std取最大值的缺失判定。单路缺失只执行存活的编码器/投影和共享单流头；两路皆常量时报错。该启发式会把有效的空间常量图也判为缺失。
- 只实现P-Clean；本次不实现B1。未来缺失增强不能直接复用当前完整配对损失，需要另接有效样本mask及DDP全局归一化。

默认400轮、batch8、99步/轮，共39600步；seed12345、AdamW6e-5、WD0.01、warmup10轮、poly0.9，保留新base的BGR/OpenCV几何增强。FP32，训练/验证/测试均开启TF32。persistent workers开启，每rank4个worker。**不使用FP16/AMP，不修改虚拟环境。**

这是ImageNet起点的全参联合训练；之前BSR-T1是冻结分割底座且无融合CE，不能称完全相同协议。若作严格结构消融，应对齐初始化、优化范围、损失、预算和精度。TF32开启后也应在结果中明确标注。

## 双卡运行

使用你已有能运行CMX的终端环境，先同步新增/修改文件，以下卡号按实际空闲卡替换：

```bash
cd /home/data/disk3/lhy/RGBT/RG
export PYTHONPATH="$PWD"
```

三轮测速（不跑额外val/测试）：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29543 train_baseline.py \
  --config configs/mfnet_rgf_pclean_400.json \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/rgf_cmx_pclean_fp32_tf32_seed12345_benchmark3 \
  --benchmark-epochs 3
```

正式400轮，从ImageNet重新开始，不恢复测速权重：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29543 train_baseline.py \
  --config configs/mfnet_rgf_pclean_400.json \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/rgf_cmx_pclean_fp32_tf32_seed12345_400ep_v1
```

只进行正常的选模验证：每25轮和最终轮评val392，按两种缺失的overall mIoU均值选`best.pth`；同时记录Clean、RGB-only、Thermal-only及昼夜/逐类IoU。指标沿用新base的上游nanmean，排除零并集类别。验证复用独立编码特征得到三路预测，减少重复编码；模型实际推理接口保留自动缺失路由。训练不访问test图像，不做逐轮参数hash或额外审计。

沿用现有last断点和周期保存方式。恢复时，在相同训练命令后增加`--resume ../outputs/rgf_cmx_pclean_fp32_tf32_seed12345_400ep_v1/last.pth`。

## 固定best的val/test评估

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_rgf_missing.py \
  --data ../datasets/MFNet \
  --checkpoint ../outputs/rgf_cmx_pclean_fp32_tf32_seed12345_400ep_v1/best.pth \
  --split val --output ../outputs/eval_rgf_cmx_400ep_best_val_v1

CUDA_VISIBLE_DEVICES=0 python tools/eval_rgf_missing.py \
  --data ../datasets/MFNet \
  --checkpoint ../outputs/rgf_cmx_pclean_fp32_tf32_seed12345_400ep_v1/best.pth \
  --split test --output ../outputs/eval_rgf_cmx_400ep_best_test_v1
```

输出`missing_eval_summary.json`（含逐类IoU/混淆矩阵）、`.csv`和`source_summary.txt`。不扫描test挑权重。

本地仅做必要的CPU前向/反传检查：两路预训练各332项、总664项完整加载；零残差初始化、无BN、三路形状、加权CE、两种缺失填充和单路跳过另一编码器均通过。全部可训练参数有梯度。参数量51,592,602。没有增加测试文件/审计流程，没有安装环境或启动服务器；CUDA/DDP速度与显存仍以三轮实测为准，不能根据参数量保证比冻结T1更快。

同步文件：修改`rgbt/model.py`、`train_baseline.py`；新增`rgbt/rgf_cmx.py`、`rgbt/rgf_eval.py`、`configs/mfnet_rgf_pclean_400.json`、`tools/eval_rgf_missing.py`。

## 后续B1训练

已新增独立`configs/mfnet_rgf_b1_400.json`，复用原B1的50%Clean/20%Missing/30%Degraded配方；按模态可用性计算分支CE，不加蒸馏。原P-Clean配置及路径保留。完整同步文件、测速、400轮训练与val/test命令见[README_RGF_B1.md](README_RGF_B1.md)。
