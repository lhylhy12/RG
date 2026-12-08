# RGF-CMX + B1（400轮，无蒸馏）

在`RGF-CMX`分支上加入之前的B1增强。新配置为`configs/mfnet_rgf_b1_400.json`；原`mfnet_rgf_pclean_400.json`保留，仍走原P-Clean路径。模型参数和推理接口不变。

旧P-Clean若需要断点恢复，仍须使用它启动时的代码版本以满足现有code identity检查；本次B1按新目录、从ImageNet重新训练。

## 配方与损失

增强公式、参数及无状态随机规则复用`rgbt/augment.py`和提交`99c5e26`保存的原B1适配。几何仍使用RGF现有BGR/OpenCV翻转、缩放、裁剪及padding，不切回旧Pillow几何。

| 期望比例 | 操作 |
|---|---|
| 50% | Clean，仅原几何增强 |
| 10% | RGB-only，Thermal归一化后整路置零 |
| 10% | Thermal-only，RGB归一化后整路置零 |
| 15% | Global：RGB低光/噪声/方向模糊，或Thermal噪声/方向模糊 |
| 15% | Local：RGB眩光/局部遮挡，或Thermal局部遮挡 |

每次最多改变一路。上述是长期边际概率，不强制每batch固定配额。`strong_augment`完整参数写在配置中，取值与之前B1一致。

Clean和Degraded：三头CE。Missing：不运行已缺失的编码器，不运行融合头，只计算存活单流头CE。通过增强返回的R/T可用性标记控制训练，不靠std猜测缺失。

损失为`CE_F(both present) + 0.5*CE_R(R present) + 0.5*CE_T(T present)`。每项以**该头全局有效GT像素数**为分母，排除ignore255；DDP本rank用`world_size*local_sum/global_count`。某卡局部头为空时贡献0；全局头为空时也贡献0。单流头合并有效R/T样本只调用一次，但因两路有效像素数不一定相等，分别统计两路分子/分母，不能直接对2B取一个mean。

随机缺失可能使某rank整批缺同一路，因此仅B1训练启用`find_unused_parameters=True`。没有为保持静态图强行运行零输入编码器/融合头。原P-Clean训练路径不改；B1新增有效域归一化是为处理各卡/各头数量不一致。**不加教师前向、NCKD或其他蒸馏。**

400轮、batch8、99步/轮、39600步、seed12345、FP32/TF32开启、AdamW/学习率/几何/常驻worker/val选模均沿用RGF配置。每25轮验证Clean和两种缺失，按两缺失overall mIoU均值保存best。训练不读取test图像。

## 同步与启动

同步修改文件：`train_baseline.py`、`rgbt/rgf_cmx.py`、`rgbt/cmx_official.py`；新增文件：`rgbt/b1_official.py`、`configs/mfnet_rgf_b1_400.json`。

沿用当前环境，不安装或修改环境。选择空闲双卡；以下以0、1为例：

```bash
cd /home/data/disk3/lhy/RGBT/RG
export PYTHONPATH="$PWD"
```

先测速3轮：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29545 train_baseline.py \
  --config configs/mfnet_rgf_b1_400.json \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/rgf_cmx_b1_fp32_tf32_seed12345_benchmark3 \
  --benchmark-epochs 3
```

正式400轮，从同一ImageNet起点重新开始，不恢复P-Clean或测速权重：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29545 train_baseline.py \
  --config configs/mfnet_rgf_b1_400.json \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/rgf_cmx_b1_fp32_tf32_seed12345_400ep_v1
```

val/test使用同一个已按val选出的best：

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_rgf_missing.py \
  --data ../datasets/MFNet \
  --checkpoint ../outputs/rgf_cmx_b1_fp32_tf32_seed12345_400ep_v1/best.pth \
  --split val --output ../outputs/eval_rgf_cmx_b1_400ep_best_val_v1

CUDA_VISIBLE_DEVICES=0 python tools/eval_rgf_missing.py \
  --data ../datasets/MFNet \
  --checkpoint ../outputs/rgf_cmx_b1_fp32_tf32_seed12345_400ep_v1/best.pth \
  --split test --output ../outputs/eval_rgf_cmx_b1_400ep_best_test_v1
```

本轮仅本地接入：已检查原P-Clean预处理逐元素不变，256个合成增强样本的GT/健康流/置零及可用性标记一致；实际RGF CPU反传通过，含局部全Missing情况；CPU模拟两rank不等有效像素的梯度与全局参考相符。该模拟不等于CUDA/DDP实机验收。没有增加测试文件或逐轮审计，没有同步、启动或停止服务器任务。
