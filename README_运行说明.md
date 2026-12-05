# RGB-T CMX 基线与鲁棒性评测

## 当前本机路径（2026-12-03）

代码、整理数据、预训练权重现在分开放置：

```text
F:\RGBT\
├─ RGBT_CMX\       代码和实验记录
├─ datasets\       MFNet、FMB整理数据
└─ weights\        mit_b2.pth
```

从本机 `F:\RGBT\RGBT_CMX` 运行时，数据参数使用 `--data ../datasets/MFNet`（或FMB），预训练使用 `--pretrained ../weights/mit_b2.pth`。例如：

```powershell
python verify_data.py --data ../datasets/MFNet
python preflight.py --pretrained ../weights/mit_b2.pth
```

服务器也已采用同级布局：代码 `/home/data/disk3/lhy/RGBT/RG`，数据 `/home/data/disk3/lhy/RGBT/datasets`，预训练权重 `/home/data/disk3/lhy/RGBT/weights`。从RG运行时使用 `--data ../datasets/MFNet`、`--pretrained ../weights/mit_b2.pth`。训练与评测输出已移到代码目录外的 `/home/data/disk3/lhy/RGBT/outputs`（从RG使用 `../outputs`）；诊断的 `--checkpoint` 继续指向该次训练的best.pth，不因预训练目录移动而改变。数据与权重由命令行传入，无需改模型或配置。

本机整理数据和代码，训练由用户在 3×3090 服务器运行。当前建立可信基线与固定考卷，已完成MFNet基线训练及test/val的18项评测；本次已实现B1增强、早期静态解耦与空间门控，三组正式训练尚未运行。不生成任何压缩包。

## 两卡总BS8训练方案（既有命令与预期性能设置）

按用户2026-12-01的明确要求，使用GPU0、1，两个DDP进程，总BS8、每卡4；保留500轮×99步=49,500计划步、seed42、FP16、lr6e-5、warmup10轮和每25轮val选best。新协议和新输出目录独立记录，从ImageNet重新开始。

以下是本机配置的预期性能选项；已完成服务器训练的实际设置以该次run.json为准。配置为：cuDNN benchmark开启；CUDA matmul和cuDNN均允许TF32；关闭强制确定性算法限制；每卡4个DataLoader worker（共8个）、persistent_workers=True、prefetch_factor=2、pin_memory=True。worker使用spawn。没有额外解码缓存。

persistent_workers不会自动更新worker中dataset的epoch。新版EpochTaggedSampler将epoch随逻辑索引一起传给worker，确保常驻worker正确更新每轮样本顺序和增强。图像读取与随机Pillow缩放沿用原有方式。

先同步本机F盘项目的以下文件到服务器RG目录并保留层级：

- `train_baseline.py`
- `rgbt/data.py`
- `rgbt/launch.py`（新训练入口需要此文件，服务器若已有同版本可复用）
- `configs/mfnet_b2_seed42_2gpu_bs8_fast_v1.json`

服务器运行：

```bash
conda activate rgbt-cmx
cd /home/data/disk3/lhy/RGBT/RG
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_baseline.py \
  --config configs/mfnet_b2_seed42_2gpu_bs8_fast_v1.json \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1 \
  --verify-data
```

启动输出和run.json应显示world_size=2、per_gpu_batch=4、steps_per_epoch=99、planned_updates=49500，backends中benchmark与两项TF32为true，deterministic_algorithms=false，train_loader中num_workers=4、persistent_workers=true。训练使用SyncBatchNorm；训练中验证采用float32张量并允许TF32，实际后端已记录。最终eval_robust仍遵循其固定评测代码；各方法采用一致评测设置。

该模式不保证逐位复现；数据顺序、增强和受控退化仍使用固定种子。之前单卡测速使用旧后端与worker设置，不能把旧时间直接除以2当成新耗时。本机34项CPU回归通过，包含真实spawn worker跨epoch与逐像素一致性；两卡CUDA/NCCL实际速度与稳定性待服务器运行。旧单卡checkpoint不能直接按当前脚本跨卡数恢复，使用以上新目录重新开始。

## 先前单卡BS8正式基线配置（保留记录）

BS8三轮已完成：稳定74.36秒/轮、峰值allocated14.86GiB、初始1次AMP跳步后无新增；比BS2单轮减少约40%。第3轮mIoU23.53%处在warmup且更新次数较BS2少约4倍，不能作为最终精度比较。

当前选择单卡BS8、seed42、FP16、固定500轮、每25轮val选best，训练每轮99步，共49,500计划步。按实测估算训练加验证约10.53小时，存盘与负载波动另计。正式配置为 `configs/mfnet_b2_seed42_bs8_baseline_v1.json`，使用同一ImageNet起点和新输出目录，不恢复测速权重。

服务器可直接从已跑通的BS8测速配置生成同一正式配置并启动：

```bash
cd /home/data/disk3/lhy/RGBT/RG
python - <<'PY'
import json
from pathlib import Path
source = Path('configs/mfnet_b2_seed42_single_gpu_bs8_smoke.json')
cfg = json.loads(source.read_text(encoding='utf-8'))
cfg.update(protocol='cmx_b2_controlled_baseline_bs8_single_gpu_v1', epochs=500,
           purpose='formal MFNet baseline; single GPU BS8; fixed 500 epochs')
out = Path('configs/mfnet_b2_seed42_bs8_baseline_v1.json')
out.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
print('Created:', out)
PY

CUDA_VISIBLE_DEVICES=0 python -u train_baseline.py \
  --config configs/mfnet_b2_seed42_bs8_baseline_v1.json \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/mfnet_b2_bs8_seed42_baseline_v1 \
  --verify-data
```

这次不加benchmark-epochs或resume。第25轮将出现第一份val结果并保存检查点；提供该轮日志及输出目录run.json，核对训练身份和学习曲线。最终使用best.pth进行独立test与固定鲁棒性评测。

## 已完成阶段：BS2试跑及BS8测速准备

用户已完成单卡BS2三轮：稳定约123.53秒/轮，峰值allocated4.44GiB，初始2次AMP跳步后无新增；第3轮val mIoU9=26.52%，仍处10轮warmup中。500轮BS2训练本体外推17.16小时，验证与存盘另计。目前只有测速权重，没有正式基线结果。

本机已新增 `configs/mfnet_b2_seed42_single_gpu_bs8_smoke.json`。为避免再次漏传配置，也可在服务器从已跑通的BS2配置直接生成同一份BS8配置：

```bash
cd /home/data/disk3/lhy/RGBT/RG
python - <<'PY'
import json
from pathlib import Path
p = Path('configs/mfnet_b2_seed42_single_gpu_smoke.json')
cfg = json.loads(p.read_text(encoding='utf-8'))
cfg.update(global_batch=8, protocol='cmx_b2_single_gpu_bs8_smoke_v1',
           purpose='single GPU BS8 throughput comparison; not a formal accuracy baseline')
out = Path('configs/mfnet_b2_seed42_single_gpu_bs8_smoke.json')
out.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
print('Created:', out)
PY

CUDA_VISIBLE_DEVICES=0 python -u train_baseline.py \
  --config configs/mfnet_b2_seed42_single_gpu_bs8_smoke.json \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/mfnet_single_gpu_bs8_smoke_seed42 \
  --benchmark-epochs 3 --verify-data
```

BS8每轮99步、三轮297计划步，第三轮后验证；本轮用于测量吞吐、显存和AMP稳定性。不要把其第3轮mIoU与BS2当成同更新预算精度对照，也不要按batch倍数直接外推速度。下一次提供新输出目录里的timing_summary.json与run.json，再确定正式协议。正式训练从ImageNet重新开始，测速权重单独留存。

## 已完成阶段：服务器数据准备与BS2单卡试跑

用户已确认服务器代码目录 `/home/data/disk3/lhy/RGBT/RG`，MFNet原始数据目录 `/home/data/disk3/lhy/RGBT/ir_seg_dataset`，FMB测试目录 `/home/data/disk3/lhy/RGBT/FMB/test`。目前先使用GPU0单卡进行三轮冒烟/测速，下面的三卡命令留作后续参考。

先同步本机新增配置 `configs/mfnet_b2_seed42_single_gpu_smoke.json`，以及本轮已更新的 `train_baseline.py`、`rgbt/launch.py`。单卡配置总BS=2、workers=2；其余模型、种子、输入尺寸、优化器、学习率、500轮计划与10轮warmup保持原起始设置。三轮只是截取该计划的前三轮，不是新的3轮正式训练预算。本配置单独标记smoke协议，不和原总BS6的正式配置混称同一次对照。

在服务器执行，每一步成功后再运行下一步：

```bash
conda activate rgbt-cmx
cd /home/data/disk3/lhy/RGBT/RG

python prepare_data.py mfnet \
  --source /home/data/disk3/lhy/RGBT/ir_seg_dataset \
  --output /home/data/disk3/lhy/RGBT/datasets/MFNet

python verify_data.py --data /home/data/disk3/lhy/RGBT/datasets/MFNet
python preflight.py --pretrained ../weights/mit_b2.pth

CUDA_VISIBLE_DEVICES=0 python -u train_baseline.py \
  --config configs/mfnet_b2_seed42_single_gpu_smoke.json \
  --data /home/data/disk3/lhy/RGBT/datasets/MFNet \
  --pretrained ../weights/mit_b2.pth \
  --output ../outputs/mfnet_single_gpu_smoke_seed42 \
  --benchmark-epochs 3 --verify-data
```

此处直接用python启动一个进程。整理后应得到train784/val392/test393，test_day205/test_night188。原始RGBA数据仍只读；整理过程会生成新目录和清单，不能把原始目录直接传给训练入口的--data。不要仅复制或手工伪造manifest。

单卡配置每轮393步，三轮计划1179步，第三轮结束后验证val392；实际AMP跳步数另记。输出在 `../outputs/mfnet_single_gpu_smoke_seed42/timing_summary.json`，只代表该单卡BS2配置，不能直接当作三卡BS6耗时。当前仍无服务器实测结果。

FMB后续整理使用父目录 `/home/data/disk3/lhy/RGBT/FMB` 作为--source，需要train与test都齐全；用户目前提供了test路径，尚未确认服务器train是否存在。test280张不能用作训练。本轮先完成MFNet单卡试跑。

## 已整理的内容

| 内容 | 工作区相对路径 | 说明 |
|---|---|---|
| 原版 CMX | `vendor/cmx/` | 从 `F:\RGBT\RGBX_Semantic_Segmentation` 复制，保持原文件字节不变 |
| 原版代码指纹 | `vendor/cmx_snapshot.json` | 上游 commit `e251d860aebc2f583a6c4919877e6bebe7f1aff3`，逐文件 SHA256 |
| ImageNet 权重 | `../weights/mit_b2.pth` | SHA256 已写入两份训练配置；不会把 Hugging Face 权重直接改名混用 |
| MFNet | `../datasets/MFNet/` | RGB/Thermal/Label 无损整理，784/392/393，test_day205/test_night188 |
| FMB | `../datasets/FMB/` | 官方 train1220/test280；RGB/Thermal/Label 一一对应 |
| 数据审计清单 | `../datasets/*/manifest.json` | 相对路径、划分、逐文件 SHA、标签直方图、实际尺寸 |
| 训练入口 | `train_baseline.py` | 新入口调用原 CMX B2 网络；DDP、AMP、断点恢复和测速 |
| 固定考卷 | `protocols/robust_v1.json` | 3 种完整/缺失条件 + 5 种退化×3级，共18组 |
| 评测入口 | `eval_robust.py` | 输出 CSV、中文文本、完整 JSON；核对前后模型状态未变 |

源数据与下载权重不改写。当前本机代码、数据和权重分目录保存；Linux命令使用服务器实际路径，不依赖F盘。

## 先明确对比口径

这是**原 CMX 架构的受控基线**，暂不声称逐项复现论文的训练协议。下载仓库只有 NYUv2 通用默认配置，缺少完整 MFNet/FMB 专用训练配置。新入口明确 RGB 颜色顺序，使用 Pillow 双线性缩放和最近邻标签缩放，修正旧训练入口的多卡启动/API问题。原版 loader 的 `cv2.imread(filepath, cv2.COLOR_BGR2RGB)` 把颜色转换枚举传成了读取标志，不能据此认定发生了 BGR→RGB 转换。因此，下载的官方 MFNet 检查点可以用于兼容性检查，但在核清其预处理前，不直接承诺得到文件名中的59.0%。后续方法都在同一新入口、相同预处理和相同预算下对比。

两份起始配置沿用通用默认的 AdamW、lr6e-5、weight decay0.01、10轮warmup、poly0.9、500轮，seed42；训练裁剪480×640。**500轮是供测速外推的起始预算，不是已证明最优或必须跑满的结论。** 先跑3轮测量，再确定正式预算；一旦确定，后续所有对照同步固定。

3卡默认总 BS=6，每卡2；不把原配置总 BS=8 静默整除为每卡2。MFNet 每轮131步，500轮65500计划步；FMB 每轮204步，500轮102000计划步。AMP跳过的更新会单独记录。需要总BS8时，可在独立配置中设置8并使用2卡；这属于不同批量协议，不能和BS6混称同一次复现。

MFNet 用官方val392的 clean mIoU9选 `best.pth`；FMB 使用全部1220张训练，固定末轮 `last.pth`，训练入口不读取test图片。不用FMB test选择最佳epoch/超参。若后续需要开发集，应另立固定的训练内划分并单独标明训练样本数量，不能混入本轮全1220协议。

## 标签与 mIoU

MFNet 标签0–8，保持原ID，不减1，9类均参与。原train.txt有1568行，剔除784行预生成 `_flip` 后保留784张原图；训练时在线随机翻转。37张不在官方清单中的额外图片不纳入任何划分，完整ID记录在manifest的warnings中。

FMB 两个划分标签均没有255；训练出现0–14，test没有类别13（bicycle）的GT像素。红外虽为RGB格式，实测1500张均三通道相同，因此保留原文件并按三通道读取，不另做有损转换。训练15类，GT255为忽略（本批数据无255）。评测明确分三张混淆口径：

1. `mIoU15_all_GT`：所有GT0–14参与，15类均值。
2. `mIoU14_all_GT`：相同完整混淆矩阵，只在均值中去掉类别0。GT0上预测成其它类仍计FP。
3. `mIoU14_ignore_GT0`：先剔除GT0像素，再算类别1–14均值。此口径与第2项不相同。

全部指标先汇总逐图混淆矩阵，再计算IoU。零并集类别IoU记0，分母固定9/15/14；同时输出 `present_GT_mIoU`（只在该划分GT实际出现的类别上取均值）。和论文对比时必须核对背景与缺席类别规则，不能从三项中挑最高一项报成同一个mIoU。

## 固定鲁棒性考卷

缺失指**归一化后整个输入张量置0**，发生在编码器之前。该张量对应每通道均值色，不等价于原始黑图，也不等价于中间特征置0。只设RGB-only/T-only，未设两路同时缺失。

退化在原始[0,1]像素域生成，最后归一化。随机数由协议SHA、固定seed、数据集、样本ID、条件、等级的SHA256确定，与模型、worker数、遍历顺序无关；GT始终不动。

| 退化 | 作用路 | 1/2/3级固定参数 |
|---|---|---|
| Low-Light | RGB | gamma1.5/2/3；噪声sigma0.01/0.02/0.04 |
| Glare | RGB | 高斯亮斑半径=min(H,W)×0.12/0.20/0.30，强度0.70/0.85/1.00 |
| Motion Blur | RGB | 水平或竖直，核7/15/23，reflect边界 |
| Gaussian Noise | T | sigma0.03/0.07/0.12，三显示通道共享单波段噪声 |
| Patch Drop | T | 单矩形约5%/15%/30%面积，原始像素填0 |

这是自定义合成压力测试，不是官方故障标签，也不等价于真实硬件退化。协议v1锁定后，不根据test表现挑强度。`Avg-Missing_including_clean`是clean、RGB-only、T-only三项均值，另列仅两个缺失项均值。`--limit`只供预览，结果标记preview，不能作为完整基准结果。

## 服务器准备

代码目录 `RGBT_CMX` 与上层 `datasets`、`weights` 已分开。首次部署时分别提供代码、数据、权重，或由服务器整理原始数据；下面服务器示例从RG运行并使用../datasets和../weights。服务器已有文件不必因本机移动而重复上传，不要复制本机 `.venv-rgbt`。2026-12-01已补齐本机CPU依赖并通过真实权重与模型前向检查；这不代替服务器CUDA验收。下面是服务器独立环境的创建方式，已创建的rgbt-cmx环境直接激活并检查即可。配置固定PyTorch2.5.1、torchvision0.20.1和CUDA12.1轮子；是否能正常运行，由驱动与后续CUDA检查决定。

```bash
conda env create -f environment-server.yml
conda activate rgbt-cmx
CUDA_VISIBLE_DEVICES=0,1,2 python check_environment.py \
  --require-cuda --min-gpus 3 --output reports/server_environment.json
```

`check_environment.py`检查依赖实际导入、固定版本、可见GPU和NCCL，并在每张GPU执行一次小型CUDA运算；不进行训练。如果已有同名环境，先使用 `conda env list` 核对，不要直接删除或覆盖。检查通过后再执行下面的模型与数据校验。

若希望手动安装，等价步骤为：

```bash
conda create -n rgbt-cmx python=3.11 pip -y
conda activate rgbt-cmx
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-server.txt
```

环境创建方法二选一，不必重复创建。激活后校验：

```bash
python -m unittest discover -s tests -v
python preflight.py --pretrained ../weights/mit_b2.pth
python verify_data.py --data ../datasets/MFNet
python verify_data.py --data ../datasets/FMB
```

`preflight.py`只用CPU验证双路编码器加载覆盖率、模型输出形状和只读状态，不训练。它同时校验vendor文件没有改变。可选再传 `--reference-checkpoint /你的路径/MFNet_CMX+Segformer-B2_59.0.pth` 检查已下载官方9类分割权重是否严格兼容，但不据此验证其mIoU。

## 原始三卡测速命令（历史参考）

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 train_baseline.py \
  --config configs/mfnet_b2_seed42.json --data ../datasets/MFNet \
  --pretrained ../weights/mit_b2.pth --output ../outputs/mfnet_speed_seed42 \
  --benchmark-epochs 3 --verify-data
```

前三轮按原500轮计划的warmup学习率运行，第三轮后验证val392。查看 `../outputs/mfnet_speed_seed42/timing_summary.json`：剔除首轮后的每轮秒数、秒/步、样本/秒、所有rank最大显存、验证耗时和预算外推。训练计时包含数据加载、反传与同步，不含验证和存盘。**测速权重不是正式基线，正式训练从ImageNet重新开始。** 若AMP有非有限loss会立即中止；记录AMP溢出跳步数，不能带着持续溢出进入正式实验。必要时用新输出目录加 `--precision fp32` 重测，两种精度的结果分别记录。

## 原始三卡正式训练命令（历史参考，当前执行顶部单卡BS8方案）

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 train_baseline.py \
  --config configs/mfnet_b2_seed42.json --data ../datasets/MFNet \
  --pretrained ../weights/mit_b2.pth --output ../outputs/mfnet_b0_seed42 --verify-data

CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 train_baseline.py \
  --config configs/fmb_b2_seed42.json --data ../datasets/FMB \
  --pretrained ../weights/mit_b2.pth --output ../outputs/fmb_b0_seed42 --verify-data
```

两条命令顺序运行，不能同时占同三张卡。正式训练保留 `run.json`、`epochs.jsonl`、`last.pth`，MFNet另有按val选出的 `best.pth`。恢复时在相同命令后加 `--resume ../outputs/对应目录/last.pth`，必须保持配置、世界大小、数据、协议与代码一致；只恢复已完整保存的epoch。

## 正式基线的完整考卷

```bash
CUDA_VISIBLE_DEVICES=0 python eval_robust.py \
  --data ../datasets/MFNet --split test --checkpoint ../outputs/mfnet_b0_seed42/best.pth \
  --output ../outputs/eval_mfnet_b0_seed42 --verify-data

CUDA_VISIBLE_DEVICES=0 python eval_robust.py \
  --data ../datasets/FMB --split test --checkpoint ../outputs/fmb_b0_seed42/last.pth \
  --output ../outputs/eval_fmb_b0_seed42 --verify-data
```

每个输出目录提供 `source_summary.txt`、`source_report.json`、`metrics.csv`、`state_audit.json`，末尾打印COMPLETE。MFNet test额外给出day/night。支持 `--conditions clean,rgb_only,thermal_only` 先检查缺失三项，再用新的输出目录跑完整18项；完整考卷不能复用不同条件集合的目录。同身份中断可加 `--resume`，仅跳过已完整写出且SHA核验通过的条件。

拿到第一轮真实测速后，先核定训练预算，再训练两套B0。拿到B0的逐类退化表后，才能决定优先解决热像噪声污染、RGB暗光、整路缺失或其它实际暴露的问题；此阶段不预先堆叠频域/门控/蒸馏模块。

## 参考来源

- CMX原仓库：https://github.com/huaaaliu/RGBX_Semantic_Segmentation
- MFNet原数据说明：https://github.com/haqishen/MFNet-pytorch
- FMB/SegMiF官方仓库：https://github.com/JinyuanLiu-CV/SegMiF

数据数量、标签值、红外通道一致性、缺席类别与SHA均为本地全量实测；不是从网页推定。

## 启动报错：可见卡数与数据路径

`CUDA_VISIBLE_DEVICES=0`只开放1张卡，必须配合`--nproc_per_node=1`；3卡训练应使用`CUDA_VISIBLE_DEVICES=0,1,2`配合`--nproc_per_node=3`。不要只改进程数或只改可见卡列表。单卡运行本配置时全局BS仍为6，显存需求与三卡每卡2不同；正式对照保持既定卡数和配置。

从RG运行时应查找`../datasets/MFNet/manifest.json`；旧参数`datasets/MFNet`会指向代码目录内部，现已不适用。本地完整目录为`F:\RGBT\datasets\MFNet`，上传时要包含manifest.json、RGB、Thermal、Label和splits。服务器若存放在别处，用`--data`传实际绝对路径；不要仅复制manifest，也不要将原始images/labels直接传入。

2026-12-01起训练入口新增`rgbt/launch.py`依赖。同步更新train_baseline.py时必须同时同步该文件。新版会在选择CUDA设备及初始化NCCL前报告卡数、进程数、路径、清单与批量配置问题。

## 修正预训练加载覆盖率误判（2026-12-01）

原加载检查把`state_dict键差`和`load_state_dict(..., strict=False)`返回的missing_keys直接比较。PyTorch2.5.1会在旧格式状态缺少版本元数据时自动补齐BatchNorm的num_batches_tracked。本项目真实模型中，预期未预训练的融合状态有156键，实际missing_keys只有148键，相差8个BN计数缓冲，因此错误地抛出“双编码器加载覆盖率异常”。

已修正`rgbt/model.py`：先完整验证主编码器332键及第二路映射，再保留融合模块的初始状态，用完整状态字典strict=True加载，最后逐项核对两路664键及融合156键。缺失编码器键、shape不符、第二路不对称或未知分支仍报错；没有去掉覆盖率检查。

本机PyTorch2.5.1+cpu、同一份mit_b2.pth已复现原错误并通过修正后的完整preflight：输出1×9×64×96、有限值、只读状态SHA未变，原版vendor SHA全部一致。29项CPU测试通过。服务器只需同步更新`rgbt/model.py`后重新运行preflight；`tests/test_model_loading.py`用于回归测试。无需重新下载权重或重复整理数据。服务器单卡训练仍待实际运行。


## 可选多尺度与水平翻转评测（2026-12-02）

在服务器同步更新 `eval_robust.py` 即可，不新增配置，不改模型或训练。默认仍为FP32、尺度1.0、不翻转；既有57.3708%的SS测试结果保留。固定使用val选出的同一份best.pth，只额外评测clean：

```bash
CUDA_VISIBLE_DEVICES=0 python -u eval_robust.py \
  --data ../datasets/MFNet --split test \
  --checkpoint ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --output ../outputs/eval_mfnet_b2_2gpu_bs8_fast_seed42_v1_test_msflip \
  --conditions clean --scales 0.75 1.0 1.25 --flip --verify-data
```

三尺度各进行原图和水平翻转前向，共6次。RGB/Thermal同步缩放和翻转；归一化后用bilinear、align_corners=False缩放输入，每个视图输出先逆翻转、恢复原图尺寸，再对原始logits等权平均后argmax。退化仍只在原图上生成一次，缺失仍是归一化后置零。不是滑窗推理，也不声称精确复刻vendor的多尺度融合实现。尺度、翻转、融合规则写入identity.json和source_report.json，中文summary同步显示。

SS和MS+Flip必须分别报告，不用test挑尺度或epoch。输出必须用新目录，不能复用旧SS结果目录；相同新评测中断后可用--resume。上述命令只跑clean；需要完整18条件时去掉--conditions clean，并使用另一个新输出目录。增加推理计算不保证涨分。与文中提到的官方58.2%的差距，尚不能归因为别人使用test选模、TTA或颜色处理，需核对具体论文设置。


## 本机修改与服务器同步（2026-12-02更正）

本机F:\RGBT\RGBT_CMX改完不等于服务器已更新。两卡BS8训练加速改动需要将以下4个文件按原相对路径覆盖到/home/data/disk3/lhy/RGBT/RG：

- train_baseline.py
- rgbt/data.py
- rgbt/launch.py
- configs/mfnet_b2_seed42_2gpu_bs8_fast_v1.json

代码和配置要配套；只传配置不能修正旧入口的固定开关。下一轮启动日志应包含world_size=2、per_gpu_batch=4、cudnn_benchmark=true、matmul_allow_tf32=true、cudnn_allow_tf32=true，以及num_workers=4、persistent_workers=true、prefetch_factor=2。新代码会把这些实际值写入该次输出目录run.json。目录名含fast或耗时更短不构成开关生效的证据；过去训练以过去run.json为准，覆盖当前代码不会改变过去训练设置。

查看已完成那轮实际记录，无需重训：

```bash
cd /home/data/disk3/lhy/RGBT/RG
python - <<'PY'
import json
from pathlib import Path
p = Path("../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/run.json")
r = json.loads(p.read_text(encoding="utf-8"))
for k in ["world_size", "per_gpu_batch", "backends", "train_loader"]:
    print(k, json.dumps(r.get(k, "NOT_RECORDED"), ensure_ascii=False))
PY
```

NOT_RECORDED表示旧文件未记录该字段，不等于该开关一定关闭。先核对旧实验，不单为加速选项重跑已经完成的500轮。本段只澄清同步与验收，不修改训练代码。


## MFNet val392完整18项底表（2026-12-03）

现有eval_robust.py直接运行，不改训练、评测代码和配置，不需要为本步骤重传文件。固定原val选出的同一best.pth；FP32、原分辨率、单尺度1.0、不翻转，all包含clean/RGB-only/T-only及5种退化各3级，共18条件。

```bash
cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx

CUDA_VISIBLE_DEVICES=0 python -u eval_robust.py \
  --data ../datasets/MFNet \
  --split val \
  --checkpoint ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --output ../outputs/eval_mfnet_cmx_clean_seed42_val18_ss_20261203 \
  --conditions all \
  --scales 1.0 \
  --verify-data
```

完成末尾打印COMPLETE。查看新输出目录的source_summary.txt、metrics.csv及source_report.json；state_audit.json应记录参数更新0、BN更新0且before=after。中断后保持同一命令/代码/权重/协议，在命令末尾追加--resume；旧test、MS+Flip和新val结果目录分开。val按现有定义输出overall及逐类指标；该脚本不生成val的day/night分组。

此处是准备好的服务器运行命令，不是已完成结果。本机会话无训练best.pth，且SSH主机名server无法解析，未远程启动。用户按既定分工在服务器执行后回传结果，之后开发/消融依据val。耗时以实际运行日志为准。


## 双向特征漂移与早期FRM旁路诊断（2026-12-03）

服务器只需新增同步根目录diagnose_early_contamination.py，不更新旧训练代码、vendor、配置或环境。复用刚完成val18的同一best.pth和完整source_report.json；不能将只有汇总的source_summary.txt或本机归档摘要JSON传给--baseline-report。

```bash
cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx

CUDA_VISIBLE_DEVICES=0 python -u diagnose_early_contamination.py \
  --data ../datasets/MFNet \
  --split val \
  --checkpoint ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --baseline-report ../outputs/eval_mfnet_cmx_clean_seed42_val18_ss_20261203/source_report.json \
  --output ../outputs/diagnose_mfnet_cmx_clean_seed42_val_v1 \
  --verify-data
```

默认MFNet val392、FP32、原分辨率、单尺度不翻转。输入19种：T受损9种（归一化置0、噪声三级、坏块三级、原始黑图、向右4px且复制边缘）；RGB受损10种（归一化置0、低光/眩光/模糊各三级）。每项对比native、双向旁路S1、双向旁路S1/2、单向切断坏→好S1、单向切断坏→好S1/2，FFM保持。

每张图102次诊断前向（含7组Clean对照），此外先做一遍原模型Clean复现，不是普通18项评测的计算量。不预设耗时。可用--limit 2做可选预览并换独立输出目录；正式命令不带limit。仅选3级时可加--severity-levels 3，报告会记录选定条件，不冒充完整三级诊断。中断后同命令、同文件、同身份追加--resume，从逐图证据恢复，不读test像素。

Stage1-4的FRM输入前/有效输出后都测健康流；3个指标为整幅特征展平的余弦距离、相对L2、范数比，逐图计算后等权平均。分别参照原模型同图Clean和同干预同图Clean。两套参照均保留，避免将旁路自己的表征改变混成输入污染减少。零范数项记未定义并统计有效图数，GT不用于选特征位置。

输出：source_summary.txt（中文对照）、segmentation.csv（含逐类IoU、受损增益、Clean变化、扣除Clean变化后的增益及修对/损害像素）、feature_drift.csv（三指标、四阶段前后、两套参照）、source_report.json（完整汇总）、per_image.jsonl（逐图证据与恢复）、identity.json与state_audit.json。不保存大特征数组。

开始先逐项复现既有val Clean混淆矩阵；结束再逐项核对被选定的原18条件中的native混淆矩阵。全部通过且模型状态SHA未变、hook已移除、所有模块仍eval才打印COMPLETE。漂移下降不等于分割受益，旁路的mIoU变化必须同时看其Clean代价；不把这种只读干预当作训练后新方法成绩。

本机验证已完成合成双向污染反例、范数缩放/符号翻转/零范数、两种黑图口径与边缘复制位移、真实CMX-B2小尺寸前向、完整CLI与中断恢复。真实结构验证使用随机初始化，完整CLI用临时合成夹具；均不是best.pth上的val诊断结果。本机无该best.pth，正式392张由用户服务器执行。


## FMB训练侧固定开发划分（2026-12-03）

已生成 `protocols/fmb_train_val_grouped_v1.json` 和同名 `.sha256`：仅使用官方train1220，划分为 **975 train_sub / 245 val_sub**；官方test280未打开图像或标签，也未参与类别统计或选取。原数据目录的manifest与splits文件不修改。

先将训练编号划为20个连续段，整段不拆；再复核跨段相似图片，把已发现的相近画面/关联路段合并，最终14个保护组，两侧各7组。例如00630/00701、01188/01275跨编号段却画面高度相似，不能只按断号切开。JSON记录6组人工复核图片对、分组成员、相似度阈值、选择目标、逐类图像/像素数与SHA256。选择只依据训练标签覆盖、原训练类别比例和RGB亮度四分位代理分布，不使用模型分数。

val_sub编号范围（均只含原train成员）：

| 范围 | 数量 |
|---|---:|
| 00001–00042 | 42 |
| 00052–00084 | 33 |
| 00091–00120 | 30 |
| 00361–00362 | 2 |
| 00519–00586 | 68 |
| 01325–01364 | 40 |
| 01444–01473 | 30 |
| 合计 | 245 |

14个前景类别在两侧都有覆盖；自行车为train_sub 8张、val_sub 4张（val仅1103个像素），仍属稀有类。保持整组优先，因此类别比例并不完全相同。未找到可用于本次划分的官方路段/序列映射，故这是**自建分组开发集，不能证明物理场景完全独立**；相似度未命中也不代表不存在未发现的同地点画面。亮度分位不等同昼夜/天气标签。

**本步只冻结清单，尚未接入训练/评测入口。** 现有 `train_baseline.py` 的FMB模式仍读取全部1220张，并采用固定final；复制JSON不会自动切换成train_sub或启用val_sub选模。后续FMB开发应显式接入这份清单；方法和预算固定后，baseline与方法均重新使用全部1220张训练，再统一评测官方test280，避免将975张训练结果直接与公开1220张训练结果比较。

新增文件只有：

- `tools/make_fmb_development_split.py`：仅NumPy/Pillow，无新增依赖，验证train3660个文件SHA，禁止输出写入原数据目录，拒绝覆盖不同的固定划分。
- `protocols/fmb_train_val_grouped_v1.json`：固定划分与完整统计。
- `protocols/fmb_train_val_grouped_v1.sha256`：上述JSON文件本身的SHA256。

需要同步服务器时，以上3个文件按原相对路径复制到 `/home/data/disk3/lhy/RGBT/RG`；无需重新整理/复制FMB图片。校验冻结清单：

```bash
cd /home/data/disk3/lhy/RGBT/RG/protocols
sha256sum -c fmb_train_val_grouped_v1.sha256
```

本次JSON SHA256：`e8c25e4994fad670e957734be473d0198668ea8fb6b155223e3e8affe6d02643`。

需要重建同一划分时，从代码根目录运行（不是训练命令；开发时优先直接使用已冻结JSON）：

```bash
python tools/make_fmb_development_split.py \
  --data ../datasets/FMB \
  --output protocols/fmb_train_val_grouped_v1.json \
  --merge-related 00630:00701 01188:01275 00163:00172 00703:00722 00709:01004 01297:01384
```


## 开发与封存压力协议分离（2026-12-03）

新增 `protocols/dev_stress_v1.json`、`protocols/sealed_unseen_v1.json`、二者的 `protocols/stress_protocols_v1.sha256`，以及独立入口 `tools/eval_stress_protocol.py`。服务器按原相对路径同步这4个新增文件；模型、训练入口、旧 `eval_robust.py`、FRM诊断及 `robust_v1.json` 均不修改，无新增依赖。旧诊断可继续使用原协议及身份恢复。

**新协议必须用 `tools/eval_stress_protocol.py`。** 它们使用新的 `condition_specs` 字段，故旧 `eval_robust.py --protocol 新文件` 会在模型前向前失败，避免悄悄忽略新退化或换随机考卷。

| 协议 | 用途 | 条件数 | 使用数据 |
|---|---|---:|---|
| dev_stress_v1 | 开发、选模、消融；不声称未见 | 18 | MFNet val392 / FMB固定val_sub245 |
| sealed_unseen_v1 | 方法/权重及对比列表冻结后的单次评测活动 | 24 | 官方test；本次未运行 |

开发18项继续使用旧robust_v1的参数和**原随机身份**：原实现把整份协议摘要放入随机种子，仅重命名或加说明也会换图，所以新入口显式验证并复用旧payload及旧实现。已用合成输入逐元素验证18项与旧版完全相同；已有val18结果仍可沿用，不需要重跑。旧报告协议摘要与新报告摘要不同，属于新报告身份，不能拿旧输出目录直接resume。

`glare`、`patch_drop`固定为局部空间故障切片：同时报告overall、fault_region、outside_fault_region。眩光区域为合成Gaussian alpha>=0.25；区域外仍可能有较弱高斯尾部，不宣称完全未受影响。坏块区域为实际采样矩形。两类掩膜只依赖输入尺寸/固定随机数，完全不用GT或模型预测；局部与区域外混淆矩阵相加等于overall，局部mIoU不混入overall均值。

封存24项的组成及汇总严格分开：

| 组别 | 条件 | 数量 | 是否进入未见家族均值 |
|---|---|---:|---|
| 参考 | Clean | 1 | 否 |
| 候选未见家族 | RGB雨纹、JPEG；Thermal对比度衰减、局部极性反相、固定列条纹噪声；每种3级 | 15 | 曝光审计通过后可以 |
| 已知家族迁移对照 | RGB遮挡25%/32.5%/40%；Thermal位移4/6/8px、随机四方向 | 6 | 否 |
| 缺失编码对照 | Thermal raw-black、RGB raw-black | 2 | 否 |

raw-black与右移4px已经写入开发FRM诊断，即使服务器完整结果尚未返回，也保守视为已曝光；新方向/6或8px不是新家族。RGB大遮挡与已有Thermal patch_drop属于区域遮挡家族，不能因换模态和面积就称未见。

封存主种子20261217，区别于开发42；按样本ID固定随机数，所有模型面对同一输入。FPN按数据集/宽度/等级固定列偏置，在各帧、行和复制通道间共享，避免做成每帧重新采样的普通白噪声。错位只平移Thermal，边界复制，RGB与GT不动。raw-black先在原像素置0再归一化，区别于开发整路归一化张量置0。上述均是自定义合成压力测试，不是实采故障真值或官方corruption基准。

这里“未见”仅指**本项目下游训练增强及开发评测/诊断未使用这些合成家族**，不声称ImageNet预训练从未见过雨天、JPEG或低对比度图片。后续训练若使用任何保留家族，不能再宣称它未见，也不能看分后悄悄换一个家族。先更新曝光记录和明确版本的研究协议。

### 开发期运行（可用，但已有18项整体结果无需补跑）

需要局部切片数据时，在服务器从新输出目录运行：

```bash
cd /home/data/disk3/lhy/RGBT/RG
CUDA_VISIBLE_DEVICES=0 python -u tools/eval_stress_protocol.py run \
  --protocol protocols/dev_stress_v1.json \
  --data ../datasets/MFNet --split val \
  --checkpoint ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --output ../outputs/dev_mfnet_b0_val18_local_v1 --verify-data
```

FMB将来训练出相应模型后，开发评测传：

```text
--data ../datasets/FMB --split val_sub
--split-file protocols/fmb_train_val_grouped_v1.json
```

这仅支持评测器读取固定val_sub，不会自动将旧训练入口改为train_sub。需确保FMB模型只在对应train_sub开发训练后选模。开发入口拒绝 `--split test`；两份协议均固定FP32、原分辨率、单尺度、不翻转，无参数/BN更新。

### 冻结后再执行：登记整次封存活动

W7表示方法定型里程碑，不是到某天自动解锁。先完成最终方法/训练/选模方案文件，列齐所有baseline、方法及种子对应权重，再登记；以下路径为未来示例，当前不执行，也没有生成空冻结记录：

```bash
python tools/eval_stress_protocol.py freeze \
  --protocol protocols/sealed_unseen_v1.json \
  --data ../datasets/MFNet \
  --method-spec reports/final_method_spec.md \
  --checkpoints cmx_seed42=../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth method_seed42=../outputs/your_method_seed42/best.pth \
  --campaign-output ../outputs/sealed_mfnet_campaign_v1 \
  --output reports/sealed_mfnet_freeze_v1.json \
  --confirm-no-heldout-exposure
```

`--confirm-no-heldout-exposure`是对下游训练/开发记录核查后的声明，不是自动证明。登记只读取manifest、方案和权重文件计算SHA，不读评测图像、不运行模型。FMB另行登记自己的全1220训练后最终权重和manifest；不要拿MFNet登记跨数据集使用。

随后对每个已登记run执行（示例为baseline）：

```bash
CUDA_VISIBLE_DEVICES=0 python -u tools/eval_stress_protocol.py run \
  --protocol protocols/sealed_unseen_v1.json \
  --data ../datasets/MFNet --split test \
  --checkpoint ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --freeze-record reports/sealed_mfnet_freeze_v1.json --run-id cmx_seed42 \
  --output ../outputs/sealed_mfnet_campaign_v1 --verify-data
```

一次是指整次冻结评测活动覆盖预登记的全部方法/种子，并非只测一个模型。run ID、权重、协议、代码、数据manifest和活动目录都要匹配；没有冻结记录则不运行封存。中断只允许同身份追加 `--resume`；已完整的条件校验后复用，不再前向，不可借结果换权重/改参再来。JSON封存是预注册与反馈隔离，不是加密保密或不可绕过的安全系统。

输出沿用中文 `source_summary.txt`、逐类 `metrics.csv`、完整 `source_report.json`、逐条件/逐图混淆矩阵及模型 `state_audit.json`；候选未见、家族迁移、缺失编码及Clean分别汇总，不能混成“未见均值”。本次只完成协议和实现，正式开发/封存数据评测均未启动。


## B1增强与两个结构对照（2026-12-03，已实现）

服务器当前布局：

```text
/home/data/disk3/lhy/RGBT/
├─ RG/          代码
├─ datasets/    整理数据
├─ weights/     ImageNet预训练
└─ outputs/     全部训练、评测输出及检查点
```

`--output`、`--checkpoint`、`--resume`均由命令行指定，没有硬编码在RG内部。下面命令从RG运行，统一写/读外层 `../outputs`。

官方源码保存在 `vendor/cmx`。已对照保存的上游commit e251d860aebc2f583a6c4919877e6bebe7f1aff3快照核验33个文件SHA，全部一致。根目录训练/评测与rgbt目录是新增实验层；本基线属于“官方CMX架构下的本地受控训练协议”，并非官方train.py完整训练流程复现。B1继续调用官方模型，两个M1在模型外包装backbone；不修改vendor。

**需要同步服务器的本次5个新增文件与3个修改文件：**

| 状态 | 相对路径 | 用途 |
|---|---|---|
| 新增 | `rgbt/augment.py` | 三组相同的数据顺序与单路强增强；常驻worker逐轮更新 |
| 新增 | `rgbt/b3_modules.py` | StaticEarlyDecouple、EarlySpatialGate及轻量空间门控预测头 |
| 新增 | `configs/mfnet_b1_seed42_2gpu_bs8_v1.json` | 三组唯一共用配置，含全部增强参数 |
| 新增 | `train_b1.py` | 用--arm切换B1/M1_static/M1_gate；公共初始化与输入计划摘要记录 |
| 新增 | `eval_b1.py` | 根据检查点arm恢复正确结构，沿用旧18项评测 |
| 修改 | `tools/eval_stress_protocol.py` | 新开发/封存协议也能识别B0/B1/static/gate并严格加载 |
| 修改（仅格式） | `protocols/dev_stress_v1.json` | 恢复原注册LF换行，SHA恢复一致，退化参数未改 |
| 修改（仅格式） | `protocols/sealed_unseen_v1.json` | 同上；本次不运行封存评测 |

使用新协议入口时，服务器还应已有原 `protocols/stress_protocols_v1.sha256`（本次未改；若之前没上传，一并传过去）。

本README和project_rgbt.md同步更新；既有train_baseline.py、eval_robust.py、rgbt/data.py及vendor未改。不增加依赖、永久测试、解码缓存或压缩包。

| arm | 改动 | 新增参数 |
|---|---|---:|
| B1 | 原CMX + 共用强增强 | 0 |
| M1_static | B1；S1/2的原FRM输出仅供原FFM解码，下一阶段保留FRM前单流特征 | 0 |
| M1_gate（independent_v2） | B1；S1/2各方向完整门控网络独立，S3/4原路 | 13,060 |

首轮三组均只用原分割CE，无额外语义辅助损失或退化位置监督。两条空间门控支路各自拥有完整参数：1x1降至16通道→3x3 DWConv→1x1输出单方向门图，全部由分割损失反传训练；各自末层零初始化，sigmoid初始0.5。两个方向不用共享卷积、softmax或互补关系。不预设其已能正确识别故障，后续用val和门控图检验。

增强：50%概率Clean；另50%只破坏一路，RGB/T各半。在受损样本内，40%整路normalized-zero、30%全局、30%局部。RGB全局为低光/高斯噪声/模糊，T全局为高斯噪声/模糊；RGB局部为cutout/亮斑，T局部为cutout。条件概率与强度区间都在共用配置中。保留的雨纹、JPEG、T对比度衰减/反相/固定列条纹不用于训练。

样本顺序沿用原seed+epoch排列；几何与强增强各自按seed/epoch/sample_id/固定stream生成随机数，与模型arm、worker、rank、全局随机数无关。同一图在同一轮重复出现时增强相同。三组使用相同新配置、ImageNet权重、seed42、两卡每卡4、500轮×99步=49,500计划步；cuDNN benchmark、TF32与常驻worker保持开启。选择规则统一为clean-val mIoU9最佳。

### 先运行B1

```bash
cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx

CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_b1.py \
  --config configs/mfnet_b1_seed42_2gpu_bs8_v1.json \
  --arm B1 \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/mfnet_B1_seed42_v1 \
  --verify-data
```

需要先测3轮时，加 `--benchmark-epochs 3` 并把输出换为 `../outputs/mfnet_B1_smoke_seed42_v1`。测速不改变原500轮学习率预算；正式训练从ImageNet重新开始，不把测速last当正式基线。

随后保持其他参数完全相同，只替换下面两项；三组按顺序运行：

| 对照 | --arm | --output |
|---|---|---|
| 静态解耦 | M1_static | ../outputs/mfnet_M1_static_seed42_v1 |
| 空间门控（独立v2） | M1_gate | ../outputs/mfnet_M1_gate_independent_seed42_v2 |

每组启动输出 `shared_initial_sha256`，三组应相同，用于核对编码器、原FRM/FFM及解码器共同初始化。每轮输出 `global_input_plan_sha256`，同一轮三组应相同；它是顺序/种子/配方的计划摘要，不冒称实际张量摘要。本机另外实际比较过三组输入数组的一致性。训练状态保存在各自目录run.json、epochs.jsonl、last.pth和val选出的best.pth。中断恢复追加 `--resume ../outputs/对应组目录/last.pth`，保持相同配置、arm、代码和两卡。

### val评测

旧18项overall评测可用新架构入口：

```bash
CUDA_VISIBLE_DEVICES=0 python -u eval_b1.py \
  --data ../datasets/MFNet --split val \
  --checkpoint ../outputs/mfnet_B1_seed42_v1/best.pth \
  --output ../outputs/eval_mfnet_B1_val18_v1 --verify-data
```

静态/门控组替换checkpoint与输出名。`eval_b1.py`从检查点元信息识别结构，strict=True加载；不能把M1检查点交给只构建原版CMX的旧eval_robust.py。

需要新dev协议的局部故障切片时，用已更新的协议入口：

```bash
CUDA_VISIBLE_DEVICES=0 python -u tools/eval_stress_protocol.py run \
  --protocol protocols/dev_stress_v1.json \
  --data ../datasets/MFNet --split val \
  --checkpoint ../outputs/mfnet_M1_gate_independent_seed42_v2/best.pth \
  --output ../outputs/dev_mfnet_M1_gate_independent_val18_local_v2 --verify-data
```

本轮新训练入口固定MFNet，不会读取test。FMB仍需用固定train_sub/val_sub单独接入训练，不允许默默沿用全1220后再在val_sub选模。封存家族本次不跑。

本机CPU已完成真实CMX-B2预训练加载、原前向与公共四阶段循环逐元素一致、静态实际路由、门控参数/初值/全开近似原路、两包装器反向且无未用参数、公共初始化SHA可重复；真实MFNet train样本三组输入/标签一致；spawn两常驻worker跨轮更新一致。检查点架构与新dev协议评测用临时合成样本验证，不作为实际val/test结果。尚未在服务器执行双卡AMP训练，不报告未经实测的新耗时或方法涨点。


## FRM诊断后：完全独立双向门控v2（2026-12-03）

本轮根据用户明确的“绝不共用权重”要求，只修改4个运行文件：

- `rgbt/b3_modules.py`：新默认EarlySpatialGate为independent_v2，各stage的T→RGB、RGB→T是两套完整独立网络；新增13060参数。保留LegacyEarlySpatialGate加载旧6564参数结构。
- `train_b1.py`：新M1_gate记录gate_architecture=independent_v2；恢复时核对架构版本。
- `eval_b1.py`：从检查点元信息识别版本；旧M1_gate没有该字段时，按legacy_shared_v1严格加载。
- `tools/eval_stress_protocol.py`：同样按版本构建，报告identity记录门控版本。

B1、Static、增强配方、配置文件和主分割CE均不改变。本次没有新建配置、依赖、永久测试或压缩包。若旧共享前端M1_gate已开始训练，保留为旧版对照；独立v2不能从旧last直接resume。

两组单卡并行时，独立门控v2可在GPU1新开目录；GPU0的Static按之前命令运行：

```bash
cd /home/data/disk3/lhy/RGBT/RG
CUDA_VISIBLE_DEVICES=1 python -u train_b1.py \
  --config configs/mfnet_b1_seed42_2gpu_bs8_v1.json \
  --arm M1_gate \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/mfnet_M1_gate_independent_seed42_v2 --verify-data
```

启动应打印gate_architecture=independent_v2、extra_parameters=13060。单卡时总BS8不变；若B1使用双卡，则两者执行方式（BN/SyncBN、随机计算流）有区别，正式严格对照应统一执行方式。数据增强与全局输入计划仍保持配对一致。

当前Static保留未门控的FRM→FFM，只阻断向下一编码阶段的反馈；Gate会同时影响FFM与后续阶段输入。因此不能把Static简单称作Gate的g=0极限。它检验“保留解码融合但移除早期编码反馈”，而Gate检验“可学习的双向注入调节”。

已验证：两个方向的参数存储完全不相交；修改一个方向不会改变同输入下另一门图；两门可同时开启，没有和为1约束；真实CMX反向有限且两个头均收到梯度；旧版无版本字段检查点、新独立版检查点均能通过完整CLI严格加载；独立v2的dev18使用临时合成样本完成。实际训练与真实val效果仍待服务器结果。


## 冻结B1：FRM/FFM五项聚焦诊断（2026-12-03）

服务器只需新增同步 `tools/diagnose_b1_frm_ffm.py`。复用已有 `diagnose_early_contamination.py` 的FRM单向切断、特征度量和证据恢复函数，以及当前模型/数据/指标实现；旧训练入口、rgbt、vendor和配置不修改。本文件位于tools，自身SHA单独记录，不改变正在运行的M1训练code_identity。

严格限定5种受损输入：`thermal_only/0`、`rgb_only/0`、`motion_blur/3`、`low_light/3`、`thermal_noise/3`。另保留必要Clean参照，不展开其他13项压力条件或封存家族。

FRM诊断：只切Stage1/2的直接坏→好注入，另一方向与FFM保留；四阶段FRM前/有效输出后测健康流relL2。参照为同图原模型Clean、同图同干预Clean，逐图等权平均；零范数记null并给有效图数。

FFM四格独立于FRM切断（不叠加），默认也只动Stage1/2：

| 四格 | CrossPath | ChannelEmbed变换支路 |
|---|---|---|
| native=cp1_ce1 | 开 | 开 |
| ffm_cp0_ce1 | 关 | 开 |
| ffm_cp1_ce0 | 开 | 关 |
| ffm_cp0_ce0 | 关 | 关 |

**默认“关”是残差支路清零：** CrossPath的end_proj1/end_proj2输出置0，保留原norm1/norm2；ChannelEmbed的channel_embed支路输出置0，保留residual(merge)投影与外层norm。不是把整个FFM输出置0。由于FRM与concat残差投影仍在，两支路都关不等于完全无跨模态融合。

`--cross-zero-target attention`可另行选择只清cross_attn返回张量，保留CrossPath单流投影；它是另一种干预定义，必须换输出目录，不能混入原结果或resume同一身份。`--ffm-stages`可显式改阶段，但默认及下面命令固定1/2，不自动扩展全四层。

GPU0–3若正在训练两组M1，可在空闲GPU4执行：

```bash
cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx

CUDA_VISIBLE_DEVICES=4 python -u tools/diagnose_b1_frm_ffm.py \
  --data ../datasets/MFNet \
  --checkpoint ../outputs/mfnet_B1_seed42_v1/best.pth \
  --baseline-report ../outputs/eval_mfnet_B1_val18_v1/source_report.json \
  --ffm-stages 1 2 --cross-zero-target residual \
  --output ../outputs/diagnose_B1_frm_ffm5_val_v1 \
  --verify-data
```

`--baseline-report`必须用服务器B1 val18的完整source_report.json，不是source_summary.txt，也不是本地reports中的摘录JSON。检查点要求run.arm=B1、benchmark_only=false；模型eval+inference_mode，FP32、原分辨率、单尺度不翻转，参数/BN更新0。

先逐项复现B1 Clean矩阵，结束再逐项复核五项native矩阵。正式val392每图31次诊断前向（6次Clean对照+五项各5个分支），另有一次原Clean预检，总12544次网络前向。它是聚焦诊断，不是只有5次/图的普通五条件评测；实际时间以终端日志为准。

输出：中文source_summary.txt、segmentation.csv（逐类IoU、绝对增益、Clean代价、配对修对/损害）、feature_drift.csv（健康流双参照relL2）、ffm_factorial.csv（四格和描述性交互差分）、source_report.json（完整汇总/矩阵）、per_image.jsonl（逐图证据/恢复）、identity.json和state_audit.json。不保存大特征数组。FFM不向下一编码阶段反馈，因此不把FFM四格的健康编码漂移当另一组独立机制收益。

中断保持同一命令/权重/代码/协议，追加 `--resume`；若只需小预览，可加 `--limit 2` 并换独立输出目录，所有结果标记preview_only，不冒充完整392张结果。审计要求模型state SHA、BN计数及所有forward hook计数前后一致；通过才打印COMPLETE。relL2降低不能替代分割收益，扣Clean与四格交互差分仅作描述。

本机已通过真实CMX结构上的原路完全一致、CrossPath/ChannelEmbed保留路径、FFM不改变FRM编码特征、异常hook清理与state SHA检查。完整CLI以临时合成预览输入跑通31个统计单元、6个native矩阵核验、双参照relL2、同身份恢复、定义改变拒绝恢复与错误Clean先停止。正式B1 val392诊断仍由用户服务器运行，本机没有产生该诊断成绩。


## 任务0.1：B1_moddrop（原版CMX，仅Clean与整路缺失，2026-12-04）

新增配置 `configs/mfnet_b1_moddrop_seed42_2gpu_bs8_v1.json`；同步时同时更新 `rgbt/augment.py`、`train_b1.py`。依赖、vendor模型、原B1配置和原18项评测协议均不修改。原B1现称B1_rob，原输出目录保留。

**真实训练概率：80% Clean、10% RGB only（缺T）、10% Thermal only（缺RGB）**。原B1先以50%进入增强，再以40%选择整路缺失，所以缺失总概率20%。新组沿用原抽样，只把global/local事件变为Clean，不把缺失增至50%，也不重抽缺失方向；无低光/眩光/模糊/噪声/局部遮挡。缺失仍是归一化后整路输入张量置0。

网络必须使用 `--arm B1`：原版CMX MiT-B2、零新增参数；seed42、500轮、双卡总BS8（每卡4）、99步/轮、原AdamW/学习率/几何增强/每25轮Clean-val选模均沿用B1_rob。49500是计划步数，AMP跳步时真实参数更新可能略少。数据顺序、几何种子与原缺失事件配对；配方不同导致完整input-plan SHA不同属于预期。

服务器先进入代码目录，按顺序执行下面三条命令；卡0/1须空闲，可同时换成其他两张空闲卡。训练不接触test。代码在RG，数据/权重/输出均在外层。

```bash
cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx

CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29503 train_b1.py \
  --config configs/mfnet_b1_moddrop_seed42_2gpu_bs8_v1.json --arm B1 \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/mfnet_B1_moddrop_seed42_v1 --verify-data
```

启动打印 `experiment=B1_moddrop`、`arm=B1`、`extra_parameters=0`、`per_gpu_batch=4`，以及 `augmentation_marginals` 的0.8/0.1/0.1/0/0。最佳按训练期间的Clean-val选择，文件名 `best_clean_val.pth`。训练中每25轮保存可恢复 `last.pth`；正式500轮完成把它改名 `last_ep500.pth`，不保留重复的大检查点。中断恢复时原命令加 `--resume ../outputs/mfnet_B1_moddrop_seed42_v1/last.pth`；不要从原B1_rob恢复。

正式训练出现COMPLETE且epoch=500后，对两个检查点分别跑原口径val18，不根据这18项重新挑epoch。最佳检查点为主结果，末轮仅作对照。

```bash
CUDA_VISIBLE_DEVICES=0 python -u eval_b1.py \
  --data ../datasets/MFNet --split val --conditions all \
  --checkpoint ../outputs/mfnet_B1_moddrop_seed42_v1/best_clean_val.pth \
  --output ../outputs/eval_mfnet_B1_moddrop_best_val18_v1 --verify-data

CUDA_VISIBLE_DEVICES=0 python -u eval_b1.py \
  --data ../datasets/MFNet --split val --conditions all \
  --checkpoint ../outputs/mfnet_B1_moddrop_seed42_v1/last_ep500.pth \
  --output ../outputs/eval_mfnet_B1_moddrop_last_val18_v1 --verify-data
```

两次均为MFNet val392、FP32、原分辨率、单尺度无翻转，原 `protocols/robust_v1.json` 的18项（Clean+两缺失+五退化×三级）。各自输出中文 `source_summary.txt`、完整 `source_report.json`、`metrics.csv` 和模型只读审计；本机准备代码不等于服务器已训练/评测，实际结果待回传。


## 独立单模态参照＋严格嵌套3折OOF（2026-12-04）

同步新增的6个文件：`train_standalone.py`、`rgbt/standalone.py`、`tools/make_mfnet_oof_split.py`、`tools/standalone_oof.py`、`configs/mfnet_standalone_seed42_v1.json`、`protocols/mfnet_nested_oof3_seed42_v1.json`。原CMX、BN、训练入口与原评测协议不改；没有新增依赖、永久测试或打包文件。

真实划分计划已在本机只用train784生成并冻结，无需服务器重新划分。30个连续编号代理块（自然断号段内最长32帧），SHA为 `26e22ee06d79c71e926dcce3b0df9ee8be9ea993bd8759b6f6c8c9da56e54584`（JSON载荷SHA）。

| 外折 | target | inner_train | inner_cal | cal占外折补集 |
|---|---:|---:|---:|---:|
| F0 | 256 | 443 | 85 | 16.10% |
| F1 | 264 | 427 | 93 | 17.88% |
| F2 | 264 | 435 | 85 | 16.35% |

完整块约束下不是精确85/15；各组均含昼夜与全部9类，但稀有类计数也非完全均衡。没有真实时间戳/GPS/scene ID，默认只称“连续编号代理块”；13处跨外折相邻编号边界及内层角色风险已列在JSON，无embargo，不宣称完全独立物理场景。若将来提供真实scene-map，可用生成器的`--scene-map`新建另一个计划；不得覆盖当前计划或与当前模型/缓存混用。

单流架构复用vendor CMX主路MiT-B2和原MLPDecoder512；最终参数25,777,353，仅Decoder的1层BN，无FRM、FFM、extra流。两模态同seed42、同ImageNet权重、同几何随机数/优化器，热红外按原3通道归一化。全量模型train784训练500轮，val392每25轮选best_clean_val，最后用FP32/原分辨率/SS无翻转报告9类IoU；这是独立训练单模态，区别于将融合模型的一路置零。

OOF模型始终重新从ImageNet初始化，只读inner_train；固定500轮末轮，不看target/inner_cal/外部val选epoch。每折RGB/T使用相同块划分。inner_cal仅用于正标量温度：所有有效像素（含背景0，排除255）的标准NLL，无类别加权/像素抽样。用FP64累积精确NLL/导数并优化逆温度，正温度搜索范围[1e-4,1e4]，边界及收敛状态记录；未收敛或NLL恶化拒绝生成缓存。ECE为15等宽bin的top-label ECE，按GT1..8/GT0分组，分别报温度前后inner_cal ECE及真正OOF目标ECE；inner_cal ECE不能称独立测试校准表现。

r缓存：目标原图、无翻转/缩放、eval，float32 `softmax(z/T)[GT]`，ignore255处NaN。每图一个压缩npz，索引含图像ID、fold、shape、GT SHA、参照检查点SHA、温度SHA、训练/校准清单；同一train图每模态仅一份OOF预测。两模态裸概率约1.93GB，实际npz更小；每次温度拟合的临时九通道logits约1GB，完成后自动清理，不是永久额外缓存。

下面一条命令顺序完成 **2个全量500轮＋6个OOF500轮**、FP32评测、温度/缓存及两个教师审计。卡0/1须空闲；总BS8、每卡4。启动前核对ImageNet/划分/教师身份，错误先停止。不要把本命令当成几分钟的零训练诊断。

```bash
cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx

CUDA_VISIBLE_DEVICES=0,1 python -u tools/standalone_oof.py campaign \
  --data ../datasets/MFNet \
  --config configs/mfnet_standalone_seed42_v1.json \
  --pretrained ../weights/mit_b2.pth \
  --split-plan protocols/mfnet_nested_oof3_seed42_v1.json \
  --b0-checkpoint ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --moddrop-checkpoint ../outputs/mfnet_B1_moddrop_seed42_v1/best_clean_val.pth \
  --nproc-per-node 2 --master-port 29513 \
  --output ../outputs/mfnet_standalone_oof3_seed42_v1
```

结果目录：

- `models/full/{rgb,thermal}/best_clean_val.pth`：两份全量参照最佳权重；`last_ep500.pth`为正式末轮。
- `standalone_val/{rgb,thermal}/source_summary.txt`：独立单模态FP32 val逐类IoU及mIoU9。
- `models/fold{k}/{rgb,thermal}/last_ep500.pth`：OOF固定末轮权重；不生成基于inner_cal的best。
- `oof/fold{k}/{rgb,thermal}/temperature.json`：NLL、温度、前后FG/BG ECE和身份。
- 同目录 `image_id.npz`、`cache_index.json`：该目标折每像素r及谱系校验。
- `calibration_metrics.csv`：六份温度/NLL、inner_cal与目标折前景/背景ECE。
- `teacher_audit/source_summary.txt`、`event_rates.csv`、`source_report.json`：B0主教师＋Moddrop对照，前景/逐类、昼夜/外折/连续块统计。
- 根目录 `source_summary.txt` 合并上述关键结果，`campaign_report.json`记录结果SHA。

审计事件严格为：教师预测正确且maxprob>0.9且该模态OOF的p(GT)<0.1。主分母是全部GT前景/全部GT该类像素；另附“教师正确且高置信”子集分母与计数，不混淆口径。GT0单列背景，不混入前景。教师始终eval，原BN不校准，结束全state SHA一致。teacher在train上训练过而OOF参照仅约427–443张inner_train，这只是经验低概率事件，不证明模态信息论上不可识别。

中断后运行同一条campaign命令：训练从周期性last.pth恢复；已完成的正式500轮和完整OOF缓存经过身份校验后复用，不重新训练。不要改代码/配置/计划/卡数后恢复。训练过程中不要把benchmark输出当正式模型。若只想先跑两个全量参照，可分别手动执行：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29513 train_standalone.py \
  --config configs/mfnet_standalone_seed42_v1.json --modality rgb \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --output ../outputs/mfnet_standalone_oof3_seed42_v1/models/full/rgb --verify-data
```

完成后将modality/output末尾的rgb同时换成thermal，执行第二组。之后再运行campaign会复用这两组已完成权重；手动与campaign保持相同卡数/配置。所有OOF阶段都在train784内部，不读取外部val/test图像。


## 2026-12-04：修复服务器OOF计划SHA/manifest启动报错

此异常出现在campaign读计划时，尚未启动任何训练。旧load_plan把计划自身SHA错误与完整manifest绑定不同合并为同一提示，不能据此断定实际原因。本地原计划载荷SHA及manifest绑定均通过；不能只把JSON内manifest_sha256改成服务器值来绕过。

本次修改 `rgbt/standalone.py`（拆开错误并打印期望/实际SHA；增加train内容指纹）与 `tools/make_mfnet_oof_split.py`（新增严格的--rebind-from）。新增 `protocols/mfnet_nested_oof3_seed42_v1_verified.json` 作为带train内容证据的源计划，原冻结v1文件保持原样。新文件与旧计划的blocks/folds完全一致，不重新抽折。train指纹包含类别、标签映射、train顺序、每图尺寸及RGB/T/Label内容SHA，排除路径/告警/无关统计等非train内容；计划自身SHA错误、train内容不同或真实文件SHA不同均拒绝重新绑定。教师仍要求与服务器当前完整manifest一致，不降低教师检查。

源验证计划payload SHA：c52bc3f251cff062e1f2b53e62b7a9500a11f642b720c1a5dba906b5c7e70695；train内容SHA：e174502cc5a42951ce12462c27f5cdc82732f986e609f4d02147444ef71c407a；折归属SHA：54dba5ff7a44ec8e2ad035167a1758868482ac1d5953604c74dce5c8cac53069。

服务器同步上述两个.py和新验证计划后，只执行一次：

```bash
cd /home/data/disk3/lhy/RGBT/RG
python tools/make_mfnet_oof_split.py \
  --data ../datasets/MFNet \
  --rebind-from protocols/mfnet_nested_oof3_seed42_v1_verified.json \
  --output protocols/mfnet_nested_oof3_seed42_server_v1.json
```

它先验证全部784张train的RGB/T/Label实际文件，再另存绑定服务器manifest的计划；不改场景块、外折、inner_train或inner_cal，不覆盖旧计划。完成后原campaign仅把 `--split-plan` 改成 `protocols/mfnet_nested_oof3_seed42_server_v1.json`，GPU6,7及其他参数保持。若验证失败，把新输出的具体SHA/内容错误回传，不能删校验或手动重算伪装。若server计划已成功生成，后续直接使用该计划，不重复生成覆盖。


## 2026-12-04：服务器train内容指纹不同，改用服务器数据生成新计划

用户回传：本地train内容指纹e174502cc5a42951ce12462c27f5cdc82732f986e609f4d02147444ef71c407a，服务器eb195ce286b617e81b6904d3115360a07f645dc9876351e2452a01de0ad83cf4；源计划自身校验已通过，重新绑定因内容指纹不符被正确拒绝。指纹也包含样本顺序、类别/映射字符串、尺寸及PNG文件字节SHA，单凭差异不能认定解码像素或标签语义改变，具体字段仍未比对。

本轮campaign停在训练前，无需强行迁移本地计划。正式数据以服务器已用于B0/B1训练的MFNet为准；现有生成器不带--rebind-from时，可在服务器重新读取train784的Label并按整块、同seed42/max-block32生成新的服务器计划，绑定服务器真实manifest。保留所有旧计划与原数据，不修改SHA，也不复用不同计划的模型/缓存。新计划折数/样本数以服务器打印结果为准，不冒充本地256/264/264已被复现。

```bash
cd /home/data/disk3/lhy/RGBT/RG
python tools/make_mfnet_oof_split.py \
  --data ../datasets/MFNet \
  --seed 42 --max-block 32 \
  --output protocols/mfnet_nested_oof3_seed42_server_v2.json
```

注意不传--rebind-from。生成完成后用新计划与新输出目录启动：

```bash
CUDA_VISIBLE_DEVICES=6,7 python -u tools/standalone_oof.py campaign \
  --data ../datasets/MFNet \
  --config configs/mfnet_standalone_seed42_v1.json \
  --pretrained ../weights/mit_b2.pth \
  --split-plan protocols/mfnet_nested_oof3_seed42_server_v2.json \
  --b0-checkpoint ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --moddrop-checkpoint ../outputs/mfnet_B1_moddrop_seed42_v1/best_clean_val.pth \
  --nproc-per-node 2 --master-port 29513 \
  --output ../outputs/mfnet_standalone_oof3_seed42_server_v2
```

生成器仍验证train784、标签SHA、完整块划分、三折覆盖/互斥和嵌套隔离；campaign仍要求两个教师的manifest与服务器数据一致。若教师数据身份也不符，必须继续定位，不能跳过。这一修正不要求重新准备数据或同步新增代码；只更新中文说明。服务器生成与真实训练待用户执行，本机不伪造对应服务器计划或结果。


## 2026-12-05：现有六个OOF参照的零训练拟合/泛化核验

本次新增 `tools/audit_oof_reference_fit.py`，只需将此文件同步到服务器RG/tools；现有四份训练/OOF源码不改动，以保持已训练检查点的代码SHA链。不新增配置、训练或缓存生成步骤。服务器计划与campaign目录使用此前实际完成的server_v2。

```bash
cd /home/data/disk3/lhy/RGBT/RG
CUDA_VISIBLE_DEVICES=6 python -u tools/audit_oof_reference_fit.py \
  --data ../datasets/MFNet \
  --split-plan protocols/mfnet_nested_oof3_seed42_server_v2.json \
  --campaign-root ../outputs/mfnet_standalone_oof3_seed42_server_v2 \
  --output ../outputs/audit_mfnet_oof_reference_fit_seed42_v1
```

单张空闲GPU即可，卡号6可按空闲情况替换。读取六个fold×模态的 `last_ep500.pth` 与现成温度/r缓存，仅对各自inner_train和未见target原图前向。全模型eval、Dropout关闭、参数冻结、inference_mode、FP32、原分辨率、单尺度无翻转；不重新拟合温度，不做BN重校准，不读取inner_cal/外部val/test图像。按实际折规模共4178次单图前向。

输出 `source_summary.txt`（中文逐类对照）、`source_report.json`（9×9矩阵及完整计数）、`per_class.csv`（6×9行训练内/目标折配对）、`model_summary.csv`（六模型mIoU）、`state_audit.json`（参数与BN状态）。target额外核对原r与当前softmax(z/T)[GT]，绝对误差阈值1e-5；T直接复用。输入、GT、检查点、索引及r文件SHA均校验。每个split完成后保存进度；同一命令末尾加 `--resume` 可复用已完成split，身份改变则拒绝续跑。

IoU零并集记0，Recall无GT记NA；汇总OOF只合并三个互斥target混淆矩阵，不把重叠inner_train加总冒充独立数据。训练内高而target低提示当前模型泛化差距；两边都低提示训练内未充分识别，仍不证明模态本身不可学。检查点和r不匹配时直接报错，不能删除校验强行跑。

本地验证使用临时CPU合成数据及实际Standalone网络，六模型预览CLI、ignore255、缺失类NA、r逐像素一致、全state/BN不变、resume及篡改r拒绝均通过；临时文件已清理。此验证不代表服务器正式数据结果，待回传source_summary。


## 2026-12-05：暂停PGPD，先全量参照配对，再仅跑Arm2均匀Logit KD

本轮只新增3个代码文件，服务器需要全部同步：

- `rgbt/logit_kd.py`：配对Clean/缺失输入、全局缺失像素KD及合成DDP梯度核验。
- `train_logit_kd.py`：独立Arm2入口，沿用原Moddrop训练与保存助手，结束后自动val18。
- `tools/evaluate_logit_kd.py`：只允许MFNet val，提供pair/val18两个子命令。

没有新配置。仍用已有 `configs/mfnet_b1_moddrop_seed42_2gpu_bs8_v1.json`。不修改vendor/cmx、历史训练/OOF四份源码，不删除既有r缓存；该缓存仅作诊断，PGPD Arm4/5/6/7不运行。不打开MFNet/FMB test图像或标签，不加载sealed_unseen协议。

### 先做全量参照正确性配对

```bash
cd /home/data/disk3/lhy/RGBT/RG
CUDA_VISIBLE_DEVICES=6 python -u tools/evaluate_logit_kd.py pair \
  --data ../datasets/MFNet \
  --campaign-root ../outputs/mfnet_standalone_oof3_seed42_server_v2 \
  --moddrop-checkpoint ../outputs/mfnet_B1_moddrop_seed42_v1/best_clean_val.pth \
  --output ../outputs/mfnet_full_reference_pair_val_seed42_v1
```

使用已完成campaign的全量RGB/T最佳检查点和Moddrop最佳检查点，FP32/原图/SS无翻转、全eval/冻结参数。输出 `source_summary.txt`、`pairing.csv`、`metrics.csv`、`source_report.json`、`state_audit.json`。四格都对/仅RGB对/仅T对/都错按overall、day、night与GT前景合计/9类分别统计；分母是对应GT像素，四格和为100%，不是IoU。昼夜按val文件名D/N，绝不用test分组列表推断。Moddrop三种输入的逐类IoU同时输出；pairing.csv另列每格中Moddrop正确像素数，便于计算单模态正确但融合出错的数量。三种Moddrop输入共用同一份模型权重。整体IoU由混淆矩阵合并计算，不是昼夜mIoU平均。

### 再运行唯一训练臂Arm2 H0

```bash
CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port=29521 train_logit_kd.py \
  --config configs/mfnet_b1_moddrop_seed42_2gpu_bs8_v1.json \
  --data ../datasets/MFNet --pretrained ../weights/mit_b2.pth \
  --teacher ../outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --baseline-checkpoint ../outputs/mfnet_B1_moddrop_seed42_v1/best_clean_val.pth \
  --output ../outputs/mfnet_Arm2_H0_logitKD_seed42_2gpu_v1 \
  --verify-data
```

两张空闲卡，示例物理卡6/7，各卡BS4、全局BS8；与原Moddrop训练world_size必须一致。仍为seed42/500轮、AdamW6e-5、wd0.01、10轮warmup/poly0.9、原几何增强、BN/SyncBN、AMP、TF32/benchmark、常驻worker、每25轮Clean val选模，禁止AuxHeads与r。启动会读取Moddrop元数据严格核对配置，并核对新学生初始state SHA等于原Moddrop。新学生从同ImageNet预训练起步，不从Moddrop最佳权重续训。

训练设计概率80% Clean/10% RGB-only/10% Thermal-only，保留原seed/epoch/sample_id的缺失事件和方向；每轮记录实际三类样本计数，不把有限样本数伪称精确80/10/10。教师使用同几何Clean两路输入；仅本卡有缺失的样本需教师前向，eval+no_grad，参数冻结，教师创建不消耗学生后续RNG。全局N=0时所有rank同步跳过教师/KD；本卡N=0但别卡N>0时仍保留图连接的零KD。

KL方向teacher||student，tau=2、lambda=1，Omega只包含缺失样本GT0..8有效像素，含背景0、排除255。KD=`4 * world_size * 本卡KL像素总和 / 全局Omega像素数`，DDP平均梯度后等价全局均值。第1轮打印全局平均L_CE/L_KD与N；每轮写mean_CE/mean_KD。

保留原B1_moddrop的CE：各卡有效像素均值后DDP平均，不偷偷改成全局像素均值。合成梯度检查让各卡CE有效数相同，刻意设置缺失数不均，验证有一rank没有缺失、全局N=0和混合缺失方向；精度容差明确记录。它验证损失/DDP归一化，不声称带任意padding的原CE、BN、Dropout、AMP单/双卡训练轨迹逐位一致。训练启动前会在实际进程组再次检查，失败立即停止。

正式500轮保存 `best_clean_val.pth` 与 `last_ep500.pth`（训练中另有last.pth用于恢复）。训练局部CUDA引用释放后，自动在一张卡上用严格FP32跑3份权重：原Moddrop best、Arm2 best、Arm2 last500，各自val18且分昼夜。无需再手工逐份评测。输出位于训练目录 `val18_comparison/`：

- `source_summary.txt`、`comparison.csv`：Clean、RGB-only、Thermal-only、Missing_only_mean、15项退化均值，三组权重并排及增益pp，含overall/day/night。
- `metrics.csv`、`per_class_comparison.csv`：18条件×3分组的9类IoU及逐类并排增益。
- `source_report.json`、`state_audit.json`：完整矩阵、评测进度和只读状态核验。

若训练已完成、仅自动评测被中断，单独恢复评测（不重训）：

```bash
CUDA_VISIBLE_DEVICES=6 python -u tools/evaluate_logit_kd.py val18 \
  --data ../datasets/MFNet \
  --arm2-root ../outputs/mfnet_Arm2_H0_logitKD_seed42_2gpu_v1 \
  --moddrop-checkpoint ../outputs/mfnet_B1_moddrop_seed42_v1/best_clean_val.pth \
  --output ../outputs/mfnet_Arm2_H0_logitKD_seed42_2gpu_v1/val18_comparison \
  --resume
```

本轮本机只验证实现，正式配对和Arm2训练未执行。CPU双进程Gloo实际测试最大梯度差3.47e-18；18个真实train样本覆盖三epoch/全部缺失方向，与原Moddrop输入/GT/计划逐元素一致；初始SHA仍49187f1486259963beda29a808349c83f6f9762cca64cfba737e3a12c284b4f5。实际CMX+ImageNet完成合成CE+KD前反向且教师state/梯度冻结；真实网络临时合成pair、三检查点val18、resume及486条逐类对照通过，未读取真实val/test。独立代码复核后修复自动评测前显存引用，最终复核无遗留问题。临时验证数据已清理，不新增永久测试/结果缓存/依赖。正式结果回来先汇报，不自动展开其他臂。
