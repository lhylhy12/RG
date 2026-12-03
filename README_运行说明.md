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

服务器也已采用同级布局：代码 `/home/data/disk3/lhy/RGBT/RG`，数据 `/home/data/disk3/lhy/RGBT/datasets`，预训练权重 `/home/data/disk3/lhy/RGBT/weights`。从RG运行时使用 `--data ../datasets/MFNet`、`--pretrained ../weights/mit_b2.pth`。训练输出仍在RG/outputs；诊断的 `--checkpoint` 继续指向该次训练的best.pth，不因预训练目录移动而改变。数据与权重由命令行传入，无需改模型或配置。

本机整理数据和代码，训练由用户在 3×3090 服务器运行。当前建立可信基线与固定考卷，已完成MFNet基线训练及test/val的18项评测，尚未加入新的融合模块。不生成任何压缩包。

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
  --output outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1 \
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
  --output outputs/mfnet_b2_bs8_seed42_baseline_v1 \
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
  --output outputs/mfnet_single_gpu_bs8_smoke_seed42 \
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
  --output outputs/mfnet_single_gpu_smoke_seed42 \
  --benchmark-epochs 3 --verify-data
```

此处直接用python启动一个进程。整理后应得到train784/val392/test393，test_day205/test_night188。原始RGBA数据仍只读；整理过程会生成新目录和清单，不能把原始目录直接传给训练入口的--data。不要仅复制或手工伪造manifest。

单卡配置每轮393步，三轮计划1179步，第三轮结束后验证val392；实际AMP跳步数另记。输出在 `outputs/mfnet_single_gpu_smoke_seed42/timing_summary.json`，只代表该单卡BS2配置，不能直接当作三卡BS6耗时。当前仍无服务器实测结果。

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
  --pretrained ../weights/mit_b2.pth --output outputs/mfnet_speed_seed42 \
  --benchmark-epochs 3 --verify-data
```

前三轮按原500轮计划的warmup学习率运行，第三轮后验证val392。查看 `outputs/mfnet_speed_seed42/timing_summary.json`：剔除首轮后的每轮秒数、秒/步、样本/秒、所有rank最大显存、验证耗时和预算外推。训练计时包含数据加载、反传与同步，不含验证和存盘。**测速权重不是正式基线，正式训练从ImageNet重新开始。** 若AMP有非有限loss会立即中止；记录AMP溢出跳步数，不能带着持续溢出进入正式实验。必要时用新输出目录加 `--precision fp32` 重测，两种精度的结果分别记录。

## 原始三卡正式训练命令（历史参考，当前执行顶部单卡BS8方案）

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 train_baseline.py \
  --config configs/mfnet_b2_seed42.json --data ../datasets/MFNet \
  --pretrained ../weights/mit_b2.pth --output outputs/mfnet_b0_seed42 --verify-data

CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 train_baseline.py \
  --config configs/fmb_b2_seed42.json --data ../datasets/FMB \
  --pretrained ../weights/mit_b2.pth --output outputs/fmb_b0_seed42 --verify-data
```

两条命令顺序运行，不能同时占同三张卡。正式训练保留 `run.json`、`epochs.jsonl`、`last.pth`，MFNet另有按val选出的 `best.pth`。恢复时在相同命令后加 `--resume outputs/对应目录/last.pth`，必须保持配置、世界大小、数据、协议与代码一致；只恢复已完整保存的epoch。

## 正式基线的完整考卷

```bash
CUDA_VISIBLE_DEVICES=0 python eval_robust.py \
  --data ../datasets/MFNet --split test --checkpoint outputs/mfnet_b0_seed42/best.pth \
  --output outputs/eval_mfnet_b0_seed42 --verify-data

CUDA_VISIBLE_DEVICES=0 python eval_robust.py \
  --data ../datasets/FMB --split test --checkpoint outputs/fmb_b0_seed42/last.pth \
  --output outputs/eval_fmb_b0_seed42 --verify-data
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
  --checkpoint outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --output outputs/eval_mfnet_b2_2gpu_bs8_fast_seed42_v1_test_msflip \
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
p = Path("outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/run.json")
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
  --checkpoint outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --output outputs/eval_mfnet_cmx_clean_seed42_val18_ss_20261203 \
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
  --checkpoint outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --baseline-report outputs/eval_mfnet_cmx_clean_seed42_val18_ss_20261203/source_report.json \
  --output outputs/diagnose_mfnet_cmx_clean_seed42_val_v1 \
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
  --checkpoint outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --output outputs/dev_mfnet_b0_val18_local_v1 --verify-data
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
  --checkpoints cmx_seed42=outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth method_seed42=outputs/your_method_seed42/best.pth \
  --campaign-output outputs/sealed_mfnet_campaign_v1 \
  --output reports/sealed_mfnet_freeze_v1.json \
  --confirm-no-heldout-exposure
```

`--confirm-no-heldout-exposure`是对下游训练/开发记录核查后的声明，不是自动证明。登记只读取manifest、方案和权重文件计算SHA，不读评测图像、不运行模型。FMB另行登记自己的全1220训练后最终权重和manifest；不要拿MFNet登记跨数据集使用。

随后对每个已登记run执行（示例为baseline）：

```bash
CUDA_VISIBLE_DEVICES=0 python -u tools/eval_stress_protocol.py run \
  --protocol protocols/sealed_unseen_v1.json \
  --data ../datasets/MFNet --split test \
  --checkpoint outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --freeze-record reports/sealed_mfnet_freeze_v1.json --run-id cmx_seed42 \
  --output outputs/sealed_mfnet_campaign_v1 --verify-data
```

一次是指整次冻结评测活动覆盖预登记的全部方法/种子，并非只测一个模型。run ID、权重、协议、代码、数据manifest和活动目录都要匹配；没有冻结记录则不运行封存。中断只允许同身份追加 `--resume`；已完整的条件校验后复用，不再前向，不可借结果换权重/改参再来。JSON封存是预注册与反馈隔离，不是加密保密或不可绕过的安全系统。

输出沿用中文 `source_summary.txt`、逐类 `metrics.csv`、完整 `source_report.json`、逐条件/逐图混淆矩阵及模型 `state_audit.json`；候选未见、家族迁移、缺失编码及Clean分别汇总，不能混成“未见均值”。本次只完成协议和实现，正式开发/封存数据评测均未启动。
