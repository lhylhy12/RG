# RGB-T 研究记录

## 2026-11-30：建立 CMX B2 基线与固定鲁棒性考卷

### 本轮目的

先建立可核查的数据、权重和评测协议，再由服务器完成测速与基线训练。当前不增加新融合模块，不把下载的官方权重成绩当成自己训练的成绩。不生成压缩包。

### 使用的原始材料

- 代码：`F:\RGBT\RGBX_Semantic_Segmentation`。
- MFNet：`F:\RGBT\ir_seg_dataset-20261130T014327Z-1-001\ir_seg_dataset`。
- FMB：`F:\RGBT\FMB`，实际有 `train/train` 和 `test/test` 两级目录。
- 权重：`F:\down\CMXPTH\mit_b2.pth` 与 `MFNet_CMX+Segformer-B2_59.0.pth`。
- 工作副本：`C:\Users\27176\Desktop\实验\代码\RGBT_CMX`。原始文件不改动。

原代码33个文件逐字节保留在vendor/cmx，基于commit `e251d860aebc2f583a6c4919877e6bebe7f1aff3`，每个文件SHA保存在snapshot。ImageNet权重SHA256为 `ced22617efb7bae3c34ad0a80f20a9b8afb4d27368cb0835a23456baa9d0e092`，复制到weights并固定在配置内。

### 全量数据审计实测

| 数据 | 训练 | 验证 | 测试 | 分辨率 | 标签 |
|---|---:|---:|---:|---|---|
| MFNet | 784 | 392 | 393 | 全部480×640 | 三个划分均0–8，无255 |
| FMB | 1220 | 无官方val | 280 | 全部600×800 | train为0–14；test缺类别13；无255 |

MFNet test中day205、night188，二者无交叠且并集等于test。原训练列表1568行，包含784个翻转副本ID，对应784个原图ID；本次只保留原图，训练入口在线随机翻转。另有37张未列入官方划分的图片，不加入训练和评价；具体ID已记录。RGBA通过Pillow读取，RGB保存前三通道，热图保存第四通道；没有把热图当透明度合成。

FMB三路文件主名完全对应。1500张红外图虽然是RGB文件，三个通道逐像素相等，保留原文件。两个数据集已检查划分ID互斥与跨划分RGB+T内容重复，没有发现交叠/相同图像对。所有输出图像与标签逐文件SHA重新验证通过，共9207个文件。准备数据与清单约1.83GB（十进制）。

MFNet清单SHA：`1587ab220556fae41fb3106a4145f75e18da5a04803ae5cd711e664ba84efa1b`。

FMB清单SHA：`258cd51aeb0fb56c8f4f17cc1eb4409ac355528c42a17f9be67330cda7ea732b`。

### 本轮实现

1. `prepare_data.py`：无损整理，检查标签值、尺寸、配对、划分、内容重复与文件SHA，生成相对路径清单；重跑只接受相同内容，不覆盖不同文件。
2. `train_baseline.py`：沿用原CMX B2+MLPDecoder，独立训练入口支持torchrun/DDP、SyncBN、AMP、确定性逐样本增强、断点恢复、逐轮耗时与所有rank最大显存；训练不打开test图片。
3. `eval_robust.py`：同一权重评测clean、RGB-only、T-only与五种退化的三级强度，共18条件。支持条件级恢复、身份与SHA核验；评测前后对模型全部参数和buffer计算SHA。
4. `preflight.py`：校验vendor原码未变、ImageNet权重双流加载覆盖率、最小只读CPU前向；可选严格加载官方MFNet分割检查点。
5. `tests/test_protocol.py`：12项CPU测试通过，覆盖确定性退化、原始数组不变、单路退化、缺失口径、常量图模糊、训练增强重复性、标签ID保持、SHA篡改拒绝、全局混淆汇总以及FMB背景/缺席类口径。

### 必须保持的比较口径

本轮叫“原CMX架构的受控基线”，不宣称完整复现论文的所有训练细节。仓库默认配置是NYUv2，不能照抄后称为MFNet配置；原loader还存在颜色读取标志与转换枚举混用的问题。本轮显式使用RGB，Pillow双线性图像缩放、最近邻标签缩放。

3卡初始总BS6、每卡2，seed42；沿用通用AdamW lr6e-5、weight decay0.01、10轮warmup、poly0.9、500轮作为测速预算。MFNet每轮131步，FMB每轮204步。500轮是否保留，要在服务器真实测速后确定，不能现在承诺耗时或复现分数。

MFNet用val392选择best；FMB训练全1220，固定末轮，不用test选epoch。若以后做训练内开发集，应另开协议。后续创新必须和同预算、同精度、同增强的强基线比较。

FMB并列报告15类全GT、14类全GT、14类忽略GT0。零并集类别IoU记0，固定分母，同时报告GT实际出现类别均值。测试集类别13没有GT像素，因此不能把两种类别分母的结果混为同一mIoU。

缺失=归一化后输入张量置0；退化只改指定路的像素，不动GT。种子使用SHA256，不使用Python进程随机hash。合成退化仅作为固定研究压力测试，不能声称真实故障标签。

### 当前进度与下一步

数据审计、无损整理和12项CPU数据/协议测试已完成。训练更新0；没有自己训练的mIoU或服务器耗时结果。本机独立CPU PyTorch依赖下载长时间未完成，已停止该安装，没有执行完整模型前向。模型权重/前向兼容性仍待服务器运行 `preflight.py` 验收；当前不存在通过的 `reports/preflight.json`，不可认为已通过。此限制已记录在 `reports/local_readiness.json`，三卡DDP/AMP同样待服务器实测。

服务器先运行README中的安装/校验命令和MFNet三轮测速。回传 `timing_summary.json` 与训练日志，确认步速、显存与AMP稳定性后锁定正式预算。然后训练两套B0，完成固定18组考卷，再根据真实逐类退化表选择下一项研究修改。

### 补充：明确虚拟环境状态

本机 `.venv-rgbt` 位于工作区父目录，Python3.12.5，数据整理依赖已就绪，但缺少torch和torchvision，不能作为完整模型运行环境。服务器尚未建立训练环境。新增 `environment-server.yml`，创建独立 `rgbt-cmx`（Python3.11、torch2.5.1+cu121、torchvision0.20.1+cu121）。新增 `check_environment.py`，检查依赖导入、版本、CUDA、可见GPU和NCCL，并在每张可见GPU运行一次小运算。该服务器配置尚未在用户的3×3090服务器上执行；不能把文件已写好等同于环境已安装。

## 2026-12-01：服务器启动错误定位与启动前检查

后续工作目录固定为 `F:\RGBT\RGBT_CMX`。服务器本次命令在 `/home/data/disk3/lhy/RGBT/RG` 执行，环境提示为rgbt-cmx，但未完成训练启动。

日志显示两个独立问题：一是 `CUDA_VISIBLE_DEVICES=0` 仅开放1张卡，却启动了3个进程，rank1/2选择不存在的逻辑GPU时出现invalid device ordinal；二是服务器当前相对目录下缺少 `datasets/MFNet/manifest.json`。后者只能说明指定路径不存在，不能据此判断数据完全没上传，也不能通过手工创建清单解决。

本机完整准备数据位于 `F:\RGBT\RGBT_CMX\datasets\MFNet`，清单存在。服务器应复制完整目录，或者将 `--data` 指向已有准备数据的绝对路径。完整数据必须包含manifest.json、RGB、Thermal、Label与splits，原始images/labels目录不能直接作为该入口的--data。

新增 `rgbt/launch.py` 与9项启动检查回归测试；训练入口在CUDA设备选择和NCCL初始化前检查本机可见卡数、每机进程数、配置、权重、准备数据目录、清单SHA与批量整除关系。`--verify-data` 的文件SHA校验与预训练文件SHA核验也提前到通信组初始化之前。不改变模型、训练预算、增强或评测口径。本次失败未形成训练指标；GPU计算和训练仍待用户服务器重新执行验收。

本轮CPU合成测试共21项通过（新增启动回归9项+原有数据/协议12项），变更Python文件AST解析通过。此结果不代替服务器的CUDA、DDP或模型前向验收。

## 2026-12-01：按服务器实际路径改为先单卡试跑

用户确认代码目录为 `/home/data/disk3/lhy/RGBT/RG`，MFNet原始目录为 `/home/data/disk3/lhy/RGBT/ir_seg_dataset`，FMB测试目录为 `/home/data/disk3/lhy/RGBT/FMB/test`，并明确先使用单卡。本轮在服务器原始MFNet数据上运行prepare_data生成RG/datasets/MFNet即可，不必强制重新上传本机完整数据；此前相对路径缺清单的错误与原始数据已经上传并不矛盾。

新增 `configs/mfnet_b2_seed42_single_gpu_smoke.json`，总BS2、workers2、GPU0单进程；保持其余原配置不变，单独标记冒烟协议。正式总BS6配置保留供后续锁定预算时使用。每轮393步，三轮计划1179步，第三轮后验证val392；只测流程和该单卡配置性能，不将冒烟权重作为正式基线结果。

README开头新增可以直接执行的服务器绝对路径命令：整理原始MFNet→核验→模型preflight→单卡三轮。FMB整理时使用FMB父目录，必须train/test齐全；当前仅已知test路径，不能认定服务器已有训练部分。所有服务器命令仍待用户执行，不记录虚构训练结果。

## 2026-12-01：服务器MFNet准备完成，模型检查等待补齐vendor

用户回传服务器日志确认：MFNet原始数据整理完成，train784/val392/test393、test_day205/test_night188；verify_data逐文件SHA检查通过。随后preflight在读取 /home/data/disk3/lhy/RGBT/RG/vendor/cmx_snapshot.json 时失败，尚未执行权重加载和模型前向。

本机 F:\RGBT\RGBT_CMX\vendor\cmx_snapshot.json 存在（3352字节），其记录的33个原版文件逐项SHA核验全部一致。此次处理为补齐服务器代码目录：将本机完整vendor同步至RG/vendor，保留cmx_snapshot.json与cmx子目录。现有服务器MFNet整理结果继续使用，不更改数据或训练协议。模型与GPU训练尚待后续验收。

## 2026-12-01：服务器原版模型构建通过，等待权重文件就位

用户回传preflight日志已完成SegFormer-B2、MLPDecoder和初始化，说明本次已越过vendor清单检查及模型导入/构建。当前失败为服务器相对路径weights/mit_b2.pth不存在，尚未验证实际预训练加载和只读前向。应将本机F:\RGBT\RGBT_CMX\weights\mit_b2.pth同步到/home/data/disk3/lhy/RGBT/RG/weights/mit_b2.pth，或以--pretrained传服务器已有文件的绝对路径。文件大小98887027字节，SHA256为ced22617efb7bae3c34ad0a80f20a9b8afb4d27368cb0835a23456baa9d0e092。无需因此改动模型或重做数据整理；训练仍未启动。

## 2026-12-01：修正双编码器加载检查对BN计数缓冲的误判

用户补齐权重后，preflight进入load_imagenet并抛出“双编码器加载覆盖率异常”。这是本项目包装加载器的检查逻辑错误，不是已证实的权重损坏。原逻辑计算未预训练状态应有156键，却要求与PyTorch返回的missing_keys完全相等；PyTorch2.5.1会为旧式无版本元数据状态自动补8个BatchNorm的num_batches_tracked，实际missing_keys只有148键，造成误判。

在本机隔离环境补齐CPU PyTorch2.5.1+cpu、torchvision0.20.1+cpu，使用F盘原始CMX模型和同一份mit_b2.pth，已复现原错误，8键差异全部为FFMs中的BN计数。机制核对见[PyTorch2.5.1 BatchNorm源码](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/modules/batchnorm.py#L102-L132)。

修正文件为 `F:\RGBT\RGBT_CMX\rgbt\model.py`：完整核验332个主编码器键、映射到两路664键；将映射与融合层刚初始化的156项状态合并为完整状态字典，再strict=True加载；加载后逐项确认预训练值一致、所有融合参数与buffer均未改变。未识别分支、第二路不完整、缺少编码器键或shape错误仍被拒绝。模型结构、初始化算法、数据、增强、学习率和训练预算不变。

新增8项实际PyTorch回归测试，覆盖原BN行为、BN/SyncBN双流加载与融合保持、旧式非zip权重、model包装/DDP前缀、编码器缺键/shape错误/不对称/未知分支拒绝。加上原有21项，共29项通过，无跳过。使用实际权重完成CPU preflight：模型66,565,521参数，输出1×9×64×96且有限，前后参数/buffer SHA不变，原版vendor文件SHA全部通过。CPU检查不产生训练更新，不代表服务器CUDA训练已通过。证据保存为reports/preflight_local_cpu_20261201.json及相应回归日志；服务器需同步rgbt/model.py后重新验收。

## 2026-12-01：服务器preflight通过，进入单卡三轮试跑

用户回传服务器日志：在/home/data/disk3/lhy/RGBT/RG、rgbt-cmx环境执行python preflight.py --pretrained weights/mit_b2.pth，已打印“COMPLETE: 原版代码、预训练覆盖率、只读最小前向通过”。该结果确认服务器原版代码SHA、双流预训练加载和CPU只读前向验收通过；不是CUDA训练结果。

下一步按已建立的mfnet_b2_seed42_single_gpu_smoke.json，GPU0单进程、总BS2、seed42，执行benchmark-epochs 3；每轮393步，第三轮后验证val392。等待用户回传timing_summary.json与终端日志后再评估AMP稳定性、峰值显存及正式预算。当前不记录任何未实际获得的mIoU或训练耗时。

## 2026-12-01：单卡测速前补齐服务器配置文件

用户已通过服务器preflight，随后训练入口在读取configs/mfnet_b2_seed42_single_gpu_smoke.json时出现FileNotFoundError，尚未进入训练。本机F:\RGBT\RGBT_CMX\configs\mfnet_b2_seed42_single_gpu_smoke.json存在，字段核对为单卡总BS2、workers2、seed42、FP16，正式基础配置仍为总BS6。提供服务器从此前已使用过的configs/mfnet_b2_seed42.json派生同一单卡配置的命令，仅修改protocol/global_batch/workers_per_rank/purpose四项。此处理不重新准备数据或下载权重，训练结果仍待实际执行。

## 2026-12-01：服务器单卡BS2三轮完成，记录真实速度

用户回传完整timing_summary。剔除首轮后123.526秒/轮，约0.3143秒/步；峰值allocated4.444GiB、reserved4.760GiB；val392验证36.931秒。loss从1.38927降至0.67018、0.36339。三轮1179计划步，成功更新1177；AMP累计跳步2次均发生于第一轮，之后两轮无新增。

第3轮val mIoU9=26.5165%、OA=95.1338%。重新按混淆矩阵计算一致，总像素392×480×640，GT行和与本地val直方图一致。类别0占GT92.03%，OA不能替代mIoU。按当前warmup10轮设置，第3轮仍在warmup，末步lr约1.7985e-5，不能据此判断最终模型效果。

当前BS2速度外推500轮训练本体17.156小时，另加每25轮验证约0.205小时及存盘。这个配置不符合此前0.5–2小时整训的笼统估计，后续以实测定预算。完整回传结果与分析已保存reports/mfnet_single_gpu_bs2_timing_20261201.json、reports/mfnet_single_gpu_bs2_analysis_20261201.md；来源为用户粘贴，暂未取得run.json。

保持单卡，新增configs/mfnet_b2_seed42_single_gpu_bs8_smoke.json，试测BS8吞吐。其余模型、分辨率、lr、FP16、seed42、workers2与warmup不变，使用独立输出目录。BS8每轮99步、三轮297计划步；这不是与BS2同更新预算的精度对照。显存余量仅支持尝试，不能据4.44GiB占用断言大batch一定加速。正式批量与预算仍待该对照结果，当前无正式训练结果。

## 2026-12-01：单卡BS8试跑完成，确定正式MFNet基线起点

用户回传BS8三轮timing_summary：后两轮平均74.364秒/轮，吞吐约10.65样本/秒，峰值allocated14.861GiB/reserved15.949GiB。相比BS2的123.526秒/轮，用时减少39.80%，约1.66倍速度。三轮297计划步、296次成功更新；只有首轮1次AMP跳步，后两轮无新增。第3轮验证36.840秒。

BS8第3轮mIoU9=23.5331%，低于BS2的26.5165%，但成功更新仅296对1177且都处warmup，不能据此判断最终精度优劣。重算BS8混淆矩阵mIoU一致，GT行和与本地val清单完全一致，像素总数为392×480×640。原始粘贴结果已保存reports/mfnet_single_gpu_bs8_timing_20261201.json，对比见reports/mfnet_bs2_bs8_comparison_20261201.md。

选择单卡BS8作为正式MFNet受控基线起点，新增configs/mfnet_b2_seed42_bs8_baseline_v1.json：seed42、FP16、workers2、lr6e-5、warmup10轮、poly0.9、500轮，每轮99步，共49,500计划步；每25轮val392选best，训练和选模不读test图像。模型和数据增强不改。新输出目录为outputs/mfnet_b2_bs8_seed42_baseline_v1，正式训练从ImageNet重新开始，不从测速checkpoint恢复。

按本次BS8速度，500轮训练本体10.328小时，20次验证约0.205小时，合计约10.53小时加存盘及波动。该值为外推，正式训练尚待用户执行；当前仍无正式基线mIoU。请在第25轮验证后提供日志与run.json，以核对真实设备、代码/数据身份及学习曲线；此检查不代表用test调参。

## 2026-12-01：用户指定性能选项与两卡总BS8

用户明确要求不再关闭cuDNN benchmark与TF32，改用两张GPU、总BS8每卡4，并指出workers_per_rank=2及persistent_workers=False的开销。按此要求更新F:\RGBT\RGBT_CMX\train_baseline.py、rgbt/data.py，新增configs/mfnet_b2_seed42_2gpu_bs8_fast_v1.json。

新配置开启benchmark、matmul/cuDNN TF32；deterministic=False且use_deterministic_algorithms(False)，不再默认设置CUBLAS确定性工作区。每卡4个worker，共8个，persistent_workers=True、prefetch_factor=2、pin_memory=True，采用spawn进程。实际后端、loader、SyncBatchNorm和解码缓存预算写入run.json并在启动时打印；训练中验证的TF32状态也明确记录。

为防止persistent worker复制的dataset停留在旧epoch，新增EpochTaggedSampler，将(epoch,index)随取样任务传入worker；worker按epoch重新构造同一全局随机顺序和逐样本增强。该方式不依赖主进程修改dataset属性自动传播。DataLoader使用独立随机数生成器，避免worker启动消耗模型随机数流。新增每worker最多256MiB的只读原图解码LRU缓存，共约2GiB上限；缓存不包含随机增强结果，随机Pillow缩放保持原协议。缓存不能保证所有样本都命中，也没有消除全部读取/缩放成本。

本机37项测试全部通过（原29项+新增8项），无跳过；真实spawn模式下验证worker PID跨epoch保持、epoch0→1→0增强正确更新且与0 worker结果逐像素一致；验证两rank索引分片、缓存字节上限与不改变输入/标签、后端开关实际为true。配置与真实MFNet清单检查通过：总BS8÷2=每卡4、99步/轮、500轮49,500计划步。原版vendor未改动。当前没有两卡CUDA/NCCL运行结果，不能宣称速度翻倍。

正式命令改为CUDA_VISIBLE_DEVICES=0,1、torchrun --standalone --nproc_per_node=2，独立输出outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1。其余输入、模型、lr、训练轮数和选模规则保持；从ImageNet重新开始，不直接恢复单卡测速权重。旧单卡严格后端测速作为历史实测保留，不能与新性能模式作严格同设置速度归因。

## 2026-12-01：双卡启动仍使用服务器旧版文件，须整组同步

用户双卡命令在读取configs/mfnet_b2_seed42_2gpu_bs8_fast_v1.json时失败。日志同时显示train_baseline.py在第230行调用main、第46行仍为cfg=read_json(args.config)，与F盘已加入configure_backends、EpochTaggedSampler的新版入口不同。因此当前不只是缺JSON；仅在服务器生成配置文件仍会沿用旧的benchmark/TF32/worker设置。训练尚未开始，也没有可用于判断NCCL或双卡速度的结果。

同步建议按三项完整更新：F:\RGBT\RGBT_CMX\train_baseline.py到服务器RG/train_baseline.py；rgbt整个文件夹到RG/rgbt；configs整个文件夹到RG/configs，保留层级。这样一并包含launch、数据worker逻辑、修复后的模型加载器和新配置。服务器datasets、weights、outputs继续保留。启动前检查新入口关键函数与配置性能字段，再重新执行双卡命令。


## 2026-12-01：按用户要求缩减额外改动

去掉主动增加的解码LRU缓存、配置字段和相关缓存测试；保留用户要求的benchmark/TF32、两卡总BS8每卡4、每卡4个常驻worker，以及常驻worker必须的epoch传递修正。以后交付首先明确新增与修改文件，以及哪些文件必须同步服务器；测试与报告不作为运行必需上传文件。本轮只清理已有文件，不新增辅助文件。


## 2026-12-02：MFNet两卡BS8正式500轮完成

来源为用户粘贴的服务器timing_summary，原始副本保存reports/mfnet_b2_2gpu_bs8_fast_500ep_timing_20261202.json；附件SHA256为99b015a1b140103219cd54c91e3d8f11d9896ee34dd37c1312139a5444e1d474。本次不改运行代码或配置，仅保存结果并更新本记录。尚未获得run.json，因此不把后端标志、实际设备与代码SHA当作已核实信息。

500条epoch按1至500连续，benchmark_only=false；按每25轮验证，共20次。计划49,500步，成功更新49,484，累计AMP跳步16次（约0.0323%），是零星跳步，不应表述为完全无溢出。各轮updates+skipped均等于epoch×99，loss/时间均有限。末轮loss=0.01213915。

稳定49.4063秒/轮，单卡最大allocated显存8.1372GiB，reserved最大8.5GiB。记录内训练时间求和6.86258小时，验证求和0.10664小时，合计6.96922小时（约6小时58分钟），不包括存盘、启动校验等未计时开销。不能将这个合计冒充完整作业墙钟时间。

最佳val mIoU9=62.9106%，epoch400；末轮val mIoU9=62.1322%，低0.7784个百分点。代码按val选best.pth，应使用best而不是默认使用last做后续测试；实际best.pth元数据仍待服务器核对。所有20次混淆矩阵的mIoU重算一致，GT行和与本地val清单逐项一致，每次总像素392×480×640。后期指标在约61–63%间波动，尚无继续拉长训练的必要证据。

| 类别 | epoch400验证IoU（%） | epoch500验证IoU（%） |
|---|---:|---:|
| unlabeled | 97.8002 | 97.7862 |
| car | 87.0390 | 86.9963 |
| person | 71.8578 | 71.8760 |
| bike | 73.3442 | 73.5043 |
| curve | 38.3139 | 37.5225 |
| car_stop | 41.8397 | 39.6107 |
| guardrail | 43.4596 | 43.2824 |
| color_cone | 62.1692 | 60.6793 |
| bump | 50.3718 | 47.9326 |

62.91%是val选模指标；公开论文对比应使用独立test393结果。下一步锁定best.pth，在test上运行既定18组clean/missing/degraded考卷，输出overall/day/night与逐类指标。测试强度和权重不因test表现调整；后续方法开发仍用val选模。

运行已有eval_robust.py即可，本次不新增评测脚本或配置。该脚本使用既定FP32评测口径，TF32关闭；训练后端设置保持，不因本次结果修改。请同时提供run.json，以核对world_size、per_gpu_batch、backends和train_loader是否实际生效；仅有timing_summary不能证明这些字段。


## 2026-12-02：MFNet B0测试集完整缺失与退化评测

用户回传test393的18条件source_summary，结构化副本保存reports/mfnet_b0_test_robustness_20261202.json。条件均值仅有4位小数，文件明确保存这一精度；汇总比例保留原精度。此次只保存结果和分析，不新增配置、不修改运行代码。

| 口径 | mIoU9（%） | 相对clean下降（百分点） |
|---|---:|---:|
| Clean双模态 | 57.3708 | 0 |
| RGB-only（热像归一化输入置0） | 47.2019 | 10.1689 |
| Thermal-only（RGB归一化输入置0） | 44.2147 | 13.1561 |
| 两个缺失条件均值 | 45.7083 | 11.6625 |
| 含clean的三条件均值 | 49.5958 | 7.7750 |
| 15个退化条件均值 | 54.1568 | 3.2140 |

重度（3级）overall下降：RGB低光6.3901pp、眩光2.9459pp、运动模糊7.6587pp、热像噪声7.1419pp、热像坏块3.9901pp。不同退化强度不是经过物理等效校准，不能据此宣称现实中某类传感器故障更严重，只能在当前固定合成协议内排序。

夜间clean56.4554，缺热像降为39.8126（下降16.6428pp），白天缺热像仅下降3.8087pp；夜间热像噪声3级降为43.7364（下降12.7190pp），白天同条件下降2.7103pp。因此“夜间热像受损的敏感性”是当前优先检查的问题。缺RGB时day下降13.9058pp、night下降13.0659pp，说明不能据此把RGB判为无用或懒惰分支。这是同一融合模型的置零干预，不是独立训练的单模态基线。

同时，夜间保留3级带噪热像时43.7364%，仍高于把热像整路清零的39.8126%，差3.9238pp。对当前B0，不能把“检测到退化就硬丢弃整路”当成已验证的解决方案；训练从未见过缺失时，清零也有分布外因素，不能把这些下降全解释为新增模块的创新空间。

Overall指标由所有图像混淆矩阵汇总计算，不是day/night mIoU的加权平均；overall高于两个分组均值本身不等于代码错误。源summary里的FMB说明是通用输出文字，本次所有条件均是MFNet的mIoU9。

下一步先用同一固定考卷评测val，供后续方法开发；B0 test结果冻结留作比较。之后建立保持同架构、同初始化/预算的模态缺失与退化增强强基线，再判断模块净收益。普通增强能补多少尚未测量，不能从当前10–13pp缺失下降直接推断创新方法可获得同等提升。逐类损失需要metrics.csv或完整报告，目前摘要不足以判断行人/小目标等具体类别的损失。


## 2026-12-02：B0增加可选多尺度与水平翻转推理

用户要求在同一MFNet B0权重上增加多尺度和翻转。只修改eval_robust.py、README_运行说明.md、本记录；服务器运行只需同步eval_robust.py，不新增配置、缓存、测试文件，不打包，不重训。

默认SS路径保持尺度1.0、不翻转；新增--scales和--flip。此次固定尺度0.75/1.0/1.25及水平翻转，每张图6次前向；RGB与T同步变换，输出逆翻转、bilinear恢复原图尺寸后等权平均logits。FP32、TF32关闭、模型eval/inference_mode、原指标定义、缺失与合成退化参数保持。推理设置进入identity与完整报告，防止SS和TTA结果混用或跨设置resume。首先只跑clean test393，新的msflip输出目录；SS结果57.3708%保留作对照，所有设置预先固定，不按test涨跌再选尺度。

待服务器回传真实结果再填写增益，不预设+0.5至1.5pp。文中提到的官方58.2%的差距目前不能据此归因为其他人test选模或TTA；本项目本就是受控训练协议，需逐项核对才可声称复现。vendor的指数融合/滑窗流程与此次明确的logits等权平均不混称同一实现。

本机CPU验证通过：默认SS输出与直接model前向逐元素一致；位置敏感合成模型验证逆翻转无偏移；6个视图中两路同步变换，缺失路严格为0；原分辨率MFNet单样本的混淆统计与报告设置正确；真实CMX-B2结构在64×96输入上完成三尺度+翻转、输出有限且形状正确，全部参数与buffer的SHA前后一致。该真实结构检查使用随机初始化，只验证实现；正式best.pth的test393分数待服务器运行。验证未新增测试脚本或持久化临时输出。


## 2026-12-02：B0多尺度加翻转测试结果为负

用户回传MFNet test393的clean汇总。同一best.pth，FP32，尺度0.75/1.0/1.25，各尺度水平翻转，共6次前向，逆对齐后logits等权平均。仅记录用户提供的4位小数；未收到逐类CSV和完整混淆矩阵。

| 分组 | 原单尺度无翻转mIoU9（%） | 三尺度+翻转mIoU9（%） | 差值（百分点） |
|---|---:|---:|---:|
| overall | 57.3708 | 56.5469 | -0.8239 |
| day | 50.6882 | 49.3662 | -1.3220 |
| night | 56.4554 | 55.8584 | -0.5970 |

该固定多尺度+翻转组合没有收益，整体下降0.8239pp。后续沿用事先确定的单尺度、不翻转主协议，保留此组合为负结果，不根据test另挑尺度或翻转开关。不能据联合结果单独判定缩放或水平翻转谁有害，也不能把此前与文中官方58.2%的差距归因为没有TTA；尚未核对官方完整协议。

可能涉及缩放引起的小目标/边缘信息变化与不同视图logits幅值不一致，但当前摘要不足以验证这些机制，不预设具体类别。summary末尾汇总{}正常：此次只跑clean，未执行缺失和退化条件，不代表评测未完成。

下一步继续围绕训练期缺失与退化鲁棒性建立同架构强增强基线，策略开发用val；现有test数据只作为冻结比较结果。此次仅更新本中文记录，不修改代码、配置，不增加文件。


## 2026-12-02：更正训练加速改动的服务器同步状态

用户指出此前训练时，benchmark、TF32及常驻worker相关修改没有同步到服务器。已核对本机F:\RGBT\RGBT_CMX：train_baseline.py中存在configure_backends与EpochTaggedSampler调用；rgbt/data.py中存在常驻worker选项与epoch随索引传递逻辑；rgbt/launch.py依赖存在；2gpu_bs8_fast_v1配置包含对应开关。

上述仅证明本机修改完成，不代表服务器/home/data/disk3/lhy/RGBT/RG已更新。没有服务器当前文件与该次训练run.json的证据，不能从目录名含fast、文件名、训练耗时推断实际开启。此前记录中把500轮实验称为fast，只能视为目录标识；其实际后端/加载器设置标记为未核实，以该次run.json的backends、train_loader、world_size、per_gpu_batch为准。字段缺失本身只表示旧版未记录，不能直接推断True或False。

明确需要同步的4个文件：train_baseline.py、rgbt/data.py、rgbt/launch.py、configs/mfnet_b2_seed42_2gpu_bs8_fast_v1.json，保留相对路径覆盖到服务器项目。本次没有重新修改这4个文件，避免把同步问题误当代码缺失；不新增同步器、缓存、配置或测试文件。仅更新说明和本记录。已完成的best.pth及SS/MS测试结果仍保留，不仅为加速开关重跑500轮。若后续方法比较训练语义受常驻worker采样影响，需用该次实际代码/启动记录进一步确认。


## 2026-12-03：准备补跑CMX-Clean的MFNet val18底表

用户要求补跑MFNet val的18项固定考卷，用于方法开发与消融。已核对本地现有脚本参数、协议与数据清单：val392，ID与train/test不交叠，条件列表18个且唯一，包含clean/RGB-only/T-only与5种退化×3级。固定现有best.pth，FP32、尺度1.0、不翻转，不改模型或输入退化定义。Python入口--help已正常通过。

cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx

CUDA_VISIBLE_DEVICES=0 python -u eval_robust.py \
  --data datasets/MFNet \
  --split val \
  --checkpoint outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --output outputs/eval_mfnet_cmx_clean_seed42_val18_ss_20261203 \
  --conditions all \
  --scales 1.0 \
  --verify-data

本机没有该训练best.pth，SSH尝试useradmin@server失败，错误为Could not resolve hostname server。因此状态为服务器待执行，未生成任何val18结果，也未宣称已启动或完成。原分工为用户在服务器运行；本次只补充现有运行说明与中文记录，没有修改Python或配置，没有新增脚本/配置/缓存/测试文件，没有打包或重训。

回传source_summary.txt及metrics.csv后再填写真实底表和逐类缺失/退化损失；不以test选择后续策略。


## 2026-12-03：本机数据与预训练权重移到上层目录

用户已自行移动完成：代码仍为F:\RGBT\RGBT_CMX，整理数据变为F:\RGBT\datasets，预训练权重变为F:\RGBT\weights。已核对MFNet的RGB/Thermal/Label各1569张、FMB各1500张，文件名集合与manifest完全相符；两份manifest摘要与原值一致，mit_b2.pth的SHA256仍为ced22617efb7bae3c34ad0a80f20a9b8afb4d27368cb0835a23456baa9d0e092。项目内原datasets和weights目录已不存在。

本机从代码目录运行时使用--data ../datasets/MFNet和--pretrained ../weights/mit_b2.pth。服务器路径不因本机移动改变，不改Python或配置。本条更新当前本机路径，前面历史记录中的旧路径仅反映当时布局。README已同步修正本机路径表及整体复制说明。


## 2026-12-03：CMX-Clean完成MFNet val18标准底表

用户回传val392完整18条件摘要，已核对所有条件齐全、各类退化的三级mIoU均单调下降；由四位小数重算的汇总与用户原精度汇总在舍入容差内一致。保存reports/mfnet_b0_val_robustness_20261203.json。FP32、原分辨率、单尺度、不翻转，缺失仍为归一化整路输入置0。此次收到的是摘要，尚无逐类CSV、逐图混淆或服务器identity，不虚构缺失类别归因、方差与显著性。前一节“服务器待执行”状态由本条用户回传结果更新为val18已完成。

| 条件 | 等级 | val mIoU9（%） | 相对clean下降（百分点） |
|---|---:|---:|---:|
| clean | 0 | 62.9259 | 0.0000 |
| rgb_only | 0 | 53.0475 | 9.8784 |
| thermal_only | 0 | 34.9313 | 27.9946 |
| low_light | 1 | 61.6748 | 1.2511 |
| low_light | 2 | 58.0087 | 4.9172 |
| low_light | 3 | 48.8412 | 14.0847 |
| glare | 1 | 60.9555 | 1.9704 |
| glare | 2 | 59.9976 | 2.9283 |
| glare | 3 | 57.5013 | 5.4246 |
| motion_blur | 1 | 60.9250 | 2.0009 |
| motion_blur | 2 | 56.1883 | 6.7376 |
| motion_blur | 3 | 52.1509 | 10.7750 |
| thermal_noise | 1 | 58.3119 | 4.6140 |
| thermal_noise | 2 | 56.0200 | 6.9059 |
| thermal_noise | 3 | 54.4530 | 8.4729 |
| patch_drop | 1 | 62.1974 | 0.7285 |
| patch_drop | 2 | 60.6584 | 2.2675 |
| patch_drop | 3 | 58.1904 | 4.7355 |

汇总：含clean的三条件均值50.3016%，两个缺失条件均值43.9894%，15项退化均值57.7383%。

核心发现：缺RGB（thermal_only）下降27.9946pp，缺热红外（rgb_only）下降9.8784pp，表明当前融合权重在本val划分对RGB缺失明显更敏感。不能把这种零输入干预直接解释为热像编码器没学好或模态霸权：未做独立单模态训练，缺失输入可能分布外。重度退化按下降排序为低光14.0847pp、运动模糊10.7750pp、热像噪声8.4729pp、眩光5.4246pp、坏块4.7355pp；仅是本合成协议内排序，强度不具物理等效性。

3级带噪热像54.4530%仍高于整路热像置零53.0475%（+1.4055pp）；3级低光48.8412%仍高于RGB置零34.9313%（+13.9099pp）。因此没有证据支持检测到退化就硬关闭整路；不排除在不同训练策略下可靠性融合有效。

下一步建议先只验证同架构、同初始化和同预算的训练期模态随机失活，保留完整双模态样本、不同时清空两路，再判断是否增加退化增强与新模块。开发/消融依据val，test结果冻结。缺失均值必须结合clean退化一起报告，不靠过度牺牲clean换均值；逐类定位等metrics.csv补齐。本轮只保存结果与更新说明，不实现新训练策略，不新增配置或测试文件。
