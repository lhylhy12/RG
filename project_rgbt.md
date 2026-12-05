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


## 2026-12-03：实现双向早期污染与FRM旁路诊断（预先固定口径）

用户指定MFNet val、固定现有权重不重训。新增独立diagnose_early_contamination.py，复用现有模型/归一化/退化/指标，不改vendor、训练入口或原鲁棒性协议。默认保留1/2/3全部等级。T受损9条件：rgb_only、thermal_noise三级、patch_drop三级、thermal_raw_black、thermal_shift_4px；RGB受损10条件：thermal_only、low_light/glare/motion_blur各三级。附加两项仅作用T，依用户列举执行。raw-black是原像素0再归一化，区别于整路归一化输入0；4px固定向右平移、左侧复制边缘，不循环拼接、不额外注入黑边。GT不改动。

5种干预：native；双向旁路FRM1；双向旁路FRM1/2；只切坏→好FRM1；只切坏→好FRM1/2。单向切断保留反方向原输出与全部FFM，不是完整隔离坏模态。使用临时forward hook替换FRM返回值，不改参数、不替换原模块；退出移除hook。每种旁路都有配套Clean对照，单向分别以RGB/T为健康流做Clean。全程eval/inference_mode、FP32、原分辨率、单尺度不翻转；状态SHA和BN计数前后核验。

3个特征指标固定为每张图整幅健康流特征展平的余弦距离、相对Frobenius L2、Frobenius范数比；Stage1-4的FRM输入前/有效输出后均测。余弦0范数时记未定义，不产生NaN；Clean范数为0时两项比值也记未定义，并报告有效计数。所有帧等权平均，不依据GT选特征位置。不保存大特征张量。两种参照均报告：原模型同图native Clean（主锚点）、同一干预的同图Clean（分离旁路本身的表征变化）；三指标不能只挑漂移下降项。

分割汇报同条件相对native的mIoU变化、对应Clean代价，以及[受损旁路增益−Clean旁路增益]的差分，仅作机制辅助，不将其等同识别真实世界因果。若使用既有val source_report，先整套native Clean复现其混淆矩阵逐项一致；最后核对已有各退化native混淆矩阵，防止输入与hook改变原考卷。参数/BN更新均0，禁止读取test像素。

运行数据按用户原分工由服务器执行；本机无训练best.pth且server无可用SSH连接。先完成本机合成反例与真实CMX小尺寸只读前向验证，再交付服务器命令；本记录此时不是诊断结果。只新增1个运行脚本，更新本说明与README；不新增配置、依赖、测试文件或压缩包。


### 诊断脚本实现与本机验收完成

已新增diagnose_early_contamination.py，原训练/评测/vendor/协议均未修改。正式CLI要求--baseline-report传入既有val18的完整source_report.json，校验checkpoint/manifest/protocol摘要与单尺度FP32口径；先复现native Clean全混淆矩阵，再运行诊断，最后复核各既有受损native混淆矩阵。默认每图102次前向，另有开始的原模型Clean复现。所有图像、条件与干预配对，不保存大特征数组；逐图JSONL带内容摘要，可在同身份下恢复，最后不完整写入只丢弃末行，不跳过损坏完整记录。

本机CPU已通过：19条件的健康输入不变；原始黑图与归一化置0可区分；4px复制边界正确；特征倍幅时余弦0/相对L2=1/范数比2，反号余弦2；零范数合法记null；合成可解析双向污染反例验证健康流输入前漂移0、注入后漂移增加、单向切断能恢复对应分割；异常时hook清理，状态SHA不变。

真实CMX-B2结构64×96随机输入检查：直接前向与native hook逐元素一致，六个双向/附加输入案例×五干预及七组Clean全完成；Stage1健康流pre严格不变，单向切断保护阶段相对其matched Clean漂移严格0，全部参数/buffer SHA前后一致。此检查未使用正式best.pth，不作为val结果。

完整CLI临时合成夹具通过：严格checkpoint读取、18个native矩阵核对、102个统计单元、三种报告、模型审计、同身份恢复、变更身份拒绝、Clean不匹配先停止干预。夹具临时目录自动清理，未在项目内新增测试脚本、假结果或缓存。本轮更新README和本记录，不新增环境依赖/配置，不打包。正式val392结果仍待服务器，服务器只需上传新增脚本。

```bash
cd /home/data/disk3/lhy/RGBT/RG
conda activate rgbt-cmx

CUDA_VISIBLE_DEVICES=0 python -u diagnose_early_contamination.py \
  --data datasets/MFNet \
  --split val \
  --checkpoint outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --baseline-report outputs/eval_mfnet_cmx_clean_seed42_val18_ss_20261203/source_report.json \
  --output outputs/diagnose_mfnet_cmx_clean_seed42_val_v1 \
  --verify-data
```


## 2026-12-03：服务器数据与预训练权重也已移到RG上层

用户确认服务器同样移动：数据/home/data/disk3/lhy/RGBT/datasets/MFNet，预训练权重/home/data/disk3/lhy/RGBT/weights，代码仍在/home/data/disk3/lhy/RGBT/RG。诊断此前在读取datasets/MFNet/manifest.json时失败，尚未创建诊断输出或开始前向，不是数据清单需重建。改用新数据绝对路径即可，或从RG传--data ../datasets/MFNet。

README已同步修正当前服务器数据/预训练参数及整理输出位置。诊断仍读取RG/outputs中已训练best.pth；不将ImageNet mit_b2.pth当分割检查点，不修改Python、配置、数据或权重。本轮无需重新上传代码、整理数据或训练。前文旧服务器路径保留为历史。实际val污染诊断依然待服务器运行，本地只修正说明，没有宣称远程启动。

```bash
cd /home/data/disk3/lhy/RGBT/RG

CUDA_VISIBLE_DEVICES=0 python -u diagnose_early_contamination.py \
  --data /home/data/disk3/lhy/RGBT/datasets/MFNet \
  --split val \
  --checkpoint outputs/mfnet_b2_2gpu_bs8_fast_seed42_v1/best.pth \
  --baseline-report outputs/eval_mfnet_cmx_clean_seed42_val18_ss_20261203/source_report.json \
  --output outputs/diagnose_mfnet_cmx_clean_seed42_val_v1 \
  --verify-data
```


## 2026-12-03：FMB训练集按保护组划分开发集，已完成

用户确认建立FMB独立开发划分。本地直接在F:\RGBT\RGBT_CMX新增tools/make_fmb_development_split.py及protocols/fmb_train_val_grouped_v1.json/.sha256；更新本记录与README。没有修改模型、训练/评测入口、配置、原始manifest或划分，没有新增测试文件/依赖/压缩包。

输入限定官方train1220，读取RGB/Thermal/Label共3660个训练文件并逐个匹配manifest SHA256；官方test只使用manifest中的ID作交集断言，图像/标签读取0，test类别统计不参与选取。原manifest payload SHA为258cd51aeb0fb56c8f4f17cc1eb4409ac355528c42a17f9be67330cda7ea732b，运行前后文件SHA一致。

训练编号有20个连续段，但人工预览确认连续段不等同真实场景，跨段也有相近画面。严格pHash/NCC/局部SSIM联合阈值自动命中0对，因此没有把“0命中”解释为无泄漏；进一步复核候选近邻，并保守合并6组图片所连接的编号段：00630/00701、01188/01275、00163/00172、00703/00722、00709/01004、01297/01384，最后形成14个保护组。保持原编号段完整，整组合并后穷举可行组合，目标约20%且两侧至少3组、所有前景类均有覆盖；优化训练类图像比例、像素比例与亮度四分位代理分布。划分选择过程中不加载模型或检查点，不以任何val/test模型分数挑划分。

最终 **train_sub=975，val_sub=245（20.08%），两侧各7组**。val范围：00001–00042、00052–00084、00091–00120、00361–00362、00519–00586、01325–01364、01444–01473。两侧14个前景类别都有；自行车图像数为8/4、像素数8012/1103。val交通标志68张、86086像素，占原训练交通标志像素约5.89%；分布不能称完全均衡，保护关联组优先于精确比例。完整逐类统计保存在JSON。

校验通过：两侧ID无重叠、并集严格等于原train1220、与test ID无交集、原连续段与已合并关联不跨侧、类别图像/像素统计守恒、原manifest未变、JSON内部payload SHA与文件SHA均一致。合成检查覆盖连续段构造、相似度恒等输入、传递合并、穷举选取确定性和禁止覆盖不同冻结文件；未在项目内增加测试脚本。对候选跨侧相似图进行了图像复核。由于没有官方路段/序列映射，不能保证真实物理场景完全独立，本清单明确physical_scene_independence_verified=false。

冻结JSON文件SHA256：e8c25e4994fad670e957734be473d0198668ea8fb6b155223e3e8affe6d02643。只读本次split开发不改变已有MFNet诊断运行代码身份；train_baseline.py、rgbt/data.py、rgbt/launch.py与此前记录SHA一致。**当前训练入口尚未读取这份独立JSON，FMB原命令仍训练全部1220张；本次不声称启动或完成FMB子集训练。** 后续显式接入train_sub/val_sub开发，定型后所有对比均用全1220重训，再打开官方test280。


## 2026-12-03：分开开发压力与封存未见协议，已实现、未跑正式封存数据

用户要求开发18项与W7冻结后未见退化分离。本次直接在F:\RGBT\RGBT_CMX新增4个有用文件：protocols/dev_stress_v1.json、protocols/sealed_unseen_v1.json、protocols/stress_protocols_v1.sha256、tools/eval_stress_protocol.py；更新本记录和README。原模型、训练、数据、robust_v1、eval_robust和FRM诊断代码均不修改；无新依赖、配置、永久测试文件或压缩包。

开发协议延续Clean/RGB-only/T-only与5种退化各3级，18项。发现旧sample_seed包含整份协议digest，因此仅复制后改名也会改变退化实例；独立入口校验旧协议/旧实现SHA，明确使用原robust_v1 payload生成旧随机数。合成输入18项与旧实现逐元素一致，不因拆分考卷改变已得到的val18。glare(alpha>=0.25)与patch_drop(实际矩形)预注册局部切片，区域/区域外/overall分开；高斯眩光区域外仍可能有弱影响。局部掩膜不依赖GT/预测。新协议采用condition_specs字段，旧评测入口明确无法直接运行，防止其旧分支忽略新退化或按新payload重采样。新报告摘要与旧报告不同，另开输出目录，不冒充旧身份恢复。

封存主种子20261217，24项：Clean参考1项；5个保留合成家族各3级共15项（RGB雨纹/JPEG、T对比度衰减/局部极性反相/固定列FPN）；已知家族迁移6项（RGB大遮挡3级、T位移4/6/8px随机四方向）；raw-black缺失编码2项。raw-black和4px已经实现于开发诊断，即使完整服务器结果尚未返回也保守记已曝光；RGB遮挡与已有T patch_drop同族，因此不把这8个对照混进未见家族均值。新种子并不使已知家族变未见。FPN固定于同数据集/宽度/等级的列偏置，跨帧/行/复制通道共享；错位仅作用T、边界复制，RGB和GT固定。

“未见”限定本项目下游增强及开发评测/诊断未使用的注册合成家族，不声称基础模型预训练和原始相机编码从未接触JPEG、雨天等。是否真保持保留需要最终训练/开发曝光核查；若提前使用就不能继续作未见宣称。所有退化是研究自定义合成，不能当实采故障真值。v1是首次登记、尚未跑正式数据的版本；后续禁止看分后原位改考卷。

封存入口必须给冻结记录与预登记run ID；同一文件登记全部方法/种子权重SHA、最终方案SHA、协议、manifest、生成器与旧代码SHA及同一活动目录。freeze子命令仅做哈希登记，不打开评测图像；run时逐项核验。W7是里程碑，不按墙钟日期自动开封。一次活动可覆盖多个已冻结模型；同身份中断可恢复，不能按封存成绩选择超参/epoch。开发入口只允许val/val_sub，禁止test；支持读取此前冻结FMB245张val_sub，但没有自动改动旧FMB训练入口。先同步新增4文件；需要FMB时另保证固定划分JSON已经同步。

本机验证：合成输入18项位级兼容旧版；24项生成确定、有限、正确保留健康模态、不修改输入；raw-black与归一化张量0区分；固定列FPN跨样本与行/复制通道一致；局部区域矩阵+区域外矩阵=overall；临时合成数据/轻量toy网络完整跑通开发18和封存24，检查分组均值只包含相应家族、state SHA前后一致、同活动恢复不额外前向、未登记权重/无冻结记录/开发test均被拒绝。最后协议字段调整后重验相同流程。临时夹具自动清理，所有结果仅用于实现正确性，不是实际模型实验结果。真实FMB只读取manifest和固定划分元数据确认245 IDs绑定，未打开其图像/标签；真实封存图像/标签读取0。

正式数据的开发局部切片与封存评测均未运行，无baseline/新方法sealed得分。本次无需重训、无需重跑既有val18整体结果。后续仅在需要局部区域分析时运行开发新入口；冻结登记与sealed命令在README独立标为未来步骤。


## 2026-12-03：B1增强、静态早期解耦与空间门控，实现前固定选择

用户要求三组：B1、B1+StaticEarlyDecouple、B1+EarlySpatialGate。直接修改F:\RGBT\RGBT_CMX；保留vendor和既有训练入口。后续重新核对时，已可读取dev_stress/sealed_unseen及FMB固定子集文件；训练增强遵守保留家族约定，并为现有协议评测入口接入检查点结构识别。

固定选择（均在对应代码前记录）：共用一个MFNet两卡BS8配置，500轮、原AdamW/学习率/缩放裁剪/clean-val选模预算；CLI只切arm，不把arm写进数据种子。50% clean，其余50%只破坏一路，RGB/T各半；受损样本内40%整路归一化置零、30%全局退化、30%局部退化。RGB全局用低光/高斯噪声/模糊，T全局用高斯噪声/模糊；RGB局部用cutout/亮斑，T局部只用cutout。雨纹、JPEG、T对比度衰减/局部反相/固定列条纹不参与训练。可调参数集中在唯一新配置的strong_augment中，首轮不扫参。

数据顺序沿用原set_epoch(seed+epoch)方案；几何与强增强分别使用(seed,epoch,sample_id,固定stream标识)生成无状态随机数，与arm、rank、worker、模型随机数无关。同一图在同一轮重复采到时增强也相同。先翻转/缩放/裁剪，再增强，再归一化/整路置零和补边；两路共享几何变换，GT不作光度退化。记录全局输入计划摘要，名称明确为计划摘要，不冒称实际张量摘要。

StaticEarlyDecouple仅改Stage1/2后续编码器输入：原FRM输出仍进原FFM供解码器，下一阶段用FRM前的单流特征，保留梯度；Stage3/4完全沿用原路径，不detach、不删除FRM，不增加参数。EarlySpatialGate对原FRM残差作逐空间双向缩放，1x1降维16通道、3x3逐通道卷积、1x1输出双向门控；末层0初始化、sigmoid初始0.5，门控总新增参数必须低于50000。门控初始化不宣称函数上等价原CMX。

共同先用相同seed构建原CMX并严格加载同一ImageNet权重，再挂包装器；打印挂载前完整公共状态SHA，以核对三组共同权重与融合/解码器初始化相同。包装器初始化使用独立随机域，不消耗训练随机数。首轮默认三组都只用原分割CE；已异步询问用户是否需要独立的退化位置辅助监督，未收到进一步指定前不暗加辅助损失。不能把门控自动解释为已经学会故障检测，效果由后续val分组结果和门控图验证。

本机只实现与验证，正式训练仍由用户服务器执行。需配套架构感知评测入口，保证static/gate权重严格加载到对应结构；后续说明逐项列出真正新增/修改的文件，不打包、不新增永久测试或缓存。


### B1/M1实现验收与服务器外层outputs（2026-12-03）

已完成rgbt/augment.py、rgbt/b3_modules.py、train_b1.py、eval_b1.py及唯一共用配置configs/mfnet_b1_seed42_2gpu_bs8_v1.json，共5个新增文件；修改tools/eval_stress_protocol.py，使其能识别检查点run.arm，并按B0/B1/static/gate构建后strict加载。README列出全部8个新增/修改运行文件（另确认原有协议SHA清单已同步）。vendor及旧train_baseline/eval_robust/data.py均未修改，未增加永久测试/缓存/依赖/打包。

对用户关于目录差异的问题已明确说明：官方33文件保存于vendor/cmx，实际核验与上游快照commit e251d860aebc2f583a6c4919877e6bebe7f1aff3的SHA全部相同；外层数据/训练/评测是本项目实验代码。B0属于官方CMX架构下本地受控训练协议，不宣称官方train.py完整复现。

StaticEarlyDecouple保留原FRM→FFM，S1/2下一阶段读取FRM前纯流；新增参数0，未detach。EarlySpatialGate为S1/2共6564参数，两个方向分别一张空间门图；末层0初始化，初值0.5。独立CPU初始化随机域不修改CUDA训练随机数。三组均CE，未额外挂语义/可靠性辅助监督；该默认选择已在实现前声明。门控效果和可靠性解释仍需训练后val证据，不以实现验收当方法有效性证明。

本机通过的必要检查：11种操作/目标组合全部覆盖，受损样本只改一路，健康流逐元素不变，normalized-zero正确，输入源数组不变，模型/全局随机数不影响增强；真实MFNet train样本在三组、多个epoch下输入与GT逐元素相同；常驻spawn两worker跑epoch0/1/2，与单进程无状态参考逐元素一致。真实CMX-B2载入现有ImageNet：原四阶段前向与公共循环逐元素相同；hook确认静态FRM前特征送下阶段、FRM后特征送FFM；门控全开近似原路；两个包装器分割loss反向有限、所有训练参数都有梯度。公共完整初始状态SHA在本机重复为49187f1486259963beda29a808349c83f6f9762cca64cfba737e3a12c284b4f5；服务器三组应比较彼此SHA，不把本机值跨PyTorch版本硬套。检查点/CLI合成验收另记最后结果。

用户确认服务器outputs已移到/home/data/disk3/lhy/RGBT/outputs，RG只放代码。本轮README所有可运行命令已改为从RG使用--output ../outputs/...、--checkpoint ../outputs/...、--resume ../outputs/...，包括旧基线、诊断、开发/封存示例；历史实验记录中的旧路径保留为历史。训练代码本身从CLI接收输出/权重路径，无需硬编码迁移，也不由本机会话在服务器搬文件。正式B1/M1训练仍未启动。


最后验收补充：三种真实CMX-B2结构的检查点均通过eval_b1完整CLI严格加载（临时合成图）；M1_gate通过新dev18完整流程，局部/外部矩阵守恒、模型状态SHA不变、同身份resume不再次前向。没有实际val/test/封存得分。接入时发现两份新协议保存成CRLF，严格文件SHA失败；只将CRLF恢复LF，实际文件SHA精确恢复原登记：dev=2b382ebea9593c505dcc3f8a52a6ba9b3229c1e969ccdb75a503dc94c884d0fd，sealed=18c8b9ab2976dffdebe06b52143409e8d2d959a53df2ee257974b8167da6719c，参数和SHA清单不改。因此实际同步清单为5新增+3修改（含两份仅换行修复的协议），而不是漏列协议格式修复。README与本记录是文档更新。


## 2026-12-03：FRM零更新诊断判读与独立双向门控v2（改动前固定）

来源：用户粘贴616538a6-8fd4-4ade-829b-84b513077522/已粘贴的文本.txt，SHA256=d621e6c9fdf94cfecce789bcc1781a06de27dae132e1d95bc8597a82ebc69d1c。MFNet val392，固定权重/FP32/SS、参数及BN更新0，FFM保留；报告称原Clean和既有退化矩阵逐项匹配。本机本轮读取汇总文本，未拿到逐图矩阵、余弦和范数比原始CSV，不声称重新独立审计全部指标。

结论：最强正面证据是T全局噪声/normalized-zero时直接T→RGB注入具有可干预的负作用，不是所有局部空间故障都已证实有害污染。单向S1切T→RGB，热噪声三档绝对增益+0.6952/+1.0440/+1.1359pp，S1/2为+0.6809/+1.2594/+1.6557pp；三档均值分别+0.9584/+1.1987pp。T缺失S1/2由53.0475到54.2342，+1.1867pp。但patch_drop三档S1均值-0.0665pp、S1/2均值-0.3528pp；4px错位单向切断也不涨。因此本报告尚未证明空间门控在局部坏块必定有效。

方向差异：Clean切T→RGB的代价S1=-0.2567pp、S1/2=-0.6171pp；切RGB→T则-1.0174/-3.7679pp。RGB受损的10个条件中，单向S1仅重度模糊+0.0692，其余9项下降；S1/2全部下降。低光/眩光/模糊三档S1/2均值分别-3.3383/-3.4610/-2.4887pp。健康T在FRM后发生特征变化，不等于来自受损RGB的信息已经完全有害；切断同时会失去仍有用的互补特征。

不要把扣Clean后的相对抗损伤增益当绝对精度收益：T-only在单向S1/2时34.9313→34.4024，实际-0.5289pp；扣Clean变化后的+3.2390pp主要来自该干预Clean本身下降3.7679pp。L2相对matched-Clean下降而mIoU仍下降的条目很多，不能以L2下降作为方法成功指标，也不能仅据整幅平均L2定位局部污染区域。

Static依然是重训科学对照；-15.7091pp为固定权重下双旁路S1/2的T缺失干预，不是重训Static的成绩。且当前Static保留FRM→FFM，只隔离早期向下个编码阶段的反馈，诊断双旁路连FFM输入也改变，二者不完全相同。不能保证重训一定不降分，应检验早期跨流编码反馈与解码融合的分工。

用户现在明确要求双向门控完全不共用权重。检查发现现有6564参数实现只有末端双通道参数不同，前面1x1/DWConv共享，未满足该新增严格要求。本轮改为independent_v2：每个早期stage两套独立1x1→DWConv→1x1单输出网络，分别concat(接收方,供体)，各自sigmoid，不用互补关系/softmax约束。共13060参数，仍<0.05M。首轮三组主CE、数据配方/顺序/公共初始化/预算不变，不额外加辅助损失。

兼容选择：保留legacy_shared_v1加载类，旧M1_gate检查点（没有gate_architecture元信息）只能按旧6564结构严格加载；新训练默认独立v2，并在run.json/检查点记录gate_architecture。训练恢复核对版本，禁止将旧last当新架构resume；若旧组已在服务器运行，保留为共享前端对照，独立v2另用新目录从同一ImageNet起点开始。B1/Static结构不变。


独立v2验收完成：两方向参数data_ptr集合无交集；仅改T→RGB输出bias时，RGB→T门图逐元素不变；两门可同时接近1，未互补绑定；新增参数实际13060，CPU初始化不推进外部RNG；真实CMX CE反传所有参数梯度存在且有限，两方向末层均有非零梯度。旧6564共享结构（无版本字段）和新独立v2检查点均经eval_b1完整CLI严格加载；新dev18报告记录independent_v2，临时合成输入流程通过，未跑真实val/test或新方法训练。仅修改b3_modules.py、train_b1.py、eval_b1.py、tools/eval_stress_protocol.py和现有两份中文文档，不新增配置/测试/缓存/包。

补充机制边界：Static保留FRM后特征送FFM、纯流送后续；Gate同时调节FFM输入与后续输入。Static不是Gate取g=0的严格极限，汇报时不能混称同一条路径的静态/动态对照。重训优先比较M1_gate相对B1在T噪声/缺失的绝对mIoU、Clean代价和局部故障区域修对/损害；要声称局部非对称选择，另需两方向门图在坏区/好区的分布与饱和率证据。保留L2/余弦/范数比作为解释而非成功判据。


## 2026-12-03：收到B1完整500轮训练结果

用户服务器日志到epoch500/500、step99/99，打印COMPLETE并返回shell；附件包含500条连续epoch1–500记录，benchmark_only=false，故本次正式训练已完成。来源附件c9d7e3bc-305e-4013-b0b2-389ce023b3cd，SHA256=fda222e8f6f7c6015a1c83df05bab1497bec019e92cee882028264b4244aadb7。本机未访问服务器检查点。

Clean-val最佳为epoch150，mIoU9=64.5243%；最后epoch500为63.0909%，较最佳低1.4333pp。按训练脚本保存逻辑，后续应评best.pth（最佳轮），last.pth用于末轮状态/恢复，不以末轮替代最佳。

计划49500步，成功更新49482，AMP跳步18，两者相加严格49500；跳步占0.0364%，最后一次计数增加在epoch466。附件所有训练均值loss有限，不能仅凭18次AMP跳步判定训练失败。稳定每轮25.2147秒，实记训练计时合计12615.6秒、验证238.6秒，不含全部存盘/启动时间。

这里只确认完成和Clean-val表现；B1缺失/退化鲁棒性尚需best权重的val18结果，不能据Clean峰值认定增强已解决缺失/噪声问题。也不能将本训练期验证（TF32随训练配置）与旧FP32压力报告直接当完全同口径的精确涨点。下一步可用best做FP32 val18，并启动M1_static/独立v2门控；输出与检查点均在服务器外层/home/data/disk3/lhy/RGBT/outputs。


## 2026-12-03：B1 best的FP32 val18结果与B0比较，已完成

用户回传MFNet val392、FP32原分辨率SS不翻转、归一化输入置零的18项汇总。已归档reports/mfnet_b1_val_robustness_20261203.json。与此前同声明评测口径B0逐项相减，18项全为正；未收到完整identity/per-image/per-class数据，比较不冒称独立核验了所有SHA或统计显著性。

| 条件 | 等级 | B0(%) | B1(%) | 增益(pp) | B1较Clean下降(pp) |
|---|---:|---:|---:|---:|---:|
| clean | 0 | 62.9259 | 64.4967 | +1.5708 | 0.0000 |
| rgb_only | 0 | 53.0475 | 59.8747 | +6.8272 | 4.6220 |
| thermal_only | 0 | 34.9313 | 51.7419 | +16.8106 | 12.7548 |
| low_light | 1 | 61.6748 | 64.3308 | +2.6560 | 0.1659 |
| low_light | 2 | 58.0087 | 62.7843 | +4.7756 | 1.7124 |
| low_light | 3 | 48.8412 | 59.3322 | +10.4910 | 5.1645 |
| glare | 1 | 60.9555 | 64.2335 | +3.2780 | 0.2632 |
| glare | 2 | 59.9976 | 64.1589 | +4.1613 | 0.3378 |
| glare | 3 | 57.5013 | 63.0102 | +5.5089 | 1.4865 |
| motion_blur | 1 | 60.9250 | 63.2315 | +2.3065 | 1.2652 |
| motion_blur | 2 | 56.1883 | 59.6555 | +3.4672 | 4.8412 |
| motion_blur | 3 | 52.1509 | 58.5518 | +6.4009 | 5.9449 |
| thermal_noise | 1 | 58.3119 | 63.7081 | +5.3962 | 0.7886 |
| thermal_noise | 2 | 56.0200 | 62.1245 | +6.1045 | 2.3722 |
| thermal_noise | 3 | 54.4530 | 61.3884 | +6.9354 | 3.1083 |
| patch_drop | 1 | 62.1974 | 64.2002 | +2.0028 | 0.2965 |
| patch_drop | 2 | 60.6584 | 63.6791 | +3.0207 | 0.8176 |
| patch_drop | 3 | 58.1904 | 63.2790 | +5.0886 | 1.2177 |

汇总（使用用户提供的完整精度聚合值）：
- Avg-Missing_including_clean：B0=50.3016%，B1=58.7045%，增加8.4029pp。
- Missing_only_mean：B0=43.9894%，B1=55.8083%，增加11.8190pp。
- Degraded_mean_selected_conditions_levels：B0=57.7383%，B1=62.5112%，增加4.7729pp。

核心结论：这套B1训练配方在当前开发集同时改善Clean和受损输入表现。Clean+1.5708pp，两缺失均值+11.8190pp，15项退化均值+4.7729pp；不能把收益仅归于单一modality dropout、某个噪声操作或门控机制。

缺失RGB的Clean落差从27.9946pp缩到12.7548pp；缺T从9.8784pp缩到4.6220pp。重度噪声落差8.4729→3.1083pp、眩光5.4246→1.4865pp、坏块4.7355→1.2177pp。全图掉分缩小不能证明坏区已经没有局部问题，仍需区域指标。B1剩余最弱的普通退化是重度模糊58.5518%，其次重度低光59.3322%。

训练期val峰值64.5243%与本次严格FP32的64.4967%相差-0.0276pp；横向表统一用本次64.4967，不混用训练期TF32验证数。当前18项是开发集上、训练已用相近退化家族的结果，不是test或sealed-unseen泛化结论，也无多种子方差。

下一步维持增强/CE/预算不变，收齐M1_static和独立门控v2的相同val18结果，主要比较相对B1的净收益、Clean代价和噪声/局部故障分项。旧B0上的零更新FRM诊断只能作为最初动机，不能预设B1重训后仍有相同污染强度；若两模块不再增益，应承认强增强已吸收部分原瓶颈。单卡并行M1与双卡B1的执行差异要如实记录，正式严格对照统一执行方式。

本次只新增1份有用的结果JSON并更新现有中文记录；不修改训练、模型、增强、配置或封存协议，不新增测试/缓存/打包。


## 2026-12-03：冻结B1的FRM/FFM五项聚焦诊断，实施前固定语义

用户只要求thermal_only、rgb_only、motion_blur3、low_light3、thermal_noise3，固定B1无训练/无BN更新。新建tools/diagnose_b1_frm_ffm.py，不修改正在用于M1训练的根目录脚本、rgbt模块或vendor；tools不进入现有训练code_identity，自身SHA另记入本诊断身份。

默认解释：FRM cut_s12复用既有单向坏→好切断，反方向及FFM保留；热像受损时保护RGB，RGB受损时保护Thermal。FFM四格独立于FRM切断实验，在原FRM仍开启时切FFM：默认同样只动Stage1/2，不自动测全部四阶段。可显式指定--ffm-stages，实际阶段写入identity。

CrossPath清零默认指end_proj1/end_proj2两条残差输出置0，保留norm1(x1)/norm2(x2)；ChannelEmbed清零指channel_emb.channel_embed变换支路输出置0，保留residual(merge)投影与外层norm。因此并非把CrossPath或整个FFM输出全清0，也不能声称两支路都关后模型完全没有跨模态融合（FRM、concat投影仍在）。已异步询问用户是否希望只关cross_attn；无进一步指定先用上述残差定义，CLI提供--cross-zero-target residual/attention显式选择并冻结身份。attention选项只清cross_attn返回的两路张量，保留CrossPath的单流投影。

FFM四格为cp1_ce1（native）、cp0_ce1、cp1_ce0、cp0_ce0，其他结构/权重不变，不叠加FRM cut。6个Clean参照（native、两个方向cut、3个FFM变体）+五受损条件各5个forward=31次/图，另一次原Clean预检；未扩展到旧19项。每个干预单独记录自己的Clean代价和相对native绝对mIoU变化，2×2交互仅作描述性差分，不当作普遍因果结论。

健康流relL2在四阶段FRM输入前/有效输出后，按同图native Clean与matched-intervention Clean分别计算，逐图等权平均，零范数记null并统计有效数。FFM不反馈进下一编码stage，故FFM四格不重新把健康编码流漂移当独立机制收益，结构测试会验证它不改编码流特征。

正式CLI要求B1检查点元信息、MFNet val392以及既有B1完整val18 source_report.json；先严格复现Clean矩阵再干预，最后复核五项native矩阵。保留逐图JSONL作审计证据与同身份恢复；模型全state SHA、BN计数、hook数量前后核验。默认不读test，不运行sealed家族。服务器使用外层outputs，GPU4若空闲可跑，不干扰0–3卡的两组训练。本机只做合成/真实结构实现校验，不冒充已完成正式val诊断。


B1五项聚焦诊断实现/验收完成：只新增tools/diagnose_b1_frm_ffm.py并更新README与本记录，无其他代码/配置/依赖变更。真实CMX上验证native完全一致；CrossPath残差关闭后等于原norm(x)，ChannelEmbed关闭后等于外层norm(residual投影)；仅关闭cross_attn模式也正确返回双零；FFM四格所有FRM编码特征与native逐元素相同，异常时hook全部清理，state SHA不变。完整CLI以临时合成preview夹具、真实CMX跑通31个单元与6个native矩阵核验、双参照relL2及四格报告；同身份resume不重做干预，改清零定义拒绝恢复，错误Clean基准先终止。临时夹具自动清理，未新增永久测试/缓存，未读取真实val/test。正式服务器命令使用GPU4和外层outputs，完整B1 source_report.json作锚点。结果仍待用户回传source_summary.txt；不把本机合成验收视为方法结论。


## 2026-12-03：收到M1_static/M1_gate完整500轮训练记录，待FP32 val18

训练中已有clean-val，不等于已完成18项缺失/退化评测。两份附件均benchmark_only=false、连续500轮，成功更新+AMP跳步=49500。后续均使用各自best.pth，不使用第500轮last替代。

| 组别 | 最佳epoch | 训练期Clean-val mIoU9(%) | 末轮(%) | 成功更新 | AMP跳步 |
|---|---:|---:|---:|---:|---:|
| M1_gate | 375 | 61.9928 | 60.6689 | 49483 | 17 |
| M1_static | 200 | 64.5599 | 63.3839 | 49482 | 18 |

M1_gate来源附件SHA256：52f306821ce3abbdcc7f328e5c247b495cba4ba2aecfa3ed0b6e40aac21283d8。

M1_static来源附件SHA256：bfe0b1a853c52bde954e272baace4d0207547683f6d602780397eff60e7a76bd。

与B1训练期最佳64.5243%相比，Static数值接近，Gate较低；正式横向数值仍用统一FP32 val18。三组500轮global_input_plan_sha256逐轮全部匹配=True，这是输入计划一致证据，不等于训练数值逐位一致。timing_summary没有gate_architecture/world_size等完整运行身份，门控版本和卡数仍以run.json/检查点元信息为准，不能从附件缺少字段推断旧版。

下一步对两组best用eval_b1.py跑MFNet val18、FP32/SS无翻转，同B1口径；各用一张卡并行即可。服务器代码仍在RG，结果与检查点在外层outputs。当前尚未收到两组val18，不预判Gate是否以Clean代价换取鲁棒性。此次只更新中文记录，不改代码/配置，不启动本机或服务器训练。


## 2026-12-03：M1_static与M1_gate的FP32 val18结果，Gate本轮为负结果

来源：用户连续粘贴两份val392汇总，按此前命令顺序及与训练峰值的对应关系，将第一份记Static、第二份记Gate；摘要未提供实际arm/检查点SHA/门控版本身份，最终归属仍以source_report/run.json为准。三组声明的评测口径均为FP32、原分辨率SS无翻转、normalized-zero缺失。

| 条件 | 等级 | B1(%) | Static(%) | ΔStatic(pp) | Gate(%) | ΔGate(pp) |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0 | 64.4967 | 64.5982 | +0.1015 | 61.9836 | -2.5131 |
| rgb_only | 0 | 59.8747 | 60.5073 | +0.6326 | 58.5803 | -1.2944 |
| thermal_only | 0 | 51.7419 | 51.9691 | +0.2272 | 52.8025 | +1.0606 |
| low_light | 1 | 64.3308 | 64.5774 | +0.2466 | 61.9691 | -2.3617 |
| low_light | 2 | 62.7843 | 62.3353 | -0.4490 | 60.8620 | -1.9223 |
| low_light | 3 | 59.3322 | 57.2513 | -2.0809 | 57.1893 | -2.1429 |
| glare | 1 | 64.2335 | 63.7214 | -0.5121 | 61.9440 | -2.2895 |
| glare | 2 | 64.1589 | 63.8152 | -0.3437 | 61.3426 | -2.8163 |
| glare | 3 | 63.0102 | 63.1992 | +0.1890 | 59.4483 | -3.5619 |
| motion_blur | 1 | 63.2315 | 63.4957 | +0.2642 | 61.3975 | -1.8340 |
| motion_blur | 2 | 59.6555 | 60.1276 | +0.4721 | 58.8539 | -0.8016 |
| motion_blur | 3 | 58.5518 | 57.8531 | -0.6987 | 56.6615 | -1.8903 |
| thermal_noise | 1 | 63.7081 | 63.7866 | +0.0785 | 60.8640 | -2.8441 |
| thermal_noise | 2 | 62.1245 | 62.7918 | +0.6673 | 59.7059 | -2.4186 |
| thermal_noise | 3 | 61.3884 | 62.3277 | +0.9393 | 59.3737 | -2.0147 |
| patch_drop | 1 | 64.2002 | 64.1626 | -0.0376 | 61.7720 | -2.4282 |
| patch_drop | 2 | 63.6791 | 63.4676 | -0.2115 | 61.1078 | -2.5713 |
| patch_drop | 3 | 63.2790 | 62.5205 | -0.7585 | 60.6816 | -2.5974 |

核心汇总：Static Clean64.5982（+0.1015pp）、两缺失均值56.2382（+0.4299pp）、15退化均值62.3622（-0.1490pp），18项10正8负；热噪声三档均改善，重度+0.9393pp，但重度低光-2.0809、坏块-0.7585、模糊-0.6987pp。属于局部专项收益，不支持全面优于B1；小增益无多seed重复，不称稳定提升。

Gate Clean61.9836（-2.5131pp）、两缺失均值55.6914（-0.1169pp）、15退化均值60.2116（-2.2996pp）。18项只有thermal_only为正（+1.0606pp），其余17项均下降，15项普通退化全下降。本轮M1_gate不满足主方法收益预期，应保留负结果并停止以对B0的差值当模块贡献。

特别避免相对保持率误判：重度热噪声B1=61.3884、Gate=59.3737，实际-2.0147pp；Gate相对自身Clean仅降2.6099pp，小于B1的3.1083pp，但这是在Clean本身低2.5131pp下的较小下降，不构成绝对精度收益。

机制解释仍是待证假设：Static保留FRM→FFM完整特征，仅隔离早期下游反馈；Gate同时调节FFM输入及下游特征，可能连有效融合一起削弱。门控初始0.5、主CE缺少显式故障监督也可能影响优化，但没有门图/梯度/分支统计，不能断言门控坍塌或某一初始化是根因。

当前保留B1作为最强均衡基线，Static作为零参数专项对照，Gate本轮不作为有效主线。先收集已实现的冻结B1五项FRM cut_s12与FFM四格诊断：比较原始mIoU增益、Clean代价及配对修对/损害，再用健康流双参照relL2辅助解释。若某个FFM支路的受控干预有清晰净收益，优先检查该路径；若所有关闭操作都损害，不靠继续关门凑结果。此处预注册判读倾向，不预言未回传的诊断成绩。

已新增两份直接结果归档reports/mfnet_m1_static_val_robustness_20261203.json与reports/mfnet_m1_gate_val_robustness_20261203.json，并更新本中文记录。本轮不改模型/训练/配置/协议，不新增测试、缓存或压缩包。


## 2026-12-03：冻结B1五项FRM/FFM诊断完成——早期硬关闭缺乏净收益

用户回传完整392张（preview=false）中文汇总，耗时1029.9秒，报告参数/BN更新0，原Clean和五项native矩阵已核对，COMPLETE。本机只读该摘要并将所有五项native mIoU与先前B1汇总按显示精度核对相同，未拿到原始矩阵/state_audit，因此不声称再次独立核验全state SHA。结果保存reports/mfnet_b1_frozen_frm_ffm5_20261203.json，保留全部阶段relL2、四格、源报告差值；显示值四舍五入可能使自行相减差0.0001pp，不视为数值异常。

| FRM切断坏→好S1/2 | B0同干预增益pp | B1增益pp | B1对应Clean代价pp |
|---|---:|---:|---:|
| 缺RGB（保护T） | -0.5289 | -0.2441 | -3.4036 |
| 缺T（保护RGB） | +1.1867 | -0.0444 | -0.2784 |
| 重度RGB模糊（保护T） | -1.9470 | -2.1636 | -3.4036 |
| 重度RGB低光（保护T） | -2.3673 | -2.8363 | -3.4036 |
| 重度T噪声（保护RGB） | +1.6557 | +0.2067 | -0.2784 |

B0上热像缺失的明显切断收益在B1消失，重度T噪声的可恢复收益大幅缩小，符合强增强已缓解原问题的解释，但不是“消除了某百分比污染”的定量证明。其余四项切断均掉分；不能继续把坏→好路径普遍视为有害，也没有充分证据继续主攻本版EarlySpatialGate。

relL2判读：同干预Clean参照下S1/S2以及S3前为0，源于健康输入相同且直接切掉早期异流依赖的结构恒等，不是模型质量变好。重度T噪声S4后：native相对native-Clean为0.258290，cut相对自己的Clean降到0.168585，但cut相对原Clean反升到0.274144。所有五项cut相对原Clean的S4后relL2均不降，不能把只挑matched-Clean的下降包装成去污染收益。RGB缺失+3.1595pp的扣Clean差分也不是实际收益：51.7419→51.4979，实际-0.2441pp。

FFM：5受损条件×3关闭方案共15项，14项降分；唯一正差是缺RGB时关闭ChannelEmbed变换支路+0.0157pp，不构成值得重训的稳定增益。重度T噪声关闭CP/CE/两者分别-0.4484/-0.5152/-1.2437pp。Clean分别-0.2489/-0.4566/-1.1235pp。没有证据支持直接把门控搬到早期FFM。

四格交互Clean=-0.4180pp，各受损也为负，说明关闭两路造成的损失超过两个单关损失之和，mIoU响应非加性。这与单关时保留路径存在代偿/功能重叠的解释相容，不是正协同或有害污染的证明，不能把两个支路贡献简单相加，更不能将本冻结干预掉分相加解释重训Gate的-2.5131pp。

结论范围：本轮只检验前两阶段、五项条件、CrossPath完整end_proj残差关闭（同时包含单流和跨注意力变换）及ChannelEmbed变换关闭。不是cross_attn-only，也未含眩光/坏块，不宣称所有融合模块或所有软门控都无效。若继续追查FFM，现有脚本的attention模式可隔离纯跨注意力，属于有明确鉴别目的的零训练补测；本轮不支持直接再开FFM门控重训。否则先从已有指标定位B1缺RGB/模糊等剩余错误的类别与漏检/误检分解。

当前实验角色：B1保留为均衡主基线，Static为零参数专项对照，现有Gate保留负结果并停止盲调。接下来的解释应围绕B1之后仍存在的错误，不再照搬旧B0的早期污染叙事。本次只新增1个结果JSON和更新本记录，不改模型/训练/增强/配置，不启动新训练，不读取真实test/封存集。


## 2026-12-04：任务0.1，B1_moddrop主协议基线（实现准备，尚未训练）

原B1改称B1_rob，历史目录和结果不重命名。其真实抽样为50%原始Clean，另50%抽增强，其中dropout/global/local条件概率为40%/30%/30%，因此整路缺失边际概率是20%，两个方向各10%。B1_moddrop保留同一seed/epoch/sample_id的原抽样，遇到global/local直接改为Clean，不重抽、不执行退化；得到80% Clean、10% rgb_only（缺T）、10% thermal_only（缺RGB）。这保留了与B1_rob完全相同的缺失事件及方向。以上是设计概率，不承诺有限样本计数恰好80/10/10。

独立配置configs/mfnet_b1_moddrop_seed42_2gpu_bs8_v1.json，固定arm=B1，原版CMX MiT-B2、原CE、seed42、500轮、全局BS8（双卡每卡4）、AdamW lr6e-5/wd0.01、10轮warmup与poly0.9、原翻转/缩放/裁剪、每25轮Clean-val选模均不变；benchmark/TF32、AMP与常驻worker沿用原配方。只关闭所有global/local输入退化，训练仅Clean与归一化后整路置零。主协议的训练不含val18的五类合成退化；val18仍是已曝光开发评测，不称未见测试集。

训练保留周期性last.pth供恢复，最佳Clean-val写best_clean_val.pth；正式第500轮结束把last.pth原子改名last_ep500.pth（含优化器/RNG等，可恢复，无重复大文件）。测速不生成这两个正式结论检查点。原B1配置仍写best.pth/last.pth。

两个固定检查点均用现有eval_b1.py跑MFNet val392完整18项，FP32、原分辨率、单尺度、不翻转、原robust_v1.json和normalized-zero口径；best为主，last只作末轮对照，不根据val18重新挑epoch。训练及评测输出放服务器外层../outputs。本机整理与验证代码，正式500轮及val18由用户服务器执行，当前没有新增真实结果。

B1_moddrop配置不同，完整input-plan SHA理应不同于B1_rob；相同的是样本顺序、几何种子以及保留的缺失事件。不得将两种配方的完整计划SHA不同误报为配对失败。

本机验收完成：2048组原B1增强输出与Git原实现逐元素一致，覆盖Clean/缺失/低光/噪声/模糊/眩光/遮挡；其中408组缺失在B1_moddrop中保持相同事件、方向与输入，其余全部回到Clean。18组真实train样本跨epoch核对顺序、几何、GT与归一化置零，均通过，未读取真实val/test。检查点保存验证最佳epoch不被末轮覆盖、500轮重命名、测速不生成正式检查点以及原配置best.pth/last.pth兼容。原CMX加载ImageNet严格覆盖，B1包装为原对象，新增参数0，初始state SHA=49187f1486259963beda29a808349c83f6f9762cca64cfba737e3a12c284b4f5。best_clean_val与last_ep500两种文件通过eval_b1.py完整18项CPU合成preview流程、严格加载及参数/BN更新0审计，临时数据与检查点已清理；这些是实现验收，不能当正式指标。本次仅新增1个配置，修改增强/训练入口及两份中文文档，不新增永久测试、缓存、依赖或压缩包。正式服务器训练与两次真实val18仍待执行。


## 2026-12-04：独立单模态经验参照与严格嵌套3折OOF（实现约定，结果待服务器）

原版CMX/九层BN保持不动。新参照模型仅保留vendor CMX主路MiT-B2的patch_embed/block/norm与同款512维MLPDecoder，不含FRM/FFM/extra流；RGB/T各自独立训练且同seed42初始化。热红外仍按三通道输入与原ImageNet归一化。全量train784的两模型500轮、原AdamW/BS8/几何增强，允许官方val392每25轮选best；最终FP32/原分辨率/SS无翻转报告全部9类IoU。

严格OOF模型另从ImageNet初始化，不复用全量参照训练权重。目标F_k既不训练也不温度拟合；其余完整块约85/15划inner_train/cal，OOF固定500轮末轮，不用inner_cal选epoch、不读外部val。inner_cal只用于全有效像素NLL温度拟合（含背景0，排除255），无类别权重/采样近似；正温度单标量，输出拟合边界/收敛状态及前后GT前景/背景top-label ECE（15等宽bin）。r缓存为每目标原图像素的softmax(z/T)[GT]，float32，255位置NaN，不保存增强后的坐标或缩略图。

现有MFNet无场景/时间戳ID，train的D/N编号连续段各有376/324的大长段；默认把自然断号段再分为最多32帧的连续代理块，整块分折并兼顾昼夜/各类有效像素、惩罚跨折邻近切边。它不是已证明物理独立场景；计划保存自然段/人工边界/邻近跨折帧对及真实RGB/T重复风险。若有真实scene-map应优先按整个scene分组。分层仅用train标签计数，inner划分目标函数只使用F_-k块计数；从不使用val/test统计选折。没有伪造时间戳。

教师审计在train原图，B0为强制主教师、B1_moddrop附对照，冻结BN与全state。事件=教师argmax等于GT且max概率>0.9且对应独立OOF参照r<0.1。主分母是总GT前景或各GT类别像素，同时附教师正确高置信子集分母、原始计数、昼夜/代理场景块分布；不以条件分母冒充总体比例。教师在train训练过，参照仅约444张inner_train，因此低r是经验参照困难事件，不是该模态不可能识别的理论证明；教师高置信也不是独立泛化证据。

本机准备与合成验证；正式8个500轮训练（2全量+3折×2模态）及温度/缓存/教师审计由用户服务器执行。代码固定F:\RGBT\RGBT_CMX，服务器RG只放代码，数据/权重/outputs均为外层。无打包。

实现已完成：新增train_standalone.py、rgbt/standalone.py、tools/make_mfnet_oof_split.py、tools/standalone_oof.py、configs/mfnet_standalone_seed42_v1.json及protocols/mfnet_nested_oof3_seed42_v1.json，更新README。实际分折30块，F0 target256/train443/cal85，F1 target264/train427/cal93，F2 target264/train435/cal85；cal比例16.10/17.88/16.35%，完整块约束下偏离15%，昼夜/9类均有覆盖但像素数不完全均衡。计划载荷SHA=26e22ee06d79c71e926dcce3b0df9ee8be9ea993bd8759b6f6c8c9da56e54584；13处跨外折相邻编号边界，完整风险清单在计划内，不宣称真场景独立。

本机验收：原CMX主路332个ImageNet编码器键严格加载；最终参照25,777,353参数、无融合/extra模块、仅Decoder1层BN；真实模型全部可训练参数得到有限梯度。RGB/T的Clean图像/GT与B1配对几何在多个epoch/样本逐元素一致；三折完整块、清单覆盖、各层互斥核验通过。全有效像素NLL与直接CE在1e-10内一致（含背景/排除255），合成已知温度2的样本拟合为2.0299，ECE前景/背景分母及严格阈值事件分母正确。该数值仅为合成算法验收，不是实际数据校准结果。

两轮完整临时合成CLI验收覆盖三折×双模态的r缓存、温度前后NLL/ECE、原图真实类别gather与r逐像素对齐、ignore255为NaN、同身份缓存复用、错误目标折/错误主教师拒绝、全量独立val九类指标、B0与Moddrop两个教师的冻结state SHA。test文件刻意缺失但流程完成，未读取真实val/test做OOF。本机没有正式训练8个模型，没有产出真实Standalone/OOF实验指标。临时夹具、权重、logits均清理，不新增永久测试文件。另用模拟子进程输出验证campaign精确发出2个全量+6个OOF训练命令、正确连接评测/校准/教师阶段，重复执行会跳过所有8个已完成训练；该调度验收不是GPU训练完成证据。

服务器入口在README，使用外层数据/weights/outputs，默认两卡每卡4、总BS8。启动前先核验计划、ImageNet、两个教师身份；OOF不读取inner_cal作训练选模，固定epoch500。下一步由用户同步6个新增文件并在服务器运行；根source_summary合并两参照指标、6份温度/FG/BG ECE及事件统计。原CMX/BN/旧训练与退化协议没有修改，无新增依赖或压缩包。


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

绑定修复验收通过：原v1与新增verified计划的blocks/folds逐项相同；模拟仅非train元数据变化时，先明确拒绝旧绑定，再核验全部784张train的RGB/T/Label真实SHA并成功另存新绑定。篡改计划内容而未更新SHA、改变train图像哈希、manifest声称一致但实际图像内容不同，三者均拒绝。临时文件清理。本机未修改真实manifest、像素或原冻结计划；服务器实际是哪一类差异，仍以更新后具体报错/重绑定验证结果为准，不能从原合并错误直接下结论。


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


## 2026-12-05：独立单模态与嵌套OOF完整汇总回传

用户粘贴合并source_summary，末尾COMPLETE。RGB全量参照最佳epoch225，FP32 val392 mIoU9=59.2598%；Thermal最佳epoch150=52.0727%。这些是best检查点轮次，campaign设计是全部500轮后才进入后续；本机未收到完整epoch历史，不独立声称核对了所有8个正式训练。原始server_v2计划、r缓存与state_audit尚未收到，不能用旧本地plan的统计冒充服务器实际分折。完整用户数字已保存reports/mfnet_standalone_oof3_findings_20261205.json。

| 类别 | 独立RGB IoU(%) | 独立T IoU(%) |
|---|---:|---:|
| unlabeled | 97.4146 | 96.8734 |
| car | 83.4978 | 78.3841 |
| person | 57.8422 | 67.8221 |
| bike | 71.6618 | 64.3555 |
| curve | 34.7546 | 21.3116 |
| car_stop | 36.3896 | 18.8132 |
| guardrail | 46.0516 | 38.7682 |
| color_cone | 58.2012 | 45.7236 |
| bump | 47.5247 | 36.6028 |

行人T比RGB高9.9799pp，其他8类RGB更高。独立单模态不是融合模型缺失输入测试。与历史Moddrop Clean相比，行人融合71.1563，比独立T高3.3342；护栏融合27.0639，低于独立RGB46.0516达18.9877pp。后者是值得查的类别表现差异，但两架构/配方不同（单模态纯Clean，Moddrop含20%整路缺失），不能直接归因FRM/FFM污染；B0同配方逐类结果仍需对照。

六份T=1.902409–2.298610，全部inner_cal NLL下降32.85–44.48%；GT前景top-label ECE下降5.15–7.96pp，但校准后仍13.3547–30.5526%，GT背景ECE反升至0.7797–2.4384%。NLL和ECE目标不同，ECE升高本身不能判定实现错误；正标量温度不改变argmax/mIoU。特别是fold2 RGB inner_cal NLL仍0.180707、FG ECE30.5526%，是明显的折/类别/场景异质性线索。以上是用于拟合的inner_cal表现，真正目标折OOF ECE保存在calibration_metrics.csv，当前摘要未给，不称OOF概率已充分校准。

B0主教师的前景事件率RGB14.343190%、T13.187144%；Moddrop为13.616500%、12.495514%。教师更换仅降0.726690/0.691630pp，说明现象不限B0，但无像素配对，不能认定两教师事件位置相同。主分母是全部19592392个GT前景像素；子集分母另列，不混用。

极端类重点：B0护栏RGB90.454818%、T93.686506%；Moddrop89.482644%、92.699206%。由集合下界，B0至少84.1413%的全部GT护栏像素同时满足两参照低r事件，Moddrop至少82.1819%；这是由边际计数推导的保守下界，不是已读取r缓存得到的交集。说明不能把极高护栏比例解释成一路坏另一路补的单纯互补。它也可能含真实多模态协同，但当前教师是train内已训练模型，参照是较小inner_train的块外预测，还混有教师记忆、类别/场景覆盖与域偏移；无法区分。减速带RGB低r事件也达82.4086%，T41.6581%，需看场景集中度。

当前支持的主张：有一定比例的“教师正确高置信、而指定独立OOF经验参照给GT低概率”的事件；不支持将之命名为该模态绝对不可学、可靠性真值或已证实的坏梯度传播。r<0.1在9类下意味着参照预测一定错误，但预测错误不证明输入无信息。

下一步先读现成三个小文件：服务器实际protocols/mfnet_nested_oof3_seed42_server_v2.json、输出根calibration_metrics.csv、teacher_audit/event_rates.csv，定位OOF目标校准/类别覆盖/昼夜和块集中度，不再盲目重训。若要验证真实互补与融合损害，可在既有全量模型的val392做逐像素正确性四格（教师对/错×RGB/T对/错），同train784训练的数据预算更可比且避开当前train教师对OOF参照的混杂；只需推理，不需训练，也不沿用未经独立校准的r阈值作唯一判据。本次只记结果，不添加新训练/损失/门控模块。


## 2026-12-05：补齐实际服务器计划与1440行场景分解，明确OOF泛化混杂

服务器计划payload SHA=fb530ab9e545eb1a6b2d9eae3ae178b5f67a6ab1f934d482bcf00ca8de4ce991，本机重算通过；manifest=e961ebcd03f276c383d54155c8c63fbe8c842b6a463044c5aa79b9d63d9e742b。实际30个blocks与三折lists/histogram逐项等于原本地方案，指纹差异没有改变此次折归属，但不能因此反推PNG/像素差异已被定位。1440行事件统计在block/fold/daynight三个分解下的GT、教师正确高置信、事件计数逐项加总一致；R/T使用完全相同的教师正确高置信分母。全部数据补入既有findings JSON，不修改代码或计划。

目标OOF前景ECE（%）：F0 RGB27.5848→22.3042，T23.5713→18.3529；F1 RGB20.2709→14.5324，T20.1085→13.8166；F2 RGB18.0199→10.7762，T17.5856→11.4833。六项均改善5.22–7.24pp，且温度均非边界。实际最难目标是F0，非F2；F2 RGB的inner_cal ECE30.55%不能当目标折ECE，目标反而10.78%。这支持温度在目标分布也改善top-label校准，但不能保证逐类p(GT)<0.1已成为传感器可靠性真值。背景ECE均升高，目标约0.73–2.12%。

类别覆盖：护栏仅6个代理块有GT，每折inner_train仅3个有护栏的块、inner_cal1块、target2块；减速带仅7块，各折inner_train5/3/3块。行人则30块都有。块并非独立物体/场景，不能将其当独立样本数，但揭示了稀有类场景覆盖很少。

最重贡献块b008=00250D–00280D，target F0，985472前景GT：它含203553护栏像素（全类56%左右）和322995减速带像素。B0/RGB事件分别191120、301447，占各类所有事件58.11%和53.05%；该块仅占全部前景约5%，贡献全部RGB前景事件20.70%。但护栏高率不只F0：三个目标折RGB事件率93.85/80.17/94.43%，T93.85/92.76/94.47%。因此不是一个坏折即可解释的现象。护栏夜间仅253 GT像素，不能据其夜间百分比评价稳健性。

极端两类贡献分解：护栏+减速带只占全部前景GT的5.375%，贡献B0 RGB事件31.923%、T事件24.302%；仅作分解，原指标仍保留全部类别。其余前景类别事件率仍为RGB10.319%、T10.549%，所以整体分歧并未消失。

利用已提供的教师正确高置信总数可加强交集下界：B0护栏C=344615，RGB/T事件328910/340661，至少324956像素同时低r，占全部护栏89.3674%；Moddrop相应下界88.3702%。这仍是集合下界，不是读取r缓存得到的真实交集。9类预测若正确，pGT至少1/9；所以rGT<0.1保证参照预测错误。仅用B0护栏事件即可推出合并OOF护栏recall上界RGB9.5452%、T6.3135%（非测量recall）。与全量参照val护栏IoU46.0516/38.7682不同，它们来自不同数据/训练规模/选模规则，不能横向称真实能力上限；这一巨大差异反而要求检查OOF模型的类内学习与跨块泛化。

更清楚的条件性差异是行人：B0白天RGB/T事件率3.75/4.95%，夜间13.34/1.37%；Moddrop夜间12.26/1.12%。行人在所有30块均有GT，夜间1576029像素，证据比罕见护栏的全局“不可学”叙事扎实。仍是教师已正确高置信子集中的参照困难事件，不能仅凭T未落入低r就认定T预测正确。

决策：r可保留为模型、训练集与场景条件下的OOF经验困难度，不能直接命名为模态内在可靠性/不可学真值。如果以后直接以r降权教师监督，会几乎排除护栏，可能固化稀有类失败，现证据不足以支持这种损失。下一步不重训：读取现有6个OOF模型，对各自inner_train与target输出逐类混淆矩阵/recall，区分“训练内也没学会”与“跨块掉分”；再用四个全量模型在外部val做正确性配对，验证实际单模态互补及融合得失。当前结果尚不能在上述机制中定因，不为了极端率重新划折。


## 2026-12-05：实现六模型零训练核验，正式结果待服务器运行

用户授权“做零训练核验”。新增独立 `tools/audit_oof_reference_fit.py`，不修改已训练谱系涉及的rgbt/standalone.py、train_standalone.py、tools/standalone_oof.py、tools/make_mfnet_oof_split.py，不增加训练配置或永久测试文件。

直接加载六份现有epoch500权重，对各模型inner_train与target输出逐类IoU/Recall/Precision、TP/FN/FP、GT及预测像素数、包含该类GT的图像数与9×9混淆矩阵。只合并互斥target为RGB/T各自784张OOF结果，inner_train因跨模型有重叠不合并。共4178次原图前向。额外复用温度核对target的r缓存，检查历史事件数≤低r数≤参照FN；若历史事件CSV存在，核对overall与三fold逐类GT分母。只读train内实际角色对应输入，不读inner_cal/val/test图像；温度不重新拟合。每split比较完整state SHA与BN计数，参数/BN更新0，支持同身份resume。

本地实际Standalone网络的CPU临时合成端到端预览通过：六检查点加载、指标、ignore255、无GT类Recall NA、r一致、全状态冻结、续跑复用与篡改r拒绝；四份旧源码SHA保持原值。临时数据清理，不写入真实实验成绩。服务器正式核验尚未执行。运行命令与五个输出文件已补README_运行说明.md。本次服务器只需同步新增audit脚本；主任务是分辨护栏/减速带训练内识别不足还是跨块掉分，不以核验前结果先行宣称原因。


## 2026-12-05：零训练OOF核验回传，极端低r主要伴随跨块泛化失败

收到正式source_summary（preview=False、COMPLETE、289.6秒）。摘要报告FP32原图SS无翻转、参数/BN更新0，以及全部target r与当前softmax(z/T)[GT]一致。未收到完整source_report/state_audit，不能声称本机独立逐字节核对服务器状态；代码正常完成的前提包含这些断言。原始摘要与54行逐类数据并入既有reports/mfnet_standalone_oof3_findings_20261205.json，不新增模型/配置。

合并互斥target784：RGB mIoU9=48.2052%、护栏Recall1.6020%、减速带Recall5.9507%；T mIoU9=49.6132%、护栏Recall0.0231%、减速带Recall44.0164%。训练内护栏Recall RGB98.8907–99.2474%、T98.3711–99.0725%；训练内减速带RGB98.2218–99.0207%、T97.7252–98.3228%。F0 RGB护栏和减速带target Recall均0，F0 T护栏也0；并非模型在自身训练内完全不会识别这些类。

由用户四位小数逐类IoU算术平均重建（近似）各模型train→target mIoU9：RGB F0 93.1727→46.0852、F1 92.6191→49.8914、F2 93.1574→48.4164；T F0 92.1474→46.3513、F1 91.3025→48.4556、F2 91.3395→53.0367。折不是独立随机种子，不把三折方差当多种子稳定性；重叠inner_train不合并。合并target行人Recall从四舍五入数据按GT加权近似RGB72.9690%、T82.4320%，显示T对行人的泛化优势，但不提供逐像素互补交集。

判断：此前怀疑的训练内未充分识别在护栏/减速带上未得到支持，当前直接证据指向很大的训练—块外泛化差距。稀有类仅少数代理块提供覆盖是合理解释之一，但本次未分离样本量、场景/实例外观变化、500轮过拟合、代理分块及标注差异，不能定为单一根因。无真实场景ID，仍用连续代理块，不能称严格独立场景。温度不改变argmax，不能解决这种Recall崩落。

决策：不将r直接当模态物理可靠性真值，不依此压低护栏监督，也不为了减小事件率重划折。训练内教师与块外参照差异混合了教师见过该样本、训练规模及泛化能力，当前不能定为错误知识蒸馏。下一步建议现有全量RGB/T/B0/Moddrop在val392做逐像素正确性配对，特别统计单模态正确而融合错误、两单模态错误但融合正确、昼夜及逐类计数，补足公平数据规模参照；用户未要求实施本轮不新增该脚本。完整混淆矩阵若回传，进一步确认护栏GT具体被预测为何类及是否伴随FP，不能只用Recall臆测背景吞噬。


## 2026-12-05：实施全量val配对与Arm2 H0，暂停OOF驱动PGPD

研究约定按用户最新指令：现有r仅作诊断；Arm4/5/6/7暂停。先全量Standalone RGB/T与Moddrop在val392作四格正确性配对，再只训练均匀B0 Logit KD（Arm2 H0）。不修改vendor；不接触MFNet/FMB测试图像标签与sealed_unseen协议。目标是先实测不含r的均匀教师监督能否改善缺失表现，不能预先声称有效；best按原Clean val选择，last500只作核对。

新增文件只有rgbt/logit_kd.py、train_logit_kd.py、tools/evaluate_logit_kd.py，无新配置。复用原Moddrop JSON全部超参和80/10/10设计概率，输入数据顺序与缺失事件保持一致；教师用相同几何Clean输入，仅监督缺失样本有效GT0..8（排除255），KL teacher||student，tau2/lambda1。全局KD分母all_reduce，在DDP本地loss乘world_size；全局N0同步跳过，某rank无缺失仍图连接零值。CE刻意保持原rank-local mean，合成总梯度检查令CE有效数均衡，不能宣称旧CE在任意padding下全局归一化；BN/Dropout/AMP训练轨迹也非单/多卡逐位相同。这是执行层的明确边界，无新增模型模块或AuxHeads。

本机CPU实际2进程Gloo对单卡合成batch最大梯度差3.469446951953614e-18（含一rank无缺失、全局N0、混合方向）；18个真实train样本覆盖三个epoch与三种输入，逐元素等于原Moddrop输入/标签，input-plan一致，预检保持RNG不变；ImageNet初始SHA49187f1486259963beda29a808349c83f6f9762cca64cfba737e3a12c284b4f5，与原值一致。实际CMX合成CE+KD反传有限、冻结教师全state不变且无梯度。临时真实网络检查点通过pair、3模型完整val18预览、resume、486条逐类对照及四格/ignore255/昼夜统计；这些只是实现测试，不是正式实验分数，也不代替服务器NCCL/AMP验证。测试临时文件清理，无永久测试脚本新增。

按experiment-bridge要求完成独立GPT-6-Astra xhigh代码复核，核心数学和数据/评测路径无critical/major问题；修复其提出的自动评测时checkpoint state/局部变量仍持有GPU显存问题，最终复核无遗留项。启动时核对基线world_size、配置与shared_initial SHA；500轮后释放训练引用自动跑Moddrop best和Arm2 best/last500的val18，输出整体/昼夜/逐类并排表。运行命令与唯一需同步3文件已写README_运行说明.md。正式服务器配对/训练/结果仍待用户执行，不自动跑其他实验臂。
