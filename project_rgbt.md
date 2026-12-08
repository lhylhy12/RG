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


## 2026-12-05：新增原版CMX公开源码兼容分支，保留旧控制协议

用户最新目标是复现原版CMX，Gemini清单仅作参考，实际以论文和公开源码为依据。不修改vendor/cmx、原configs/mfnet_b2_seed42.json、eval_robust.py。新增configs/mfnet_b2_official.json、rgbt/cmx_official.py、eval_cmx_official.py；仅扩展train_baseline.py/rgbt/data.py的official_periodic分支并在requirements-server.txt补OpenCV依赖；README补全三组服务器命令与文件同步清单。没有新增永久测试或压缩包。

核实事实：原论文MFNet BS8/500ep/480x640，AdamW6e-5/.01、poly.9/warmup10、ImageNetMiTB2/MLP512；公开默认config实为NYUD，不提供完整可原封照搬的MFNet配置。repeat2是用户指定而非论文明确记载；按上游floor+1，784*2/8+1=197步（非Gemini196），共98500更新预算。采用2卡，论文写4卡。DDP实际torch seed按源码是local_rank0/1，尽管config seed=12345；LR在step后更新。保留原BN/SyncBN、架构与参数分组，FP32/无AMP、benchmark开、deterministic关、TF32显式关。可复现的epoch尾部8样本与每样本增强RNG，是对源码每次getitem随机尾部/worker随机轨迹的适配，并非历史逐位复现。

官方兼容数据路径复现cv2 imread flag导致的BGR、灰度热像复制3通道、标签0..8不减1、OpenCV resize、float64归一化后FP32、居中padding与原crop边界。训练不读取val/test图片，不选best；250..500每25轮保存epoch_{ep}.pth共11份并保留last.pth，测速不存正式epoch权重。旧分支默认采样/增强/选模行为保留。

官方风格评测最初静态阅读误以为是正常矩形滑窗；实际CPU逐项对照发现公开源码高宽索引交换，1.25尺度会出现负起点。已纠正新适配器为逐字逻辑兼容，明确记录该公开缺陷，未修改vendor。SS不触发；MS是config注释备选而非默认，不保证提分或等于论文MFNet表使用的口径。采用exp(原logits+逆翻转logits)、滑窗不除覆盖数、OpenCV score resize、尺度求和，原图MS12次前向。零并集类按官方nanmean，和旧固定9类分母并不混报。

本机验收：旧seed42/Moddrop两个配置各2epoch×3图像的12组train结果逐元素相同、旧steps和顺序不变；60组预处理与AST原TrainPre完全一致，6组预测与AST原Evaluator逐像素一致（CPU传输适配、保留高宽交换）；官方下载权重epoch500全部837keys strict匹配并完成缩小合成图真实CMX SS/MS前向，state不变。480x640临时合成评测覆盖目录排序、GT255、BGR/热像、昼夜、两模式/文件汇总/独立最高/resume；临时文件清理，不作为真实实验指标。protected30文件合并SHA仍c026ab0a9991613863a02fd26ee07dbed0a1ea1db859426fee33f961e27d5721。

按experiment-bridge做独立GPT-6-Astra xhigh复核：初次静态复核也遗漏矩形H/W交换，CPU结果发现后再复核修正分支与vendor一致；另修正run.json增强/评测文字，最终无遗留critical/major/minor。软件版本、epoch尾部采样及2卡/4卡差异均披露。官方权重文件名59.0不能当实测得分。真实test393 SS/MS和GPU500轮待用户服务器执行；本轮用户已明确授权这一独立复现分支访问MFNet test，禁止将本轮test扫描最高说成val选模盲测；没有读取FMB test或sealed_unseen，也没有开启PGPD其他臂。

参考：原论文https://arxiv.org/html/2203.04838v5；原config/train/dataloader/Evaluator均来自https://github.com/huaaaliu/RGBX_Semantic_Segmentation，证据以本地只读vendor对照为准。


## 2026-12-05：按用户最新确认取消官方分支的人为两遍重复

用户明确“没要求重复那就不重复”。将configs/mfnet_b2_official.json的train_repeat从2改为1，取消此前初始方案的197步/98500预算，当前以99步/轮、500轮49500次计划更新为准。仍按源码floor(784/8)+1构造792个采样位置，784张原图一遍加8个随机尾部采样；在线随机翻转不变，不恢复预生成_flip文件。README当前运行说明同步修订。仅修改配置和两份中文文档，无训练/评测代码改动，不改变BS8、FP32、学习率等其余设置。


## 2026-12-05：重新核实步数，区分论文、默认代码与下载权重实物

本轮只核对，不修改任何配置或训练代码。当前repeat1/BS8的99步是本机train784按源码公式的推算，不能等同于作者MFNet历史运行的已证实设置。此前“论文没写重复，所以99就与作者实验完全对齐”的推断不成立：论文未写重复，不排除其实际训练清单包含预生成flip。

证据1：CMX arXiv2203.04838v5 IV-A/IV-B和Appendix A确认MFNet原始1569图、约50%训练、随机翻转/缩放、MiTB2全局BS8和500轮，未明确每轮99/197、总更新数或训练时是否保留flip条目。来源https://arxiv.org/html/2203.04838v5。

证据2：本地vendor固定commit e251d860aebc2f583a6c4919877e6bebe7f1aff3与对应公开config一致，niters_per_epoch=num_train_imgs//batch_size+1；默认配置是NYUDepthv2、num_train_imgs795，不是MFNet专用配置。get_train_loader将dataset长度设为batch_size*niters_per_epoch；RGBXDataset读取train_source的全部非空行，没有过滤_flip。故99成立的前提是num_train_imgs784/BS8；197成立的前提是num_train_imgs1568/BS8，公式本身不能证明作者在MFNet上用了哪一个。

证据3：重新读取F:/down/ir_seg_dataset-20261130T014327Z-1-001/ir_seg_dataset/train.txt：1568行且全部唯一，其中原图784、_flip784，去掉_flip后与原图集合逐项对应。它们是784独立图像加翻转副本，不是1568独立场景，也不自动等价于作者配置中的num_train_imgs。

证据4：直接以weights_only=True读取本地下载的F:/down/CMXPTH/MFNet_CMX+Segformer-B2_59.0.pth，不推理、不读取图像：epoch500、iteration65；optimizer中810个参数的step全部33000。train.py保存的是零基idx，因此该末轮有66次迭代；33000=66*500，两项吻合。这份下载权重支持66步/轮运行，而非99/197。它没有保存config，因此不能据此断言训练batch_size是12，也不能将这份权重的运行设置无条件等同论文BS8实验。

结论：当前配置99步是用户当前选择，不再称已经完全恢复作者训练预算；论文500轮不直接等于某个固定更新数，公开默认代码缺少MFNet专属历史设置，而下载模型实物还显示另一预算。要重现该下载权重训练过程需要配套MFNet配置或日志，不能凭步数反推并擅自改batch/划分。本轮不改repeat、batch、steps或启动新训练。99相对197计算量约减半仍是正确算术，但不证明复现口径一致。


## 2026-12-05：B1_rob test393完整18项回传

用户按eval_b1.py测试既有B1_rob最佳权重，声明FP32/原图/SS无翻转、归一化整路置零、固定9类分母。仅收到摘要，没有原始identity/混淆矩阵/逐类CSV，不声称本机独立核对权重与退化SHA或state审计。完整54项总体/昼夜数字与B0逐项差值归档reports/mfnet_b1_test_robustness_20261205.json。

与此前同声明口径B0 test相比：Clean57.3708→58.3322（+0.9614pp）；RGB-only47.2019→53.4798（+6.2779）；Thermal-only44.2147→52.4622（+8.2475）；Missing_only_mean45.7083→52.9710（+7.2627）；15退化均值54.1568→56.7013（+2.5445）；含Clean三项均值49.5958→54.7581（+5.1623）。18项overall全部正；night18项正；day14/18正，Clean50.6882→50.5305（-0.1577），另glare1、thermal_noise1、patch_drop1小降。因此不是所有切片都涨。

夜间Clean56.4554→58.9680（+2.5126），RGB-only39.8126→51.3807（+11.5681），Thermal-only43.3895→53.9424（+10.5529），thermal_noise3 43.7364→55.0561（+11.3197）。总体3级退化提升依次低光+3.9757、眩光+3.0234、模糊+3.8404、热噪声+5.7353、坏块+2.7736pp；热噪声3的白天增益仅+0.4151，明显夜间主导。

支持的结论：B1强增强基线在该固定检查点/seed42下，相对B0的缺失与已知合成退化收益在test仍保留，Clean总体也提高。不能称多种子显著性、真实故障/未见退化泛化，或门控/解耦模块有效；B1本身无新增结构，B0/B1还存在几何RNG区别，不能把全部收益单独归因某一种增强。后续训练仍在val选模和调参，不根据本次test再挑epoch。Arm2应先与同配方Moddrop做val对照，再决定后续固定评测。

## 2026-12-07：main新增RGF-CMX（独立编码器、共享单流头、区域门控融合）

用户已把BSR实现保存至另一分支，明确回到main实现Gemini提出的另一方案，要求400轮、可开启TF32、尽量提速，不处理环境、不加繁重验证。本轮确认main起始工作区干净，未合并BSR分支。

新增`rgbt/rgf_cmx.py`：保留原MiT-B2两路独立编码器，删除FRM/FFM避免死参数；四尺度R/T各自Conv1×1→GN16→GELU投影到256。共享原MLP256的D_sep、GN16；每尺度3×3区域softmax门控+零初始化Conv1×1拼接残差；独立原MLP512的D_fuse、GN32。模型无BN/SyncBN，全参训练，参数51,592,602。保留指定空间std守卫，缺失时只执行存活编码器、其投影和D_sep；两路都常量时报错。零残差初值是门控加权和，不能据此承诺Clean准确率不降。

P-Clean每路编码器每batch只跑一次。共享单流头把R/T沿batch合并调用一次，GN不混合样本统计；相同GT/ignore255下2B的单个CE等价0.5CE_R+0.5CE_T，再加CE_F。新增配置`configs/mfnet_rgf_pclean_400.json`：400轮、batch8、99步/轮共39600步、seed12345、AdamW6e-5、WD0.01、warmup10/poly0.9、新base的BGR/OpenCV几何增强、FP32/TF32开启、每rank4worker且persistent_workers开启。没有实现B1增强，其缺失mask/DDP全局归一化留待明确下一阶段。

复用main的`rgbt/model.py`工厂和`train_baseline.py`训练入口，只有新model配置选择RGF，旧配置默认CMX。保留旧训练/恢复/保存路径，仅为RGF接每25轮和末轮val三条件选模，按overall两缺失mIoU均值选best；测速不额外跑val。新增`rgbt/rgf_eval.py`复用两路独立特征得到Clean/RGB/T三路预测，减少验证重复编码；指标沿用上游nanmean零并集排除。`tools/eval_rgf_missing.py`固定best跑val/test，精度按checkpoint的TF32设置，不按test选权重。

必要的本机CPU前向/反传检查通过：同一真实ImageNet权重RGB/T各332项，共664项完整严格加载；零残差、无BN、三路[2,9,64,96]输出、损失等价、normalized-zero/raw-black路由及缺失跳过另一编码器和融合头均通过，所有可训练参数都有梯度。仅做这些必要检查，没有新增测试文件、逐轮参数hash或审计流程。未安装/修改环境，未连接服务器、未启动训练。CUDA/DDP速度与显存待三轮测速，不用参数量推断其必然比冻结BSR-T1更快。此方案是ImageNet全参联合训练，和冻结BSR-T1的初始化/优化范围/融合损失不同，不能声称完全同协议；TF32也应明确标注。

同步文件和完整命令见`README_RGF.md`，正式输出约定`../outputs/rgf_cmx_pclean_fp32_tf32_seed12345_400ep_v1`。

## 2026-12-07：RGF-CMX分支加入B1增强（无蒸馏）

用户已保存RGF至分支并要求在其上加入B1。本轮确认当前分支`RGF-CMX`、起始HEAD9cb9711且工作区干净；只从99c5e26读取原`b1_official.py`及完整B1配方，不切换/合并BSR分支。新增`configs/mfnet_rgf_b1_400.json`和原增强适配，配置只改变protocol/purpose并新增strong_augment，保留400轮、FP32/TF32、seed12345、batch8、99步/轮、几何、优化器及worker设置。

B1复用原无状态seed/epoch/sample_id随机流，边际期望50%Clean、各10%RGB-only/T-only、15%global、15%local；几何仍是RGF现有BGR/OpenCV，强增强在未padding的原始crop上操作，健康流保留原归一化数值、GT不变，Missing在归一化后整路0。新增RGF数据子类只附加R/T availability，不靠std推断训练缺失，不加入教师/蒸馏。

模型新增可用性损失路径，不增加模型参数或改变推理：只编码可用模态，每路最多一次；共享单流头合并有效R/T样本一次前向，分别统计两路CE分子/分母；融合头只处理both-present（Clean/Degraded）。损失CE_F+0.5CE_R+0.5CE_T按各头全局有效GT像素归一化，DDP本rank乘world_size；局部/全局空头贡献0。B1允许某rank整批缺同一路，仅其DDP开启find_unused_parameters=True；P-Clean原损失路径保留。原模型/旧P-Clean推理权重键兼容，但旧run断点恢复仍须满足现有代码身份检查，应沿用启动时版本。

必要CPU检查通过：8组预处理与HEAD版本逐元素一致；256个合成B1样本核对GT、健康流、置零和可用性，覆盖clean/两种missing/global/local；真实RGF反传及局部全T-only空RGB/融合头通过。模拟两rank不等有效像素和局部空头，其梯度与全局batch参考一致（不等于真实CUDA/DDP验收）。未新增测试文件、逐轮参数hash或审计流程，未安装环境、未同步或启动/停止服务器任务。

新增运行说明`README_RGF_B1.md`。建议同一ImageNet起点独立训练，不恢复P-Clean或测速权重；正式输出`../outputs/rgf_cmx_b1_fp32_tf32_seed12345_400ep_v1`。val/test继续使用现有`tools/eval_rgf_missing.py`，每25轮val按两缺失均值选best，test不选模。当前未得到RGF+B1的耗时或精度。

## 2026-12-07：M4-B / BSR-T2 / 同次前向NCKD方案讨论（未实现）

按research-review核对现有代码与服务器既有JSON，未改架构、未启动/停止训练、未修改环境或服务器文件。RGF P-Clean同一best epoch225：val Clean/R/T/缺失均值60.8910/59.7090/48.9441/54.3265，test57.2379/53.7406/50.5875/52.1640。CMX+B1原始报告逐行checkpoint和run.json已核实，epoch500 val61.2901/57.8183/52.9825/55.4004，test58.3251/53.8462/52.3933/53.1198；此前仅按命令顺序推定身份，现有实际来源。两者轮数、TF32、增强及选模不同，不作结构归因。只读证据摘录存reports/rgf_pclean_val_test_epoch225_verified_20261207.json、reports/cmx_b1_ep500_verified_20261207.json。

RGB val→test下降集中在类别/场景：overall guardrail38.02→9.08；day bump60.94→0.04、color_cone77.46→32.03，day person/bike反而上升。不能仅归因于共享头。M4-B接线可行，但独立头不能保证精度保底，去Proj不消除MLP内投影；当前A无BN，原FFM+融合头有9个BN，单头默认BN再加2个。P-Clean三头已覆盖全部样本，RGF+B1单头期望覆盖90%，不是10%。同次前向NCKD在A已可做；零额外编码前向不等于训练零开销，GT-logit零直接梯度不保证无Person假阳性。

建议共同1/3 train/val与统一400epoch、P-Clean、TF32、0.5/0.5先比较无KD的A/B；欲归因共享头再补只拆D_sep的控制，随后独立验证KD；保留独立单模态训练强对照。BSR-T2继承base500+T1400训练历史，需改train模式/冻结/融合损失，不能当作等预算FRM对照。完整分析与审阅记录见REVIEW_M4B.md；新鲜同族审阅same-family/provisional，不表示实验已验证。

## 2026-12-07：RGF-CMX分支新增M4-B，三分之一数据实验

用户确认先做M4-B，保留当前RGF-CMX分支，训练/验证/测试均使用已划分1/3子集。新增rgbt/m4b_cmx.py与configs/mfnet_m4b_third_pclean_400.json：独立MiT-B2原始四尺度特征，无FRM和外部Proj；独立MLP256 D_R/D_T各用GN16；原版四个FFM并行接两路金字塔，不回写编码器；独立MLP512融合头。融合侧共9层BN，双卡转SyncBN；单流头仍GN。每张P-Clean图一次双编码同时训练三路CE，权重1/0.5/0.5，不加B1或蒸馏。400轮、FP32/TF32开启、seed12345、globalBS8；复用原几何/优化器/调度/worker设置。

服务器仅只读确认/home/data/disk3/lhy/RGBT/ir_seg_dataset_third_seed12345_v1根目录已有RGB/Thermal/Label/manifest.json，train261、val131、test131（test_day68/night63）。不修改原始数据或子集文件。按现有采样公式33步/轮，每轮264采样位置，共13200步。训练每25轮及末轮只评val131，按缺失均值选best，再固定该权重分别评val/test；训练不读test图像。

复用train_baseline.py与rgbt/rgf_eval.py的三路评估，新增tools/eval_m4b_missing.py；原tools/eval_rgf_missing.py保留RGF默认入口，新增内部model_kind复用，严格校验权重类型。run记录数据路径/各split数量/初始化覆盖，评估保留昼夜、逐类IoU、混淆矩阵、JSON/CSV/文本。原RGF P-Clean/B1配置及未提交修改保留，vendor未改。命令与同步清单见README_M4B.md、README_运行说明.md。

必要CPU核验通过：真实ImageNet两编码器各332项、共664项完整加载；57,602,459参数；三头形状/加权CE/全参数有限梯度；融合9层BN每步各更新一次；独立头无参数共享；normalized-zero/raw-black以及混合batch缺失路由跳过死编码器和融合；BN/SyncBN权重严格兼容。少量真实val/test原图走通随机初始化模型的三路评估与指标序列化，仅作基础设施检查，不是实验结果；命令入口可加载。未添加测试文件或逐轮审计，未修改虚拟环境，未同步代码、未启动/停止服务器训练；CUDA/DDP耗时和显存待三轮实测。

## 2026-12-07：M4-B追加同次前向NCKD，保留纯CE对照

用户要求当前M4-B加前面NCKD。在RGF-CMX分支新增rgbt/nckd.py及configs/mfnet_m4b_third_pclean_nckd_400.json，保留纯CE配置/输出。教师为同次train-mode融合logits detach，学生为R/T两单流，无第二次教师编码、无EMA、无TCKD/特征损失。有效GT255排除，教师T=1预测正确且置信度>0.5；选中像素物理剔除GT通道，以T=2算其余8类KL(teacher||student)*T²。GT0背景权重0.25，1..8前景4。两路蒸馏平均，分母为全局全部有效像素，不按选中数/权重和归一化；DDP本rank分子乘world_size，空选中rank贡献可微零且仍同步分母。

完整loss=CE_F+0.5CE_R+0.5CE_T+alpha*(NCKD_R+NCKD_T)/2。因P-Clean无B1类型采样，采用固定总权重最大0.5，不机械套Missing/Degraded类别lambda。累计训练完成前20轮alpha0，第21～60轮线性增至0.5；其余400轮/TF32/seed/BS/33步/几何/优化器与纯CE完全相同，仍用三分之一train261/val131/test131，val缺失均值选best，同一best固定评val/test。NCKD仅增训练算子，参数数目/权重键/推理路径不变。修改工厂传配置、训练入口传累计进度；日志增跨rank平均的CE/NCKD/alpha/加权项及全局教师筛选比例，warmup未筛选时比例null。

新配置三轮benchmark会明确强制alpha0.5，run记录benchmark_nckd_active=true，避免只测到正式训练前20轮零KD开销；这只是活跃路径测速，早期教师筛选量与后期不同，不能承诺准确后期倍率。正式训练使用正常warmup，不恢复测速或CE权重。新输出../outputs/m4b_cmx_third_pclean_nckd_fp32_tf32_seed12345_400ep_v1，完整同步、测速、训练、val/test见README_M4B_NCKD.md。启动命令改用--standalone自动分配端口，避免29545已占用。

必要CPU检查：C−1类KL逐像素参考、GT-logit直接梯度精确零、直接教师/融合头KD梯度为空、ignore255与空mask/全ignore有限零；模拟DDP不等有效像素且某rank空筛选，平均梯度与全局参考一致（不称真实CUDA/DDP测试）。真实M4-B激活KD前反传有限，每编码器一次、9BN各一次更新；同seed初始化逐值相同，预训练664项加载，参数57,602,459不变，state_dict严格兼容且推理输出与CE版一致，alpha0时CE逐值相同。配置对照仅protocol/purpose/nckd字段不同；命令入口和语法通过。没有新增测试文件、环境变更、服务器同步或训练启动，真实耗时/显存/精度未测。
