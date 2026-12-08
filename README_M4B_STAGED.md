# M4-B：独立单模200轮与耦合对照100轮

本阶段在 `RGF-CMX` 分支实现，预算由用户确认：Phase-0 200轮 + Stage-2 100轮。使用全量整理MFNet的train784 / val392 / test393、seed12345、global batch8、双卡每卡4、FP32/TF32、P-Clean。每轮99步，Phase-0每个单模19,800次计划更新，Stage-2每臂9,900次。所有阶段按固定末轮评价，不选best。现有 `train_baseline.py` 的端到端M4-B仍单列为工程基线。

服务器允许的工作根目录为 `/home/data/disk3/lhy/RGBT`。本次代码新建在其子目录 `M4B_phased_20261208_v1`，使用现有 `rgbt-cmx` Python；不安装或修改服务器环境。输入使用根目录内现有 `datasets/MFNet` 与 `weights/mit_b2.pth`。输出、日志、缓存及临时文件统一写入 `outputs/m4b_staged_200_100_seed12345_v1`。至多占用指定的4张空闲GPU，不停止或挤占其他任务。

## 固定实验表

| 阶段/模式 | 轮数 | 可训练部分 | 损失 | 编码器/头学习率倍率 |
|---|---:|---|---|---|
| phase0_rgb | 200 | E_R + D_R | CE_R | 1 / 1 |
| phase0_thermal | 200 | E_T + D_T | CE_T | 1 / 1 |
| df_freeze | 100 | FFM + D_F | CE_F | 编码器冻结 / 1 |
| asym_freeze_r | 100 | E_T + D_T + FFM + D_F | CE_F + 0.5 CE_T | 0.1 / 1 |
| sym_unfreeze | 100 | 全部 | CE_F + 0.5 CE_R + 0.5 CE_T | 0.1 / 1 |
| ce_continue | 100 | E_R + D_R、E_T + D_T，各自CE | 0.5 CE_R + 0.5 CE_T | 0.1 / 1 |

Phase-0两任务各自只编码自身模态，无融合损失或跨模态梯度。输入几何、优化器和结构相同，两路仍沿用上游各自的DropPath配置。Stage-2全部从同一对Phase-0的第200轮 `last.pth` 加载编码器和相应单头；FFM与融合头保留相同seed产生的完整初始状态，优化器重新初始化。所有Stage-2任务使用相同的第200～299数据增强epoch、每步/每模态独立的随机流。融合前向的有无不会改变单模分支的随机序列。

冻结分支关闭梯度、排除出优化器，并在每次父模型 `train()` 后重新置eval，使DropPath/Dropout保持关闭。FFM在backbone容器内，冻结编码器不连带冻结FFM。学习率在每次更新前按分组倍率设置；Phase-0与Stage-2分别使用10轮warmup和各自预算的poly0.9衰减，Stage-2基准lr仍为6e-5、编码器有效lr为其0.1倍。

CE按所有rank的有效GT像素数归一化（ignore255）。CE续训控制与解冻臂使用相同单模系数、增强、随机流、更新次数与优化器设置。它用于排除额外训练时间的影响。新分阶段实验的调度和全局像素归一化与历史E2E入口不完全相同，因此历史E2E仅作独立工程参照。

Stage-2保存时对冻结分支的参数与buffer做逐值比较；断点恢复也对照原Phase-0来源检查冻结不变。`last.pth`保留模型、优化器、scaler、更新数、各rank RNG和运行元数据，每25轮及末轮保存。不保存或使用按缺失均值选择的best。

## 队列启动与依赖

在已验证的服务器代码目录中运行：

```bash
cd /home/data/disk3/lhy/RGBT/M4B_phased_20261208_v1
conda activate rgbt-cmx

python -B tools/run_m4b_stage_queue.py \
  --workspace /home/data/disk3/lhy/RGBT \
  --output-root /home/data/disk3/lhy/RGBT/outputs/m4b_staged_200_100_seed12345_v1 \
  --data /home/data/disk3/lhy/RGBT/datasets/MFNet \
  --pretrained /home/data/disk3/lhy/RGBT/weights/mit_b2.pth \
  --gpus 0 1 2 3
```

上述卡号仅为本次指定资源集合；调度器会等待其中显存低于500MiB的空闲卡。每个训练任务2卡，最多两个并行训练；评估只用1卡。Phase-0的两任务先运行，只有它们都成功完成200轮、保存末轮权重并完成固定val/test评估，才会启动后续四任务。训练失败、权重缺失或评估失败均会阻断依赖任务，不会跳过错误继续训练。

调度器状态写入 `queue_state.json`，各任务分别有 `train.log`、`evaluation.log`、`run.json`、`epochs.jsonl`、`last.pth`、`timing_summary.json` 和 `evaluation/{val,test}/`。调度器单实例使用操作系统文件锁；重启时保留已完成结果，遇到仍存活的旧子进程会停止重启以避免重复占卡。已失败任务保留失败状态，需要检查原因后明确处理。

监控命令：

```bash
cat /home/data/disk3/lhy/RGBT/outputs/m4b_staged_200_100_seed12345_v1/queue_state.json
tail -n 20 /home/data/disk3/lhy/RGBT/outputs/m4b_staged_200_100_seed12345_v1/phase0_rgb/train.log
tail -n 20 /home/data/disk3/lhy/RGBT/outputs/m4b_staged_200_100_seed12345_v1/phase0_thermal/train.log
```

## 单独启动与恢复

例如启动非对称冻结臂（必须已经有两份正式Phase-0末轮权重）：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nnodes=1 --nproc_per_node=2 train_m4b_staged.py \
  --config configs/mfnet_m4b_asym_freeze_r_full_100.json \
  --data /home/data/disk3/lhy/RGBT/datasets/MFNet \
  --pretrained /home/data/disk3/lhy/RGBT/weights/mit_b2.pth \
  --rgb-source /home/data/disk3/lhy/RGBT/outputs/m4b_staged_200_100_seed12345_v1/phase0_rgb/last.pth \
  --thermal-source /home/data/disk3/lhy/RGBT/outputs/m4b_staged_200_100_seed12345_v1/phase0_thermal/last.pth \
  --output /home/data/disk3/lhy/RGBT/outputs/m4b_staged_200_100_seed12345_v1/asym_freeze_r
```

恢复时保留同一配置、代码、数据、进程数与Phase-0路径，在末尾追加 `--resume <该任务目录>/last.pth`。不要与队列重复启动同一任务。

## 评价范围

`tools/eval_m4b_staged.py`只评价该模式真正训练过的输出：Phase-0只报告自己的模态，CE续训只报告RGB/T两路，其余三臂报告融合与两路缺失。不得把未训练的融合头或另一模态的随机输出当作Phase-0实验结果。正式评价要求epoch等于配置末轮，且不是benchmark。val/test均不参与新阶段选模或自动改超参。

可选 `detached_fusion` 配置只实现供胜出策略后续归因检查使用，未放入默认六任务队列。本阶段不加入NCKD、Lovász、EdgeHead或新增增强。

## 核验

行为测试：`python -B -m unittest discover -s tests -p test_m4b_staged.py -v`，覆盖冻结/梯度、学习率倍率、分支随机流一致性、detach梯度控制、ignore255、FP16大像素计数和来源检查。完整测试使用 `python -B -m unittest discover -s tests -v`。

双卡归一化检查：`python -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 tools/check_m4b_distributed_ce.py`，验证像素数不均、空rank与全ignore的损失和梯度匹配合并批次参考。

`tools/smoke_m4b_staged.py`使用实际模型、真实全量数据、双卡DDP，对六种模式各执行两步，并各评价两张val图，所有输出显式标记为benchmark/partial，不能作为研究分数。服务器执行记录与Git提交号见部署报告。
