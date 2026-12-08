# M4-B 分阶段实现与部署记录

日期：2026-12-08。用户确认 Phase-0 200轮＋Stage-2 100轮。

## 实现范围

新增独立入口 `train_m4b_staged.py`，默认队列依次覆盖两个独立单模 Phase-0、DF-Freeze、Asym-Freeze-R、Sym-Unfreeze 和匹配的 CE 续训控制。保留现有端到端入口。可选 detached-fusion 仅供后续归因，不进入本次默认队列。核心对照没有加入 NCKD、Lovász、EdgeHead 或额外增强。

全量整理 MFNet 的 train784 / val392 / test393；seed12345；双卡 global batch8；FP32/TF32。每轮99步。Phase-0每个单模19,800次计划更新，Stage-2每臂9,900次。全部使用固定末轮权重，评估不参与训练或选模。详细方法和命令见 `README_M4B_STAGED.md`。

## 计算环境与目录约束

- 服务器：`useradmin@10.32.37.104:30122`。
- 允许的工作根目录：`/home/data/disk3/lhy/RGBT`。
- 本次新代码目录：`/home/data/disk3/lhy/RGBT/M4B_phased_20261208_v1`。
- 输出根目录：`/home/data/disk3/lhy/RGBT/outputs/m4b_staged_200_100_seed12345_v1`。
- 复用解释器：`/home/useradmin/anaconda3/envs/rgbt-cmx/bin/python`；torch2.5.1+cu121。
- 输入：根目录下已有的 `datasets/MFNet` 和 `weights/mit_b2.pth`。
- 指定GPU集合0、1、2、3；每个训练任务2卡，最多同时4卡；评估1卡。仅在显存低于500MiB时分配，不终止其他任务。
- 未安装、修改或删除服务器环境。临时文件与缓存写在上述输出根目录内，关闭Python字节码写入。

## 已执行验证

1. 六种正式模式均使用真实模型、真实数据和双卡DDP执行两次更新，并各评估两张val图。全部通过。日志：`validation/smoke_driver.log`；结构化记录：`validation/smoke/smoke_summary.json`。这些输出明确标记benchmark/partial，不能作为研究分数。
2. 最终修正后的完整单元测试42项通过：`python -B -m unittest discover -s tests -v`。服务器日志：`validation/unittest_final.log`。
3. 真实双卡NCCL验证：`python -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 tools/check_m4b_distributed_ce.py`。有效像素数不均、一个rank全部ignore、全部rank为ignore的三种情况，损失与梯度均匹配合并批次参考。日志：`validation/distributed_ce.log`。
4. 冻结分支双卡短跑先保存，再从末轮权重恢复到下一轮；四次更新完成，冻结参数检查通过，日志出现 `RESUME SMOKE PASSED`：`validation/resume_smoke.log`。

## 实现审查

已有独立上下文审阅代理 `/root/m4b_coupling_review` 对代码只读审查。审查范围包括冻结与eval、每步学习率、分支随机流、共享初始化、CE控制、detach、恢复及队列依赖。审阅发现并已修复：

- Phase-0来源必须同时满足保存epoch、配置总epoch和所需200轮预算一致，并且运行与配置均声明fixed_final。防止将400轮任务的第200轮中间权重当成200轮末轮权重。
- CE以float32计算求和与有效像素计数，防止FP16大分辨率下计数溢出。正式队列使用FP32，另有FP16大计数回归测试。
- 恢复时，冻结参考从原始Phase-0来源建立，再校验恢复后的模型；不将已漂移的恢复权重作为参考。

审阅模型与执行模型同家族，`review_independence: same-family`，`acceptance_status: provisional`。代码审查和烟测不等于研究结论已经成立；正式训练尚需完成，单种子结果仅作筛选。

## 正式启动与追踪

运行 `README_M4B_STAGED.md` 中的队列命令。调度器等待两个Phase-0的训练及固定val/test评估成功后，才启动四个Stage-2任务；失败会阻断依赖任务。

Git部署版本由服务器新代码目录中的 `DEPLOYED_COMMIT.txt` 记录。正式启动证据、解释器、命令、PID和版本保存在输出根目录的 `deployment.json`；实时状态在 `queue_state.json`，总日志在 `queue.log`。这些服务器文件记录实际运行信息，不以本报告中的计划代替启动成功。
