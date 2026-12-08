# E2 deployment — 2026-12-08

- Branch: RGF-CMX.
- Corrected code: /home/data/disk3/lhy/RGBT/M4B_B1_20261208_v2.
- Formal output: /home/data/disk3/lhy/RGBT/outputs/m4b_b1_full_fp32_tf32_seed12345_500ep_v2.
- Existing environment: rgbt-cmx; GPUs0,1.
- Full MFNet, B1 50/20/30, sample-normalized CE, fixed ep500, FP32/TF32, seed12345, batch8, 49500 updates.
- Automatic final val/test evaluation; intermediate val monitoring every25 epochs; full resume state every10.
- Verification in outputs/b1_e2_e5_preflight_20261208_v1: 7 unit tests, including persistent-worker augmentation-plan agreement; five real CUDA/DDP edge cases per rank; full480x640 batch8 training and resume smokes; two-image val evaluation smoke.
- Sparse BN synchronization, absent encoder bypass, damaged single-head exclusion and explicit evaluation route equivalence passed.
- Initial v1 launch was stopped after log inspection exposed worker epoch tags one ahead of the main plan. Its code/output/logs are preserved; v2 restarts from ImageNet. Worker tags now use epoch, sampler permutation uses epoch+1, and every formal epoch asserts observed augmentation counts equal its recorded plan.
- Local Python has no torch; executable tests used the existing server environment, without installing packages.

Corrected formal supervisor PID is recorded in job_status.json alongside the exact command.
