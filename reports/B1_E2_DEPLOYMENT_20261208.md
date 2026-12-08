# E2 deployment — 2026-12-08

- Branch: RGF-CMX.
- Code: /home/data/disk3/lhy/RGBT/M4B_B1_20261208_v1.
- Output: /home/data/disk3/lhy/RGBT/outputs/m4b_b1_full_fp32_tf32_seed12345_500ep_v1.
- Existing environment: rgbt-cmx; supervisor PID3284668; GPUs0,1.
- Protocol: full MFNet, B1 50/20/30, sample-normalized CE, fixed ep500, FP32/TF32, seed12345, batch8, 49500 updates.
- Automatic final val/test evaluation; intermediate val monitoring every25 epochs; full resume state every10.
- Verification in outputs/b1_e2_e5_preflight_20261208_v1: 6 unit tests; five real CUDA/DDP edge cases per rank; full480x640 batch8 training2x3 steps; checkpoint resumed epoch3 to9 total updates; two-image val evaluation smoke.
- Sparse BN synchronization, absent encoder bypass, damaged single-head exclusion and explicit evaluation route equivalence passed.
- Local Python has no torch; executable tests used the existing server environment, without installing packages.
- No supplementary staged/NCKD/Lovasz/EdgeHead jobs launched.
