# E2 / E5 deployment — 2026-12-08

| Experiment | Branch | GPUs | Code directory | Output directory |
|---|---|---|---|---|
| E2 M4-B+B1 | RGF-CMX, commit8596e27 | 0,1 | /home/data/disk3/lhy/RGBT/M4B_B1_20261208_v2 | /home/data/disk3/lhy/RGBT/outputs/m4b_b1_full_fp32_tf32_seed12345_500ep_v2 |
| E5 HeMIS-Aligned GN-FFM Shared-512+B1 | HeMIS-Aligned-GN-FFM-Shared-512-B1, based on main bf99d5c | 2,3 | /home/data/disk3/lhy/RGBT/HeMIS_Aligned_B1_20261208_v1 | /home/data/disk3/lhy/RGBT/outputs/hemis_aligned_b1_full_fp32_tf32_seed12345_500ep_v1 |

Existing interpreter: /home/useradmin/anaconda3/envs/rgbt-cmx/bin/python. No environment changes. Supervisor PIDs3291882 /3311581. All server writes and temporary work are inside /home/data/disk3/lhy/RGBT; no unrelated task was stopped.

Both use full MFNet, seed12345, batch8=2x4, FP32/TF32, original BGR/OpenCV geometry and B1 pixel operations, clean/missing/degraded50/20/30, identical per-image valid-pixel CE and state weights, AdamW LR6e-5,10-epoch warmup/poly0.9,500x99=49500 updates. Configs differ only in model/protocol/purpose. No KD, alignment loss, Lovasz or edge supervision. Intermediate val every25 epochs is monitoring only. Full resume state every10 epochs; no best selection. Supervisors evaluate the same formal epoch500 last.pth on full val and test, then record completion in job_status.json.

E5 has57,319,821 parameters versus E2's57,602,459. It removes independent256 heads, adds774,144 projection parameters, retains8 FFM BN layers, uses an affine-free residual GN and beta=-2.2 at each level, and shares one GN512 decoder.

Execution-specific safeguards: E5 uses a single512 MiB DDP gradient bucket and zero-valued graph dependencies to order FFM backward collectives. These avoid DDP/SyncBN collective interleaving with empty local fusion subsets. Unit tests confirm the dependencies preserve parallel feature values and input/gate gradients exactly. Evaluation calls the same shared decoder separately at each deployed route's batch size to avoid TF32 batch-shape rounding differences; training still batches tasks into one call. E2 uses its already verified ordinary DDP bucketing. The core objective/data/learning-rate/selection protocol is shared.

Verification logs: /home/data/disk3/lhy/RGBT/outputs/b1_e2_e5_preflight_20261208_v1. Seven E2 tests and eleven E5/shared tests passed. Real two-GPU tests verify empty local fusion ranks in both directions, globally missing steps, switching routes, all-ignore labels, finite gradients, equal BN state and explicit inference routes. E5 additionally passes full clean batch4/GPU at480x640 (~13.26 GiB allocated without the configured benchmark/TF32 smoke overhead). Real-data FP32/TF32 training and checkpoint-resume smokes use3 steps/epoch; E5 peak in these smokes15.52 GiB. Two-image val smoke evaluations are labeled partial and are not experimental results.

The initial E2 v1 launch was interrupted after a worker epoch-tag mismatch was found in its first epoch logs. Its code/output/logs are preserved, its job_status marks it interrupted, and corrected E2 v2 restarts from ImageNet. The worker tag stays at epoch while the sampler permutation uses epoch+1. Both formal runs assert every epoch's actual augmentation-state counts equal its recorded plan. Their paired input-plan SHA must also match for the same epoch.

The preflight directory retains failed E5 diagnostic logs as provenance; only e5_final_unit.log/e5_final_ddp.log describe the accepted code. Full experiment outcomes remain pending; launch/smoke checks do not establish improved segmentation accuracy.
