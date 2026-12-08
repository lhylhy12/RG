# B1 paired experiments: resumed total budget of 300 epochs

On 2026-12-08 the user reduced both running E2/E5 jobs from500 to300 epochs.
The original500 configurations, code snapshots, checkpoints and logs remain
as provenance. The active configurations are now:

- E2 (branch RGF-CMX): configs/mfnet_m4b_b1_full_300.json
- E5 (branch HeMIS-Aligned-GN-FFM-Shared-512-B1):
  configs/mfnet_hemis_aligned_b1_full_300.json

## Continuation and comparison protocol

E2 resumes its complete epoch80 checkpoint (7,920 updates). E5 resumes its
complete epoch20 checkpoint (1,980 updates). Models, optimizer moments, per-rank
RNG, update counters and completed input-plan histories are preserved exactly.
Incomplete work after each saved epoch is repeated. The original outputs remain
untouched except for recording that their jobs stopped for this budget change.

Both jobs end at total epoch300, or29,700 updates (300x99). They use the SAME
learning-rate curve at every epoch, regardless of their different resume points:

- Warmup and the first80 epochs retain the original500-epoch LR formula.
- At update80x99, anchor LR =6e-5*(1-80/500)^0.9.
- Thereafter LR =anchor*((300*99-update)/(220*99))^0.9.

This produces a continuous monotonic decay after warmup, with a zero endpoint
at update29,700. The last actual optimizer update is update29,699. This is a
resumed300-epoch protocol with a shared500-epoch prefix, not a fresh run using
a300-epoch polynomial curve from initialization. Report it under that protocol;
do not mix the two schedules in a result table without identifying the difference.

All architecture, data, B1 probabilities, per-sample CE weights, seed, global
batch8, two GPUs per job, FP32/TF32 and optimizer settings remain as before.
Intermediate val every25 epochs is monitoring only. Full checkpoints every10
epochs retain optimizer and RNG. Both supervisors evaluate the fixed epoch300
last.pth on full val and test, after training; no test-based checkpoint selection.

## Active server jobs

All paths below are under /home/data/disk3/lhy/RGBT.

| Job | Code directory | Output directory | GPUs | Initial supervisor PID |
| --- | --- | --- | --- | --- |
| E2 | M4B_B1_300_20261208_v1 | outputs/m4b_b1_full_fp32_tf32_seed12345_300ep_v1 | 0,1 | 3321991 |
| E5 | HeMIS_Aligned_B1_300_20261208_v1 | outputs/hemis_aligned_b1_full_fp32_tf32_seed12345_300ep_v1 | 2,3 | 3321993 |

Use the existing rgbt-cmx interpreter. No environment installation or modification.
Each output contains budget_transition.json, source_run_500.json and
budget300_launch.json, followed by the normal run.json, epochs.jsonl and logs.
Shared validation: outputs/b1_budget300_preflight_20261208_v1.

## Resume after another interruption

Use the active code directory, matching300 config, same two-GPU world size,
same output directory and its full last.pth. Run tools/run_b1_job.py with all
normal arguments plus --resume <active-output>/last.pth. Keep
PYTHONDONTWRITEBYTECODE=1, OMP_NUM_THREADS=1, PYTHONPATH=<active-code>, and
TMPDIR=/home/data/disk3/lhy/RGBT/tmp/b1e2 (or b1e5). Ensure no original supervisor
or training process for that output is still alive before relaunching.

Strict source/config/data/protocol/world-size/initialization checks still apply.
The one-time migration tool tools/retarget_b1_budget.py validates the old source
identity, allows only the reviewed trainer/schedule edits and budget metadata,
and copies the full checkpoint into a new output directory. It does not relax
ordinary resume checks. Normal future resumes do not require migration again.

## Validation

- Both copies pass3 schedule tests: exact completed-history LR equality,
  continuous/monotonic post-warmup decay, zero endpoint and invalid-bound rejection.
- Migration checks original code and config hashes and exact LR agreement for
  every completed update, preserving original artifacts.
- Independent reload comparison confirms exact equality of every model,
  optimizer and RNG tensor in each original and migrated checkpoint:
  E2:833 model +2,418 optimizer +6 RNG tensors;
  E5:827 model +2,409 optimizer +6 RNG tensors.
- Formal resumed training entered epoch81/300 for E2 and epoch21/300 for E5
  with expected LR and finite losses. Existing architecture/routing preflights
  from the original deployment remain applicable.
