> **Active budget changed on 2026-12-08:** both jobs now resume toward total300 epochs.
> See [README_B1_300_RESUME.md](README_B1_300_RESUME.md) for active paths, the shared
> LR curve and the preserved500-epoch provenance. The500-epoch recipe below is historical.

# E5: HeMIS-Aligned GN-FFM Shared-512 + B1

Branch `HeMIS-Aligned-GN-FFM-Shared-512-B1` starts from `main` (`bf99d5c`).
Only the M4-B encoder scaffold and the shared E2 B1 training/evaluation support
are ported from `RGF-CMX`; previous staged/NCKD experiments are not dependencies.

This is the requested HeMIS-inspired common-latent design, not a reproduction
of the original HeMIS architecture. There is no separate feature-alignment loss
and no guarantee that the two learned coordinates are perfectly aligned.

## Architecture

- Independent MiT-B2 RGB/Thermal encoders initialized from the same ImageNet
  checkpoint. Remove FRMs; keep four original FFMs parallel to the raw streams.
- At each encoder output, each modality gets a channel-preserving
  `Conv1x1(C,C,bias=False) + GroupNorm(16,C)`, C=(64,128,320,512).
  Projections never feed back into the next encoder stage. Total projection
  parameters = 774,144 (including affine GN).
- A single `MLPDecoder(embed_dim=512)` handles every supervised route. Its
  `linear_fuse` normalization is `GroupNorm(32,512)`. No separate D_R/D_T,
  state-specific heads, or state-specific normalization parameters exist.
- Single-modal features are the surviving projected pyramid directly.
- Paired clean/degraded feature at level l is
  `0.5*(R_l+T_l) + sigmoid(beta_l)*GN16(FFM_l(R_l,T_l), affine=False)`.
  Every beta starts at -2.2 (~0.09975 gate). The affine-free residual GN controls
  normalized residual RMS; no learned scale inside that GN can cancel the gate.
- The **eight internal FFM BN layers are retained** and use SyncBN under DDP.
  The decoder has no BN. Clean and degraded paired rows enter each FFM once;
  fully missing images never enter the FFMs. See the shared E2 documentation
  for true empty-row participation on locally empty ranks.
- For training, concatenate all supervised fusion/RGB/Thermal pyramids and
  invoke the shared decoder once, then split logits back into the task subsets.
  Degraded streams have no direct single-head CE; they still influence the
  shared decoder indirectly through paired fusion training, as designed.

For sparse DDP, E5 explicitly uses a512 MiB gradient bucket, large enough for
all model parameters. Small buckets could otherwise launch gradient all-reduce
on one rank while another rank is still in SyncBN backward. Zero-valued graph
dependencies order the four FFM stages' backward collectives; they carry no
feature signal and have zero derivative. An exact unit test verifies unchanged
parallel outputs and input/gate gradients. These are execution controls, not
new losses or feature fusion terms.

Evaluation uses the shared decoder separately for each route with its deployed
batch shape, avoiding small cuDNN/TF32 batch-shape rounding differences. Training
continues to concatenate supervised routes into one shared-decoder call.

## Fixed comparison protocol

Use the exact E2 data, B1 recipe, sample-normalized CE weights, seed, batch,
precision, optimizer, warmup/poly schedule and fixed-final rule documented in
`README_M4B_B1_500.md`. The two JSON configurations differ only in experiment
name/model/purpose. No auxiliary loss, KD, Lovasz or edge head is used;
`alignment_loss_weight=0` is enforced by the training entrypoint.

Full MFNet train784/val392/test393; seed12345; global batch8 (2x4); FP32/TF32;
500x99=49,500 updates. Save full resume state every10 epochs. Intermediate val
every25 epochs is monitoring only. Full val/test use the identical epoch500
`last.pth`; test is not used for checkpoint selection.

The paired input-plan SHA must match E2 for the same epoch. Formal training
also asserts each epoch's observed five-state counts equal its planned counts.

## Run

Code and output are new directories inside the authorized RGBT workspace;
the existing `rgbt-cmx` environment is reused without installation/modification.

```bash
cd /home/data/disk3/lhy/RGBT/HeMIS_Aligned_B1_20261208_v1
/home/useradmin/anaconda3/envs/rgbt-cmx/bin/python -B tools/run_b1_job.py \
  --config "$PWD/configs/mfnet_hemis_aligned_b1_full_500.json" \
  --data /home/data/disk3/lhy/RGBT/datasets/MFNet \
  --pretrained /home/data/disk3/lhy/RGBT/weights/mit_b2.pth \
  --output /home/data/disk3/lhy/RGBT/outputs/hemis_aligned_b1_full_fp32_tf32_seed12345_500ep_v1 \
  --gpus 2,3
```

Set `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH` to this code directory and `TMPDIR`
to `/home/data/disk3/lhy/RGBT/tmp/b1e5`. Job state/commands are recorded in
`job_status.json`; training and final val/test each have their own log files.

## Verification

- Seven shared B1 objective/routing/worker-plan tests and four E5 tests:
  exact architecture/projection count, residual scale bound, one shared decoder
  call, unchanged parallel feature values/gradients after collective ordering,
  and equality of evaluation with explicit single/fused routes.
- Real two-GPU tests include a worst-case clean batch4 per GPU at480x640,
  locally empty fusion, globally missing steps, switching routes, all-ignore
  labels, finite gradients and equal SyncBN state across ranks.
- Real-data FP32/TF32 training, checkpoint resume and partial val evaluation
  are checked before the formal run. Partial outputs are labeled smoke and
  are not research results.
