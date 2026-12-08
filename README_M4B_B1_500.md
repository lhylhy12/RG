> **Active budget changed on 2026-12-08:** both jobs now resume toward total300 epochs.
> See [README_B1_300_RESUME.md](README_B1_300_RESUME.md) for active paths, the shared
> LR curve and the preserved500-epoch provenance. The500-epoch recipe below is historical.

# E2: M4-B + B1, full MFNet, fixed epoch 500

This experiment starts from the checked ImageNet MiT-B2 weights, not a P-Clean
or staged checkpoint. It retains M4-B's independent encoders without FRM,
separate GN MLP256 RGB/Thermal heads, four parallel original FFMs (8 BN), and
the original MLP512 fusion decoder (1 BN). No KD or auxiliary loss is added.

## Shared E2/E5 training contract

- Full MFNet train784/val392/test393; seed12345; global batch8 = 2 GPUs x 4.
- 500 epochs x 99 steps = 49,500 updates. FP32/TF32; AdamW, LR6e-5,
  weight decay0.01, warmup10 epochs, poly power0.9. Set LR before each update;
  encoders and heads use the same LR. Norm and bias parameters have no decay.
- Preserve existing BGR/OpenCV flip/scale/crop and normalized-zero/GT255 pad.
  Original B1 recipe: 50% clean, 20% full missing (10% each direction),
  30% degradation (15% global, 15% local), at most one affected modality.
  These are sampling probabilities, not enforced per-batch quotas.
- Explicit five-state metadata, independent of pixel statistics. For every
  image, average CE over its valid pixels first, then apply the weights below,
  then take the global sample mean. An all-ignore image contributes zero.

| State | Fusion | RGB single | Thermal single |
|---|---:|---:|---:|
| Clean | .50 | .25 | .25 |
| RGB degraded | .50 | 0 | .50 |
| Thermal degraded | .50 | .50 | 0 |
| RGB missing | 0 | 0 | 1 |
| Thermal missing | 0 | 1 | 0 |

Missing samples bypass the absent encoder and the FFMs. Degraded streams are
encoded for fusion but never supervised through their own single head.
Clean and degraded paired features are concatenated for one FFM call per
stage per step. DDP uses SyncBN for the existing 9 BN layers. An empty local
fusion subset executes the same layers with **zero rows**, not dummy images,
to participate in SyncBN forward/backward. If fusion is globally empty, all
ranks skip it. The upstream attention and decoder reshapes are made defined
for zero rows without changing state_dict keys or nonempty arithmetic.

DDP loss is `world_size * local_weighted_sample_sum / global_sample_count`;
there are no separate head/event denominators. `find_unused_parameters=True`
supports changing missing/healthy routes across ranks and steps.

## Selection, resume and evaluation

`train_b1_sample.py` is a new entrypoint; previous training scripts stay separate.
Intermediate val every25 epochs is monitoring only. No best checkpoint is
selected. `last.pth` includes optimizer and per-rank RNG every10 epochs and at
the final epoch. `--resume` checks config, sources, data, initialization, world
size and smoke status. Use absolute output paths and never move a running
job's output directory.

`tools/run_b1_job.py` runs training, then complete native-resolution, BGR,
single-scale/no-flip val and test evaluations of the **same epoch500 last.pth**.
It records each subprocess and exit code in `job_status.json`. Training never
reads test images. Smoke checkpoints are explicitly labeled and cannot be
used for full test evaluation.

```bash
cd /home/data/disk3/lhy/RGBT/M4B_B1_20261208_v2
/home/useradmin/anaconda3/envs/rgbt-cmx/bin/python -B tools/run_b1_job.py \
  --config "$PWD/configs/mfnet_m4b_b1_full_500.json" \
  --data /home/data/disk3/lhy/RGBT/datasets/MFNet \
  --pretrained /home/data/disk3/lhy/RGBT/weights/mit_b2.pth \
  --output /home/data/disk3/lhy/RGBT/outputs/m4b_b1_full_fp32_tf32_seed12345_500ep_v2 \
  --gpus 0,1
```

Use the existing rgbt-cmx environment. Set `PYTHONDONTWRITEBYTECODE=1`,
`PYTHONPATH` to this code directory and `TMPDIR` to a short subdirectory inside
`/home/data/disk3/lhy/RGBT/tmp`. No package/environment modification is needed.

## Verification

`tests/test_b1_sample.py` checks exact per-image weights/gradients against a
dense reference with unequal valid-pixel counts; missing encoder bypass;
degraded single-head exclusion; one FFM call; all-ignore behavior; and exact
nonempty upstream attention outputs/gradients after empty-shape support.

`tools/check_b1_ddp.py` exercises real two-GPU changing routes, locally empty
fusion, globally all-missing steps, all-ignore labels, synchronized BN state,
finite gradients and equivalence of explicit inference routes.

The persistent-worker test also checks that actual sample states equal the
main-process augmentation plan across changing epochs. Formal training asserts
this equality after every full epoch. Worker tags use the dataset epoch while
the upstream sampler permutation independently uses epoch+1.
