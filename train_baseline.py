"""torchrun 入口：CMX B2 / RGF-CMX / M4-B，独立可恢复训练；训练期间不访问 test 图像。"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from rgbt.common import digest, read_json, sha256, write_json
from rgbt.data import TrainDataset, verify_files, EpochTaggedSampler, train_loader_options
from rgbt.launch import validate_startup
from rgbt.model import build_model, load_imagenet, parameter_groups
from rgbt.robustness import all_scores
from rgbt.runtime import code_identity, validate


def atomic_save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def rng_state():
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}


def configure_backends(config):
    deterministic = bool(config.get("deterministic", False))
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = bool(config.get("cudnn_benchmark", True))
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = bool(config.get("allow_tf32", True))
    torch.backends.cudnn.allow_tf32 = bool(config.get("allow_tf32", True))
    return {"cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def official_checkpoint_due(epoch, config):
    start=int(config.get("checkpoint_start_epoch",250));step=int(config.get("checkpoint_step",25))
    if start<1 or step<1:raise ValueError("checkpoint start/step must be positive")
    return (epoch>=start and epoch%step==0) or epoch==config["epochs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--benchmark-epochs", type=int, default=0)
    parser.add_argument("--precision", choices=["fp16", "fp32"])
    parser.add_argument("--workers", type=int)
    parser.add_argument("--verify-data", action="store_true")
    args = parser.parse_args()
    rank, world, local = (int(os.environ.get(k, d)) for k, d in [("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)])
    cfg, meta = validate_startup(args.config, args.data, args.pretrained,
                                 world_size=world, local_rank=local,
                                 device_count=torch.cuda.device_count(),
                                 local_world_size=int(os.environ.get("LOCAL_WORLD_SIZE", world)))
    if args.precision:
        cfg["precision"] = args.precision
    if args.workers is not None:
        cfg["workers_per_rank"] = args.workers
    official=cfg.get("selection")=="official_periodic"
    rgf = cfg.get("model", "cmx") == "rgf_cmx"
    m4b = cfg.get("model") == "m4b_cmx"
    branched = rgf or m4b
    nckd = cfg.get("nckd") is not None
    if nckd and not m4b:
        raise ValueError("NCKD currently supports M4-B only")
    strong = rgf and "strong_augment" in cfg
    if rgf:
        if not official or "missing_augment" in cfg:
            raise ValueError("RGF supports P-Clean or strong_augment on the new-base geometry")
    if m4b and (not official or "missing_augment" in cfg or "strong_augment" in cfg):
        raise ValueError("M4-B currently supports P-Clean on the new-base geometry only")
    if strong:
        from rgbt.b1_official import RGFStrongTrainDataset, validate_strong_recipe
        strong_probabilities = validate_strong_recipe(cfg["strong_augment"])
    if official:
        if (cfg.get("backbone"),cfg.get("decoder_embed_dim"),cfg["dataset"],cfg["classes"])!=("mit_b2",512,"mfnet",9):raise ValueError("official path is MFNet MiT-B2/MLP512 only")
        official_checkpoint_due(cfg["epochs"],cfg)
    # 数据/权重错误也在初始化通信组之前发现，避免伴随无关NCCL清理警告。
    protocol = read_json(Path(__file__).parent / "protocols/robust_v1.json")
    if args.verify_data:
        verify_files(args.data, meta, ["train"] + (["val"] if cfg["dataset"] == "mfnet" and (not official or branched) else []))
    actual_sha = sha256(args.pretrained)
    if cfg.get("pretrained_sha256") and cfg["pretrained_sha256"] != actual_sha:
        raise ValueError("ImageNet 权重 SHA256 不符")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    model_seed = seed if branched else local if official and world>1 else seed
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    backends = configure_backends(cfg)
    dataset = (RGFStrongTrainDataset if strong else TrainDataset)(args.data, cfg, protocol)
    sampler = EpochTaggedSampler(DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=official))
    loader_settings = train_loader_options(cfg)
    loader_generator = torch.Generator().manual_seed(seed + rank)
    loader = DataLoader(dataset, batch_size=cfg["global_batch"] // world, sampler=sampler,
                        generator=loader_generator, **loader_settings)
    model = build_model(cfg["classes"], sync_bn=world > 1, kind=cfg.get("model", "cmx"), nckd=cfg.get("nckd"))
    init_report = load_imagenet(model, args.pretrained)
    model.to(device)
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg["weight_decay"]), lr=cfg["lr"], betas=(0.9, 0.999))
    amp = cfg["precision"] == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    run = {"config": cfg, "config_sha256": digest(cfg), "manifest_sha256": meta["manifest_sha256"],
           "protocol_sha256": digest(protocol), "code_sha256": code_identity(), "pretrained": init_report,
           "world_size": world, "per_gpu_batch": cfg["global_batch"] // world,
           "steps_per_epoch": dataset.steps, "planned_updates": cfg["epochs"] * dataset.steps,
           "benchmark_only": bool(args.benchmark_epochs), "torch": str(torch.__version__),
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(local),
           "backends": backends, "train_loader": loader_settings,
           "normalization": "SyncBatchNorm" if world > 1 else "BatchNorm2d",
           "evaluation": "disabled during official-periodic training; evaluate separately on test" if official else "float32 tensors; TF32 follows recorded backend flags; native-resolution single scale; no flip",
           "augmentation": "upstream OpenCV BGR/linear resize, random flip/crop, centered normalized-zero and GT255 padding; stateless worker RNG" if official else "random flip, random scale with Pillow bilinear, random crop, normalized zero padding",
           "official_periodic":official,
           "torch_model_seed":model_seed,
           "input_color_order":"BGR upstream cv2 flag" if official else "RGB Pillow",
           "lr_timing":"after optimizer step" if official else "before optimizer step",
           "note": "Public-source-compatible MFNet adaptation; see config upstream_alignment limitations; test selection reported separately" if official else "controlled baseline; upstream network unchanged; not a bit-exact reproduction of published training"}
    if rgf:
        run.update(model="rgf_cmx", normalization="GN heads/projections; encoder LayerNorm; no BN/SyncBN",
                   evaluation="BGR native SS/no flip; val overall two-missing mean selects best; no test access; TF32 follows recorded flags",
                   checkpoint_selection="val_missing_only_mean", official_periodic=False,
                   loss="CE_F + 0.5 CE_R + 0.5 CE_T; P-Clean only",
                   note="New joint-training model from ImageNet; independent encoders without FRM/FFM; not frozen BSR-T1 or original CMX")
    if strong:
        run.update(augmentation_marginals=strong_probabilities,
                   augmentation="Original B1 recipe after unchanged BGR/OpenCV geometry; seed/epoch/sample_id; normalized-zero missing",
                   loss="CE_F(both present) + 0.5 CE_R(R present) + 0.5 CE_T(T present); per-head global valid-pixel mean; no distillation",
                   ddp_find_unused_parameters=True)
    if m4b:
        run.update(model="m4b_cmx", normalization="9 SyncBN (DDP) / BN (single GPU) in FFMs/fused head; GN16 single heads; encoder LayerNorm",
                   evaluation="BGR native SS/no flip; val overall two-missing mean selects best; no test access; TF32 follows recorded flags",
                   checkpoint_selection="val_missing_only_mean", official_periodic=False,
                   loss="CE_F + 0.5 CE_R + 0.5 CE_T; P-Clean only; no distillation",
                   data_root=str(Path(args.data).resolve()),
                   split_sample_counts={s: len(meta["splits"][s]) for s in ("train", "val", "test")},
                   note="ImageNet initialization; independent raw encoder pyramids; separate MLP256 single heads; original parallel FFMs + MLP512; no FRM writeback")
    if nckd:
        run.update(loss="CE_F + 0.5 CE_R + 0.5 CE_T + alpha * (NCKD_R + NCKD_T)/2",
                   distillation={**cfg["nckd"], "teacher": "same-forward train-mode fused logits, detached",
                                 "denominator": "all globally valid GT pixels, not selected pixels",
                                 "student_branches": ["rgb_only", "thermal_only"],
                                 "extra_encoder_forward": False},
                   benchmark_nckd_active=bool(args.benchmark_epochs))
    out = Path(args.output)
    # 仅 rank0 检查，再广播；否则快 rank 先写 run.json 会使慢 rank 误认为目录已被使用。
    problem = ["输出已有 run.json，请换目录或显式 --resume" if rank == 0 and
               (out / "run.json").exists() and not args.resume else None]
    if world > 1:
        dist.broadcast_object_list(problem, src=0)
    if problem[0]:
        raise ValueError(problem[0])
    start_epoch, update_count, best = 0, 0, -1.0
    resume_rng = None
    if args.resume:
        # 仅加载本脚本写出的训练状态；不对外部检查点启用任意 pickle。
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        previous = saved["run"]
        for key in ["config_sha256", "manifest_sha256", "protocol_sha256", "code_sha256", "world_size", "benchmark_only"]:
            if previous[key] != run[key]:
                raise ValueError(f"恢复条件改变: {key}")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch, update_count, best = saved["epoch"], saved["updates"], saved["best_val"]
        resume_rng = saved["rng_per_rank"][rank]
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "run.json", run)
        print(json.dumps({k:run[k] for k in ["world_size", "per_gpu_batch", "steps_per_epoch", "planned_updates", "benchmark_only", "backends", "train_loader"]}), flush=True)
    if world > 1:
        dist.barrier()
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=strong,
                                      broadcast_buffers=not rgf) if world > 1 else model
    # rank-specific dropout RNG; augmentation uses independent, stateless sample seeds.
    if not official or branched:
        torch.manual_seed(seed + rank)
        torch.cuda.manual_seed(seed + rank)
    if resume_rng:
        torch.set_rng_state(resume_rng["torch"])
        torch.cuda.set_rng_state(resume_rng["cuda"])
    total_steps = cfg["epochs"] * dataset.steps
    warmup = cfg["warmup_epochs"] * dataset.steps
    end_epoch = min(cfg["epochs"], args.benchmark_epochs) if args.benchmark_epochs else cfg["epochs"]
    timings, skipped_updates = [], 0
    for epoch in range(start_epoch, end_epoch):
        dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        if official:sampler.sampler.set_epoch(epoch+1)
        wrapped.train()
        torch.cuda.reset_peak_memory_stats()
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        began = time.perf_counter()
        loss_sum = 0.0
        if nckd:
            loss_stats_sum = torch.zeros(8, dtype=torch.float64, device=device)
        for step, batch in enumerate(loader):
            a, b, gt = batch[:3]
            current = epoch * dataset.steps + step
            lr = cfg["lr"] * (current / max(1, warmup) if current < warmup else (1 - current / total_steps) ** cfg["lr_power"])
            if not official:
                for group in optimizer.param_groups:group["lr"] = lr
            a, b, gt = a.to(device, non_blocking=True), b.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            availability = batch[3].to(device, non_blocking=True) if strong else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                if nckd:
                    # Benchmark the active path, rather than 3 zero-weight warmup epochs.
                    progress = cfg["nckd"]["warmup_end_epoch"] if args.benchmark_epochs else epoch + (step + 1) / len(loader)
                    loss = wrapped(a, b, gt, progress=progress)
                    loss_stats_sum += model.loss_stats.double()
                else:
                    loss = wrapped(a, b, gt, availability=availability) if strong else wrapped(a, b, gt)
            finite = torch.isfinite(loss.detach()).to(torch.int32)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("出现非有限 loss；停止并检查 AMP/数据，不继续保存坏状态")
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if official:
                for group in optimizer.param_groups:group["lr"] = lr
            skipped = scaler.get_scale() < old_scale
            skipped_updates += int(skipped)
            update_count += int(not skipped)
            loss_sum += float(loss.detach())
            if rank == 0 and (step % 25 == 0 or step + 1 == len(loader)):
                extra = f" nckd={float(model.loss_stats[3]):.5f} alpha={float(model.loss_stats[4]):.4f}" if nckd else ""
                print(f"epoch={epoch+1}/{cfg['epochs']} step={step+1}/{len(loader)} loss={float(loss.detach()):.5f} lr={lr:.8g} skipped_amp={skipped_updates}{extra}", flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - began
        numbers = torch.tensor([elapsed, torch.cuda.max_memory_allocated() / 1024 ** 3,
                                torch.cuda.max_memory_reserved() / 1024 ** 3], device=device)
        if world > 1:
            dist.all_reduce(numbers, op=dist.ReduceOp.MAX)
        elapsed, peak, reserved = numbers.tolist()
        row = {"epoch": epoch + 1, "seconds": elapsed, "seconds_per_step": elapsed / len(loader),
               "samples_per_second": len(dataset) / elapsed, "max_rank_peak_allocated_GiB": peak,
               "max_rank_peak_reserved_GiB": reserved, "rank0_mean_loss": loss_sum / len(loader),
               "updates": update_count, "skipped_amp_updates": skipped_updates}
        if nckd:
            if world > 1:
                dist.all_reduce(loss_stats_sum)
            stats = loss_stats_sum.tolist()
            names = ("mean_ce_f", "mean_ce_r", "mean_ce_t", "mean_nckd",
                     "mean_alpha", "mean_weighted_nckd")
            row["distillation"] = {k: stats[i] / (world * len(loader)) for i, k in enumerate(names)}
            row["distillation"]["teacher_selected_fraction"] = stats[6] / max(1, stats[7]) if stats[4] > 0 else None
        is_best = False
        should_val = (branched and not args.benchmark_epochs and
                      ((epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == end_epoch)) or (
                     not official and cfg["dataset"] == "mfnet" and ((args.benchmark_epochs and epoch + 1 == end_epoch) or
                     (not args.benchmark_epochs and ((epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == end_epoch))))
        if should_val:
            vt = time.perf_counter()
            if branched:
                from rgbt.rgf_eval import evaluate
                row["validation"] = evaluate(model, args.data, meta, protocol, "val", device, rank, world)
                metric = row["validation"]["missing_only_mean"]["overall"]
            else:
                hist = validate(model, args.data, meta, protocol, "val", device, rank, world)
                row["validation"] = all_scores(hist, "mfnet")
                metric = row["validation"]["mIoU9"]["mIoU"]
            row["validation_seconds"] = time.perf_counter() - vt
            is_best = metric > best
            best = max(best, metric)
        timings.append(row)
        if rank == 0:
            with open(out / "epochs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
        save_now = epoch + 1 == end_epoch or (epoch + 1) % cfg["eval_every"] == 0 or is_best or (official and official_checkpoint_due(epoch+1,cfg))
        if save_now:
            states = [None] * world
            if world > 1:
                dist.all_gather_object(states, rng_state())
            else:
                states[0] = rng_state()
            if rank == 0:
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                         "epoch": epoch + 1, "updates": update_count, "best_val": best, "run": run,
                         "rng_per_rank": states}
                atomic_save(out / "last.pth", state)
                if official and not args.benchmark_epochs and official_checkpoint_due(epoch+1,cfg):
                    atomic_save(out/f"epoch_{epoch+1}.pth",{"model":model.state_dict(),"epoch":epoch+1,"run":run})
                if is_best and not args.benchmark_epochs:
                    metric_name = "val_missing_only_mean" if branched else "val_mIoU9"
                    atomic_save(out / "best.pth", {"model": model.state_dict(), "epoch": epoch + 1,
                                "run": run, metric_name: best})
            if world > 1:
                dist.barrier()
    if rank == 0:
        stable = timings[1:] or timings
        mean_seconds = sum(r["seconds"] for r in stable) / len(stable) if stable else None
        write_json(out / "timing_summary.json", {"epochs_measured": len(timings), "exclude_first_epoch_when_possible": True,
                   "steady_epoch_seconds": mean_seconds, "projected_training_hours_without_validation_checkpoint_io":
                   mean_seconds * cfg["epochs"] / 3600 if mean_seconds else None,
                   "benchmark_only": bool(args.benchmark_epochs), "records": timings,
                   "note": "训练时间包含加载/反传/同步；验证与存盘另计。三轮测速只是本机实测外推，不能跨设备套用。"})
        print("COMPLETE", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
