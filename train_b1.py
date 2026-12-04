"""B1共享增强及M1_static/M1_gate公平对比；MFNet train/val，禁止训练期读test。"""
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
from rgbt.runtime import code_identity, validate, model_state_sha
from rgbt.augment import StrongTrainDataset, augmentation_probabilities
from rgbt.b3_modules import ARMS, attach_variant, INDEPENDENT_GATE_VERSION


def atomic_save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def save_checkpoints(out, state, config, *, is_best, benchmark_only):
    """原配方文件名不变；新协议显式命名最佳与正式末轮检查点。"""
    atomic_save(out / "last.pth", state)
    if is_best and not benchmark_only:
        atomic_save(out / config.get("best_checkpoint", "best.pth"),
                    {"model": state["model"], "epoch": state["epoch"],
                     "run": state["run"], "val_mIoU9": state["best_val"]})
    if not benchmark_only and state["epoch"] == config["epochs"] and config.get("final_checkpoint"):
        os.replace(out / "last.pth", out / config["final_checkpoint"])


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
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
    if cfg["dataset"] != "mfnet":
        raise ValueError("本轮三组入口固定MFNet；FMB开发需先显式接入固定train_sub/val_sub，禁止直接拿test选模")
    # 数据/权重错误也在初始化通信组之前发现，避免伴随无关NCCL清理警告。
    protocol = read_json(Path(__file__).parent / "protocols/robust_v1.json")
    if args.verify_data:
        verify_files(args.data, meta, ["train"] + (["val"] if cfg["dataset"] == "mfnet" else []))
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
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    backends = configure_backends(cfg)
    dataset = StrongTrainDataset(args.data, cfg, protocol)
    sampler = EpochTaggedSampler(DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=False))
    loader_settings = train_loader_options(cfg)
    loader_generator = torch.Generator().manual_seed(seed + rank)
    loader = DataLoader(dataset, batch_size=cfg["global_batch"] // world, sampler=sampler,
                        generator=loader_generator, **loader_settings)
    model = build_model(cfg["classes"], sync_bn=world > 1)
    init_report = load_imagenet(model, args.pretrained)
    shared_initial_sha = model_state_sha(model)
    original_params = sum(p.numel() for p in model.parameters())
    model = attach_variant(model, args.arm, cfg['seed'])
    extra_params = sum(p.numel() for p in model.parameters()) - original_params
    if args.arm == 'M1_static' and extra_params != 0:
        raise RuntimeError('静态解耦新增参数，应为0')
    if args.arm == 'M1_gate' and not 0 < extra_params < 50000:
        raise RuntimeError('门控新增参数不在预算内')
    model.to(device)
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg["weight_decay"]), lr=cfg["lr"], betas=(0.9, 0.999))
    amp = cfg["precision"] == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    run = {"experiment": cfg.get("experiment", args.arm),
           "augmentation_marginals": augmentation_probabilities(cfg["strong_augment"]),
           "arm": args.arm, "gate_architecture": INDEPENDENT_GATE_VERSION if args.arm == "M1_gate" else None,
           "shared_initial_sha256": shared_initial_sha,
           "base_parameters": original_params, "extra_parameters": extra_params,
           "training_loss": "original segmentation cross-entropy; no auxiliary loss",
           "paired_seed_rule": "seed/epoch/sample_id/stream; no arm/rank/worker/index in augmentation seed",
           "config": cfg, "config_sha256": digest(cfg), "manifest_sha256": meta["manifest_sha256"],
           "protocol_sha256": digest(protocol), "code_sha256": code_identity(), "pretrained": init_report,
           "world_size": world, "per_gpu_batch": cfg["global_batch"] // world,
           "steps_per_epoch": dataset.steps, "planned_updates": cfg["epochs"] * dataset.steps,
           "benchmark_only": bool(args.benchmark_epochs), "torch": str(torch.__version__),
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(local),
           "backends": backends, "train_loader": loader_settings,
           "normalization": "SyncBatchNorm" if world > 1 else "BatchNorm2d",
           "evaluation": "float32 tensors; TF32 follows recorded backend flags; native-resolution single scale; no flip",
           "augmentation": {"geometry": "shared flip/scale/crop, then single-modality strong augmentation, then normalized zero padding", "strong": cfg["strong_augment"]},
           "note": "Same-recipe arms must match shared initial SHA and global input-plan SHA; different recipes have different plan SHA. B1_moddrop retains B1_rob sampling/geometry and dropout events; gate benefit remains unproven"}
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
    previous_skipped_updates = 0
    if args.resume:
        # 仅加载本脚本写出的训练状态；不对外部检查点启用任意 pickle。
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        previous = saved["run"]
        for key in ["arm", "gate_architecture", "shared_initial_sha256", "config_sha256", "manifest_sha256", "protocol_sha256", "code_sha256", "world_size", "benchmark_only"]:
            if previous.get(key) != run.get(key):
                raise ValueError(f"恢复条件改变: {key}")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch, update_count, best = saved["epoch"], saved["updates"], saved["best_val"]
        resume_rng = saved["rng_per_rank"][rank]
        previous_skipped_updates = saved["skipped_amp_updates"]
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "run.json", run)
        print(json.dumps({k:run[k] for k in ["experiment", "arm", "augmentation_marginals", "gate_architecture", "shared_initial_sha256", "extra_parameters", "world_size", "per_gpu_batch", "steps_per_epoch", "planned_updates", "benchmark_only", "backends", "train_loader"]}), flush=True)
    if world > 1:
        dist.barrier()
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=False) if world > 1 else model
    # rank-specific dropout RNG; augmentation uses independent, stateless sample seeds.
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed(seed + rank)
    if resume_rng:
        torch.set_rng_state(resume_rng["torch"])
        torch.cuda.set_rng_state(resume_rng["cuda"])
    total_steps = cfg["epochs"] * dataset.steps
    warmup = cfg["warmup_epochs"] * dataset.steps
    end_epoch = min(cfg["epochs"], args.benchmark_epochs) if args.benchmark_epochs else cfg["epochs"]
    timings, skipped_updates = [], previous_skipped_updates
    for epoch in range(start_epoch, end_epoch):
        dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        input_plan_sha = dataset.input_plan_sha256()
        if rank == 0:
            print(f"arm={args.arm} epoch={epoch+1} global_input_plan_sha256={input_plan_sha}", flush=True)
        wrapped.train()
        torch.cuda.reset_peak_memory_stats()
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        began = time.perf_counter()
        loss_sum = 0.0
        for step, (a, b, gt) in enumerate(loader):
            current = epoch * dataset.steps + step
            lr = cfg["lr"] * (current / max(1, warmup) if current < warmup else (1 - current / total_steps) ** cfg["lr_power"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            a, b, gt = a.to(device, non_blocking=True), b.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = wrapped(a, b, gt)
            finite = torch.isfinite(loss.detach()).to(torch.int32)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError("出现非有限 loss；停止并检查 AMP/数据，不继续保存坏状态")
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < old_scale
            skipped_updates += int(skipped)
            update_count += int(not skipped)
            loss_sum += float(loss.detach())
            if rank == 0 and (step % 25 == 0 or step + 1 == len(loader)):
                print(f"epoch={epoch+1}/{cfg['epochs']} step={step+1}/{len(loader)} loss={float(loss.detach()):.5f} lr={lr:.8g} skipped_amp={skipped_updates}", flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - began
        numbers = torch.tensor([elapsed, torch.cuda.max_memory_allocated() / 1024 ** 3,
                                torch.cuda.max_memory_reserved() / 1024 ** 3], device=device)
        if world > 1:
            dist.all_reduce(numbers, op=dist.ReduceOp.MAX)
        elapsed, peak, reserved = numbers.tolist()
        row = {"arm": args.arm, "global_input_plan_sha256": input_plan_sha, "epoch": epoch + 1, "seconds": elapsed, "seconds_per_step": elapsed / len(loader),
               "samples_per_second": len(dataset) / elapsed, "max_rank_peak_allocated_GiB": peak,
               "max_rank_peak_reserved_GiB": reserved, "rank0_mean_loss": loss_sum / len(loader),
               "updates": update_count, "skipped_amp_updates": skipped_updates}
        is_best = False
        should_val = cfg["dataset"] == "mfnet" and ((args.benchmark_epochs and epoch + 1 == end_epoch) or
                     (not args.benchmark_epochs and ((epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == end_epoch)))
        if should_val:
            vt = time.perf_counter()
            hist = validate(model, args.data, meta, protocol, "val", device, rank, world)
            row["validation_seconds"] = time.perf_counter() - vt
            row["validation"] = all_scores(hist, "mfnet")
            metric = row["validation"]["mIoU9"]["mIoU"]
            is_best = metric > best
            best = max(best, metric)
        timings.append(row)
        if rank == 0:
            with open(out / "epochs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)
        save_now = epoch + 1 == end_epoch or (epoch + 1) % cfg["eval_every"] == 0 or is_best
        if save_now:
            states = [None] * world
            if world > 1:
                dist.all_gather_object(states, rng_state())
            else:
                states[0] = rng_state()
            if rank == 0:
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                         "epoch": epoch + 1, "updates": update_count, "best_val": best, "run": run,
                         "skipped_amp_updates": skipped_updates,
                         "rng_per_rank": states}
                save_checkpoints(out, state, cfg, is_best=is_best,
                                 benchmark_only=bool(args.benchmark_epochs))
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
