"""Arm2 H0 uniform B0 logit KD; no OOF r, no AuxHeads, train/val only."""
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
from rgbt.logit_kd import KDTrainDataset, missing_pixel_count, uniform_kd, check_ddp_gradient
from train_b1 import atomic_save, save_checkpoints, rng_state, configure_backends
from tools.standalone_oof import checked_teacher
import subprocess
import sys


def training_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--eval-output", help="formal 500 epochs: automatically evaluate best/last and baseline val18")
    parser.add_argument("--data", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--benchmark-epochs", type=int, default=0)
    parser.add_argument("--precision", choices=["fp16", "fp32"])
    parser.add_argument("--workers", type=int)
    parser.add_argument("--verify-data", action="store_true")
    args = parser.parse_args()
    args.arm="Arm2_H0_KD"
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
    if cfg.get("experiment")!="B1_moddrop" or (cfg["epochs"],cfg["seed"],cfg["global_batch"])!=(500,42,8):
        raise ValueError("Arm2 requires original B1_moddrop seed42/500ep/globalBS8 config")
    teacher_raw=checked_teacher(args.teacher,"B0",meta,protocol)
    baseline_raw=checked_teacher(args.baseline_checkpoint,"B1_moddrop",meta,protocol)
    if baseline_raw["run"]["config"] != cfg:raise ValueError("config differs from completed B1_moddrop")
    if baseline_raw["run"]["world_size"]!=world:raise ValueError("use same DDP world size as original Moddrop baseline")
    baseline_initial_sha=baseline_raw["run"]["shared_initial_sha256"];del baseline_raw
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
    gradient_check=check_ddp_gradient(device)
    if rank==0:print("KD_GRADIENT_PREFLIGHT",json.dumps(gradient_check),flush=True)
    dataset = KDTrainDataset(args.data, cfg, protocol)
    sampler = EpochTaggedSampler(DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=False))
    loader_settings = train_loader_options(cfg)
    loader_generator = torch.Generator().manual_seed(seed + rank)
    loader = DataLoader(dataset, batch_size=cfg["global_batch"] // world, sampler=sampler,
                        generator=loader_generator, **loader_settings)
    model = build_model(cfg["classes"], sync_bn=world > 1)
    init_report = load_imagenet(model, args.pretrained)
    shared_initial_sha = model_state_sha(model)
    original_params = sum(p.numel() for p in model.parameters())
    extra_params=0
    if shared_initial_sha!=baseline_initial_sha:raise ValueError("student initialization differs from B1_moddrop")
    model.to(device)
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg["weight_decay"]), lr=cfg["lr"], betas=(0.9, 0.999))
    # Create teacher after student initialization, with RNG state preserved.
    with torch.random.fork_rng(devices=[local]):
        teacher=build_model(cfg["classes"])
    teacher.load_state_dict(teacher_raw['model'],strict=True);del teacher_raw
    teacher.to(device).eval()
    for parameter in teacher.parameters():parameter.requires_grad_(False)
    teacher_before=model_state_sha(teacher)
    amp = cfg["precision"] == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    run = {"experiment": "Arm2_H0_KD",
           "augmentation_marginals": augmentation_probabilities(cfg["strong_augment"]),
           "arm": args.arm, "gate_architecture": None,
           "shared_initial_sha256": shared_initial_sha,
           "base_parameters": original_params, "extra_parameters": extra_params,
           "training_loss": "original rank-local CE mean + uniform missing-pixel global KL; tau=2 lambda=1; no AuxHeads/r",
           "teacher_sha256":sha256(args.teacher),"baseline_checkpoint_sha256":sha256(args.baseline_checkpoint),
           "teacher_initial_state_sha256":teacher_before,"gradient_preflight":gradient_check,
           "kd":{"tau":2.,"lambda":1.,"eligible":"missing samples, all GT0..8 including background; ignore255 excluded","DDP":"world_size * local_KL_sum / global_missing_valid_pixels"},
           "CE_reduction":"UNCHANGED B1_moddrop: rank-local valid mean, DDP mean; not arbitrary unequal-count global pixel mean",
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
           "note": "Only Arm2 H0; OOF r/PGPD arms disabled. Initial SHA must match B1_moddrop; no AuxHeads. best selection retains original backend/val protocol."}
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
        for key in ["arm", "gate_architecture", "shared_initial_sha256", "config_sha256", "manifest_sha256", "protocol_sha256", "code_sha256", "world_size", "benchmark_only", "teacher_sha256", "baseline_checkpoint_sha256"]:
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
        ce_sum=kd_sum=0.
        regime_counts=torch.zeros(3,device=device,dtype=torch.long)
        for step, (a, b, gt, ac, bc, regime) in enumerate(loader):
            current = epoch * dataset.steps + step
            lr = cfg["lr"] * (current / max(1, warmup) if current < warmup else (1 - current / total_steps) ** cfg["lr_power"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            a, b, gt = a.to(device, non_blocking=True), b.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            regime=regime.to(device,non_blocking=True)
            regime_counts+=torch.bincount(regime,minlength=3)
            n=missing_pixel_count(gt,regime)
            teacher_logits=None
            if int(n)>0:
                # Forward only local missing examples; never update teacher BN/Dropout/RNG.
                selected=regime!=0
                with torch.no_grad(),torch.autocast("cuda",enabled=False):
                    if selected.any():
                        teacher_logits=torch.zeros((a.shape[0],9,*gt.shape[-2:]),device=device)
                        teacher_logits[selected]=teacher(ac[selected.cpu()].to(device,non_blocking=True),bc[selected.cpu()].to(device,non_blocking=True)).float()
                    else:teacher_logits=torch.zeros((a.shape[0],9,*gt.shape[-2:]),device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits=wrapped(a,b)
                ce=torch.nn.functional.cross_entropy(logits,gt,ignore_index=255)
            with torch.autocast("cuda",enabled=False):
                kd=uniform_kd(logits,teacher_logits,gt,regime,n)
                loss=ce+kd
            ce_sum+=float(ce.detach());kd_sum+=float(kd.detach())
            if epoch==0:
                terms=torch.stack((ce.detach().float(),kd.detach().float()))
                if world>1:dist.all_reduce(terms);terms/=world
                if rank==0 and (step%25==0 or step+1==len(loader)):
                    print(f"LOSS_TERMS epoch=1 step={step+1} L_CE={terms[0].item():.6f} L_KD={terms[1].item():.6f} global_missing_pixels={int(n)}",flush=True)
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
        losses=torch.tensor([ce_sum,kd_sum,loss_sum],device=device,dtype=torch.float64)
        if world>1:
            dist.all_reduce(losses);losses/=world;dist.all_reduce(regime_counts)
        row = {"mean_CE":float(losses[0]/len(loader)),"mean_KD":float(losses[1]/len(loader)),
               "global_regime_counts_clean_rgb_only_thermal_only":regime_counts.tolist(),"arm": args.arm, "global_input_plan_sha256": input_plan_sha, "epoch": epoch + 1, "seconds": elapsed, "seconds_per_step": elapsed / len(loader),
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
    if model_state_sha(teacher)!=teacher_before or any(m.training for m in teacher.modules()) or any(p.requires_grad for p in teacher.parameters()):
        raise RuntimeError("frozen teacher changed state/mode")
    if rank==0:write_json(out/"teacher_state_audit.json",{"before":teacher_before,"after":model_state_sha(teacher),"parameter_updates":0,"BN_updates":0})
    if rank == 0:
        stable = timings[1:] or timings
        mean_seconds = sum(r["seconds"] for r in stable) / len(stable) if stable else None
        write_json(out / "timing_summary.json", {"epochs_measured": len(timings), "exclude_first_epoch_when_possible": True,
                   "steady_epoch_seconds": mean_seconds, "projected_training_hours_without_validation_checkpoint_io":
                   mean_seconds * cfg["epochs"] / 3600 if mean_seconds else None,
                   "benchmark_only": bool(args.benchmark_epochs), "records": timings,
                   "note": "训练时间包含加载/反传/同步；验证与存盘另计。三轮测速只是本机实测外推，不能跨设备套用。"})
        print("TRAIN_COMPLETE", flush=True)
    if world > 1:
        dist.destroy_process_group()
    if rank==0 and not args.benchmark_epochs:
        if not (out/"last_ep500.pth").exists():raise RuntimeError("formal last500 missing")
        command=[sys.executable,str(Path(__file__).parent/"tools/evaluate_logit_kd.py"),"val18",
                 "--data",args.data,"--arm2-root",str(out),"--moddrop-checkpoint",args.baseline_checkpoint,
                 "--output",str(args.eval_output or out/"val18_comparison"),"--device","cuda:0"]
        return command
    return None


def main():
    command=training_main()
    # All training locals (including checkpoint state and optimizer CUDA tensors) are
    # out of scope before the evaluation child starts on the same GPU.
    import gc
    gc.collect();torch.cuda.empty_cache()
    if command:
        subprocess.run(command,check=True)
        print("COMPLETE: Arm2 training + best/last/baseline MFNet val18",flush=True)


if __name__ == "__main__":
    main()
