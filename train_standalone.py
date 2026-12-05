"""独立单模态参照：全train选Clean-val；嵌套OOF固定末轮、不读val/目标折。"""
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
from rgbt.standalone import (Standalone, load_pretrained, ReferenceDataset, load_plan, partition,
                             evaluate_reference, local_code_sha)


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
    parser.add_argument("--modality", choices=["rgb", "thermal"], required=True)
    parser.add_argument("--fold", type=int, choices=[0,1,2])
    parser.add_argument("--split-plan")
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
    if (cfg['dataset'],cfg['classes'],cfg['seed'],cfg['epochs']) != ('mfnet',9,42,500) or 'strong_augment' in cfg:
        raise ValueError('独立参照固定MFNet/9类/seed42/500轮/Clean配置')
    protocol = read_json(Path(__file__).parent / "protocols/robust_v1.json")
    if args.fold is not None and not args.split_plan:
        raise ValueError('OOF必须给嵌套划分计划')
    plan = load_plan(args.split_plan,meta) if args.fold is not None else None
    names, validation_names, calibration_names = partition(meta,plan,args.fold)
    if args.verify_data:
        for item in names + validation_names:
            for folder in [('RGB' if args.modality=='rgb' else 'Thermal'),'Label']:
                path=Path(args.data)/folder/(item+'.png')
                if sha256(path)!=meta['samples'][item]['sha256'][folder]:raise ValueError('文件SHA不符: '+str(path))
    actual_sha=sha256(args.pretrained)
    if actual_sha != cfg['pretrained_sha256']: raise ValueError('ImageNet权重SHA不符')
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
    dataset = ReferenceDataset(args.data, cfg, protocol, names, args.modality)
    sampler = EpochTaggedSampler(DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=False))
    loader_settings = train_loader_options(cfg)
    loader_generator = torch.Generator().manual_seed(seed + rank)
    loader = DataLoader(dataset, batch_size=cfg["global_batch"] // world, sampler=sampler,
                        generator=loader_generator, **loader_settings)
    model=Standalone(sync_bn=world>1)
    init_report=load_pretrained(model,args.pretrained)
    initial_sha=model_state_sha(model)
    model.to(device)
    optimizer=torch.optim.AdamW(parameter_groups(model,cfg['weight_decay']),lr=cfg['lr'],betas=(.9,.999))
    amp=cfg['precision']=='fp16'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    run={'reference_type':'standalone_mit_b2_v1','role':'oof' if args.fold is not None else 'standalone',
         'modality':args.modality,'fold':args.fold,'split_plan_sha256':plan['payload_sha256'] if plan else None,
         'trained_ids':names,'training_ids_sha256':digest(names),'calibration_ids':calibration_names,
         'selection':'fixed final500; inner_cal unused during training' if plan else 'best clean external val',
         'initial_state_sha256':initial_sha,'encoder_pretrained':init_report,'config':cfg,'config_sha256':digest(cfg),
         'manifest_sha256':meta['manifest_sha256'],'protocol_sha256':digest(protocol),
         'code_sha256':local_code_sha(),'vendor_code_sha256':code_identity(),
         'world_size':world,'per_gpu_batch':cfg['global_batch']//world,'steps_per_epoch':dataset.steps,
         'planned_updates':cfg['epochs']*dataset.steps,'benchmark_only':bool(args.benchmark_epochs),
         'backends':backends,'train_loader':loader_settings,'torch':str(torch.__version__),
         'architecture':'single original primary MiT-B2 + same MLPDecoder512; no FRM/FFM/extra encoder',
         'geometry':'B1 paired seed/epoch/sample_id geometry; no modality/dropout/corruption input augment'}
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
        for key in ["reference_type","role","modality","fold","split_plan_sha256","training_ids_sha256","initial_state_sha256","config_sha256","manifest_sha256","protocol_sha256","code_sha256","vendor_code_sha256","world_size","benchmark_only"]:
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
        print(json.dumps({k:run[k] for k in ['role','modality','fold','initial_state_sha256','world_size','per_gpu_batch','steps_per_epoch','planned_updates','backends']},ensure_ascii=False),flush=True)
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
        if rank == 0:
            print(f"modality={args.modality} fold={args.fold} epoch={epoch+1}",flush=True)
        wrapped.train()
        torch.cuda.reset_peak_memory_stats()
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        began = time.perf_counter()
        loss_sum = 0.0
        for step, (a, gt) in enumerate(loader):
            current = epoch * dataset.steps + step
            lr = cfg["lr"] * (current / max(1, warmup) if current < warmup else (1 - current / total_steps) ** cfg["lr_power"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            a, gt = a.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = wrapped(a, gt)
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
        row = {"modality": args.modality, "fold": args.fold, "epoch": epoch + 1, "seconds": elapsed, "seconds_per_step": elapsed / len(loader),
               "samples_per_second": len(dataset) / elapsed, "max_rank_peak_allocated_GiB": peak,
               "max_rank_peak_reserved_GiB": reserved, "rank0_mean_loss": loss_sum / len(loader),
               "updates": update_count, "skipped_amp_updates": skipped_updates}
        is_best = False
        should_val = bool(validation_names) and ((args.benchmark_epochs and epoch + 1 == end_epoch) or
                     (not args.benchmark_epochs and ((epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == end_epoch)))
        if should_val:
            vt = time.perf_counter()
            metrics = evaluate_reference(model,args.data,validation_names,args.modality,protocol,device,rank,world)
            row["validation_seconds"] = time.perf_counter() - vt
            row["validation"] = {"mIoU9":metrics}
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
                save_checkpoints(out,state,dict(cfg,best_checkpoint='best_clean_val.pth',final_checkpoint='last_ep500.pth'),
                                 is_best=is_best,benchmark_only=bool(args.benchmark_epochs))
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
