"""Fixed-final-checkpoint M4-B training; original E2E entry remains separate."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from rgbt.common import digest, read_json, write_json
from rgbt.data import TrainDataset, EpochTaggedSampler, train_loader_options
from rgbt.launch import validate_startup
from rgbt.model import load_imagenet
from rgbt.m4b_staged import (StagedM4B, apply_learning_rate, staged_parameter_groups,
                             load_phase0_pair, frozen_reference, check_frozen)
from rgbt.runtime import code_identity
from train_baseline import atomic_save, configure_backends, rng_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'data', 'pretrained', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--rgb-source')
    parser.add_argument('--thermal-source')
    parser.add_argument('--resume')
    parser.add_argument('--benchmark-epochs', type=int, default=0)
    parser.add_argument('--max-steps', type=int, default=0,
                        help='Smoke/benchmark only; must be combined with --benchmark-epochs')
    args = parser.parse_args()
    if args.max_steps and not args.benchmark_epochs:
        parser.error('--max-steps is only allowed in benchmark mode')
    rank, world, local = (int(os.environ.get(k, d)) for k, d in
                          (('RANK', 0), ('WORLD_SIZE', 1), ('LOCAL_RANK', 0)))
    cfg, meta = validate_startup(args.config, args.data, args.pretrained, world_size=world,
                                 local_rank=local, device_count=torch.cuda.device_count(),
                                 local_world_size=int(os.environ.get('LOCAL_WORLD_SIZE', world)))
    if cfg['model'] != 'm4b_cmx' or cfg.get('checkpoint_selection') != 'fixed_final':
        raise ValueError('Staged entry requires M4-B and fixed_final selection')
    if any(k in cfg for k in ('nckd', 'strong_augment', 'missing_augment')):
        raise ValueError('Core staged comparison is pure CE/P-Clean')
    phase0 = cfg['stage_mode'].startswith('phase0_')
    if not phase0 and (not args.rgb_source or not args.thermal_source):
        parser.error('Stage two requires both matching Phase-0 final checkpoints')
    if cfg['epochs'] < 1 or not 0 <= cfg['warmup_epochs'] < cfg['epochs']:
        raise ValueError('Invalid epoch/warmup budget')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl')
    seed = cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    backends = configure_backends(cfg)
    protocol = read_json(Path(__file__).parent / 'protocols/robust_v1.json')
    dataset = TrainDataset(args.data, cfg, protocol)
    sampler = EpochTaggedSampler(DistributedSampler(dataset, num_replicas=world, rank=rank,
                                                    shuffle=True))
    loader = DataLoader(dataset, batch_size=cfg['global_batch'] // world, sampler=sampler,
                        generator=torch.Generator().manual_seed(seed + rank),
                        **train_loader_options(cfg))
    model = StagedM4B(cfg['stage_mode'], cfg['classes'])
    init_report = load_imagenet(model, args.pretrained)
    if cfg.get('pretrained_sha256') != init_report['sha256']:
        raise ValueError('ImageNet weights differ from experiment configuration')
    source_report = {} if phase0 else load_phase0_pair(
        model, args.rgb_source, args.thermal_source, manifest_sha=meta['manifest_sha256'],
        seed=seed, epochs=cfg['phase0_epochs'], allow_benchmark=bool(args.benchmark_epochs))
    if world > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.to(device)
    groups = staged_parameter_groups(model, cfg['weight_decay'], cfg['encoder_lr_multiplier'])
    optimizer = torch.optim.AdamW(groups, lr=cfg['lr'], betas=(0.9, 0.999))
    apply_learning_rate(optimizer, cfg['lr'])
    amp = cfg['precision'] == 'fp16'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    run = {'config': cfg, 'config_sha256': digest(cfg), 'manifest_sha256': meta['manifest_sha256'],
           'protocol_sha256': digest(protocol), 'code_sha256': code_identity(),
           'model': 'm4b_cmx', 'world_size': world, 'per_gpu_batch': cfg['global_batch'] // world,
           'data_root': str(Path(args.data).resolve()),
           'split_sample_counts': {s: len(meta['splits'][s]) for s in ('train', 'val', 'test')},
           'steps_per_epoch': dataset.steps, 'planned_updates': cfg['epochs'] * dataset.steps,
           'benchmark_only': bool(args.benchmark_epochs), 'benchmark_max_steps': args.max_steps,
           'pretrained': init_report, 'phase0_sources': source_report,
           'checkpoint_selection': 'fixed_final', 'backends': backends,
           'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
           'lr_timing': 'before optimizer step; multiplier applied on every update',
           'loss_normalization': 'globally valid GT pixels; phase0 CE=1; stage2 single CE=0.5; fused CE=1',
           'branch_rng': 'per-update independent RGB/T/fusion streams, matched across arms',
           'encoder_regularization': 'unchanged vendor DropPath, including existing RGB/T stage2 difference',
           'augmentation_epoch_offset': cfg.get('augmentation_epoch_offset', 0),
           'evaluation': 'No test image access during training; fixed final evaluated separately'}
    out = Path(args.output)
    problem = [str(out) + ': output already has run.json; use --resume or a new directory'
               if rank == 0 and (out / 'run.json').exists() and not args.resume else None]
    if world > 1:
        dist.broadcast_object_list(problem, src=0)
    if problem[0]:
        raise ValueError(problem[0])
    start_epoch, updates, resume_rng = 0, 0, None
    reference = frozen_reference(model)
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        for key in ('config_sha256', 'manifest_sha256', 'protocol_sha256', 'code_sha256',
                    'world_size', 'benchmark_only', 'benchmark_max_steps', 'phase0_sources'):
            if saved['run'][key] != run[key]:
                raise ValueError(f'Resume conditions changed: {key}')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        start_epoch, updates = saved['epoch'], saved['updates']
        resume_rng = saved['rng_per_rank'][rank]
    check_frozen(model, reference)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / 'run.json', run)
        print(json.dumps({k: run[k] for k in ('config', 'world_size', 'steps_per_epoch',
                         'planned_updates', 'trainable_parameters')}), flush=True)
    if world > 1:
        dist.barrier()
    wrapped = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=True) if world > 1 else model
    if resume_rng:
        torch.set_rng_state(resume_rng['torch'])
        torch.cuda.set_rng_state(resume_rng['cuda'])
    end = min(cfg['epochs'], args.benchmark_epochs) if args.benchmark_epochs else cfg['epochs']
    timings = []
    for epoch in range(start_epoch, end):
        aug_epoch = cfg.get('augmentation_epoch_offset', 0) + epoch
        dataset.set_epoch(aug_epoch)
        sampler.set_epoch(aug_epoch)
        wrapped.train()
        torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        began, count = time.perf_counter(), 0
        totals = torch.zeros(4, dtype=torch.float64, device=device)
        for step, (a, b, target) in enumerate(loader):
            current = epoch * dataset.steps + step
            total = cfg['epochs'] * dataset.steps
            warmup = cfg['warmup_epochs'] * dataset.steps
            lr = cfg['lr'] * (current / max(1, warmup) if current < warmup
                               else (1 - current / total) ** cfg['lr_power'])
            apply_learning_rate(optimizer, lr)
            a, b, target = (v.to(device, non_blocking=True) for v in (a, b, target))
            optimizer.zero_grad(set_to_none=True)
            rng_seed = seed + (aug_epoch * dataset.steps + step) * 1000003 + rank * 10007
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                loss = wrapped(a, b, target, rng_seed=rng_seed)
            finite = torch.isfinite(loss.detach()).to(torch.int32)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError('Nonfinite staged loss')
            scaler.scale(loss).backward()
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += int(scaler.get_scale() >= previous_scale)
            totals += torch.tensor([float(loss.detach()), *[model.loss_stats.get(k, 0.0)
                                   for k in ('fusion', 'rgb', 'thermal')]], device=device)
            count += 1
            if rank == 0 and (step % 25 == 0 or step + 1 == len(loader)):
                print(f'epoch={epoch+1}/{cfg["epochs"]} step={step+1}/{len(loader)} '
                      f'loss={float(loss.detach()):.5f} lr_groups={[g["lr"] for g in optimizer.param_groups]}', flush=True)
            if args.max_steps and count >= args.max_steps:
                break
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - began
        metrics = torch.tensor([elapsed, torch.cuda.max_memory_allocated(device) / 1024**3], device=device)
        if world > 1:
            dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
            dist.all_reduce(totals)
        row = {'epoch': epoch + 1, 'augmentation_epoch': aug_epoch, 'steps': count,
               'updates': updates, 'seconds': float(metrics[0]),
               'seconds_per_step': float(metrics[0]) / count, 'peak_allocated_GiB': float(metrics[1]),
               'losses': dict(zip(('total', 'fusion', 'rgb', 'thermal'),
                                  (totals / (world * count)).tolist()))}
        timings.append(row)
        if rank == 0:
            with (out / 'epochs.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
        if (epoch + 1) % cfg['save_every'] == 0 or epoch + 1 == end:
            states = [None] * world
            if world > 1:
                dist.all_gather_object(states, rng_state())
            else:
                states[0] = rng_state()
            frozen = check_frozen(model, reference)
            if rank == 0:
                state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                         'scaler': scaler.state_dict(), 'epoch': epoch + 1, 'updates': updates,
                         'run': run, 'rng_per_rank': states, 'frozen_check': frozen}
                atomic_save(out / 'last.pth', state)
            if world > 1:
                dist.barrier()
    if rank == 0:
        write_json(out / 'timing_summary.json', {'benchmark_only': bool(args.benchmark_epochs),
                   'records': timings, 'completed_epochs': end,
                   'final_checkpoint': str(out / 'last.pth')})
        print('COMPLETE', flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
