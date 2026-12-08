"""Fixed-final B1 experiments: sample-normalized CE and explicit sparse routing."""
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

from rgbt.b1_models import build_b1_model
from rgbt.b1_objective import STATE_NAMES, TASK_WEIGHTS
from rgbt.b1_sample_data import SampleB1Dataset, set_b1_epoch
from rgbt.common import digest, read_json, sha256, write_json
from rgbt.data import EpochTaggedSampler, train_loader_options, verify_files
from rgbt.launch import validate_startup
from rgbt.model import load_imagenet, parameter_groups
from rgbt.rgf_eval import evaluate
from rgbt.runtime import code_identity, model_state_sha


ROOT = Path(__file__).resolve().parent


def atomic_save(path, state):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def configure_backends(cfg):
    torch.backends.cudnn.benchmark = cfg['cudnn_benchmark']
    torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = cfg['allow_tf32']
    torch.backends.cudnn.allow_tf32 = cfg['allow_tf32']


def rng_state(loader_generator):
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(),
            'python': random.getstate(), 'loader': loader_generator.get_state()}


def source_identity():
    return digest({'runtime': code_identity(), 'tools': {
        name: sha256(ROOT / 'tools' / name)
        for name in ('eval_b1_fixed.py', 'run_b1_job.py')}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('config', 'data', 'pretrained', 'output'):
        p.add_argument('--' + arg, required=True)
    p.add_argument('--resume')
    p.add_argument('--verify-data', action='store_true')
    p.add_argument('--max-steps-per-epoch', type=int, default=0, help='Smoke only; never a formal checkpoint')
    p.add_argument('--stop-after-epoch', type=int, default=0)
    args = p.parse_args()
    rank, world, local = (int(os.environ.get(k, d)) for k, d in
                           [('RANK', 0), ('WORLD_SIZE', 1), ('LOCAL_RANK', 0)])
    cfg, meta = validate_startup(args.config, args.data, args.pretrained, world_size=world,
                                 local_rank=local, device_count=torch.cuda.device_count(),
                                 local_world_size=int(os.environ.get('LOCAL_WORLD_SIZE', world)))
    if cfg['precision'] != 'fp32' or cfg['checkpoint_selection'] != 'fixed_final':
        raise ValueError('These experiments require FP32 and fixed-final selection')
    if args.max_steps_per_epoch < 0 or args.stop_after_epoch < 0:
        raise ValueError('Smoke/stop limits must be nonnegative')
    if cfg.get('alignment_loss_weight', 0) != 0 or cfg.get('nckd') is not None:
        raise ValueError('Main experiments have no alignment or KD loss')
    if args.verify_data:
        verify_files(args.data, meta, ['train', 'val'])
    if sha256(args.pretrained) != cfg['pretrained_sha256']:
        raise ValueError('Pretrained weight SHA256 mismatch')
    protocol = read_json(ROOT / 'protocols/robust_v1.json')
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group('nccl')
    device = torch.device('cuda', local)
    seed = cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    configure_backends(cfg)
    dataset = SampleB1Dataset(args.data, cfg, protocol)
    sampler = EpochTaggedSampler(DistributedSampler(dataset, num_replicas=world,
                                                     rank=rank, shuffle=True, seed=0))
    generator = torch.Generator().manual_seed(seed + rank)
    loader_settings = train_loader_options(cfg)
    loader = DataLoader(dataset, batch_size=cfg['global_batch'] // world, sampler=sampler,
                        generator=generator, **loader_settings)
    steps = min(dataset.steps, args.max_steps_per_epoch or dataset.steps)
    model = build_b1_model(cfg['model'], cfg['classes'], sync_bn=world > 1)
    pretrained_report = load_imagenet(model, args.pretrained)
    initial_sha = model_state_sha(model)
    model.to(device)
    # Sparse shared-head ranks can make small DDP buckets ready before peers
    # finish SyncBN backward. A single parameter bucket prevents that overlap.
    ddp_bucket_mb = 512 if cfg['model'] == 'hemis_aligned_b1' else 25
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg['weight_decay']),
                                  lr=cfg['lr'], betas=(.9, .999))
    run = {'experiment': cfg['protocol'], 'config': cfg, 'config_sha256': digest(cfg),
           'model': cfg['model'], 'world_size': world, 'per_gpu_batch': cfg['global_batch'] // world,
           'steps_per_epoch': steps, 'planned_updates': cfg['epochs'] * steps,
           'code_sha256': source_identity(), 'manifest_sha256': meta['manifest_sha256'],
           'protocol_sha256': digest(protocol), 'pretrained': pretrained_report,
           'initial_state_sha256': initial_sha,
           'parameters': sum(p.numel() for p in model.parameters()),
           'batchnorm_count': sum(isinstance(m, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm)) for m in model.modules()),
           'torch': str(torch.__version__), 'cuda': torch.version.cuda,
           'gpu': torch.cuda.get_device_name(local), 'train_loader': loader_settings,
           'data_root': str(Path(args.data).resolve()),
           'split_sample_counts': {s: len(meta['splits'][s]) for s in ('train', 'val', 'test')},
           'selection': 'fixed final epoch; intermediate val is monitoring only; test after final only',
           'loss': 'per-image valid-pixel CE, state weights sum to 1, global sample mean',
           'state_names': STATE_NAMES, 'task_weights_F_R_T': TASK_WEIGHTS,
           'lr_timing': 'set before optimizer step; same LR for encoders and heads; warmup + poly',
           'normalization': 'SyncBN for existing fusion BN; single/shared heads as specified by model',
           'backends': {'precision': 'fp32', 'allow_tf32': cfg['allow_tf32'],
                        'cudnn_benchmark': cfg['cudnn_benchmark']},
           'smoke_only': bool(args.max_steps_per_epoch),
           'sparse_bn': 'zero real rows on locally empty fusion ranks; no dummy/zero missing images',
           'extra_losses': None}
    run['ddp_bucket_cap_mb'] = ddp_bucket_mb
    out = Path(args.output).resolve()
    problem = [str(out) + ': already has run.json; use --resume' if rank == 0 and
               (out / 'run.json').exists() and not args.resume else None]
    if world > 1:
        dist.broadcast_object_list(problem, src=0)
    if problem[0]:
        raise ValueError(problem[0])
    epoch0, updates, resumed_rng = 0, 0, None
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        for key in ('config_sha256', 'code_sha256', 'manifest_sha256', 'protocol_sha256',
                    'world_size', 'initial_state_sha256', 'smoke_only', 'steps_per_epoch'):
            if saved['run'].get(key) != run.get(key):
                raise ValueError('Resume condition changed: ' + key)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        epoch0, updates = saved['epoch'], saved['updates']
        resumed_rng = saved['rng_per_rank'][rank]
        del saved
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / 'run.json', run)
        print(json.dumps({k: run[k] for k in ('model', 'parameters', 'batchnorm_count',
                    'world_size', 'per_gpu_batch', 'steps_per_epoch', 'planned_updates',
                    'initial_state_sha256', 'smoke_only')}), flush=True)
    if world > 1:
        dist.barrier()
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True,
                                      bucket_cap_mb=ddp_bucket_mb) if world > 1 else model
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed(seed + rank)
    if resumed_rng:
        torch.set_rng_state(resumed_rng['torch'])
        torch.cuda.set_rng_state(resumed_rng['cuda'])
        random.setstate(resumed_rng['python'])
        generator.set_state(resumed_rng['loader'])
    end = min(cfg['epochs'], args.stop_after_epoch or cfg['epochs'])
    total, warmup = cfg['epochs'] * steps, cfg['warmup_epochs'] * steps
    for epoch in range(epoch0, end):
        set_b1_epoch(dataset, sampler, epoch)
        plan = dataset.input_plan(epoch + 1)
        wrapped.train()
        torch.cuda.reset_peak_memory_stats()
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        began, local_sum = time.perf_counter(), 0.
        events = torch.zeros(5, device=device, dtype=torch.int64)
        for step, batch in enumerate(loader):
            if step >= steps:
                break
            current = epoch * steps + step
            lr = cfg['lr'] * (current / max(1, warmup) if current < warmup else
                              (1 - current / total) ** cfg['lr_power'])
            for group in optimizer.param_groups:
                group['lr'] = lr
            a, b, target, states = (x.to(device, non_blocking=True) for x in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = wrapped(a, b, target, states=states)
            finite = torch.isfinite(loss.detach()).to(torch.int32)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError('Nonfinite B1 loss')
            loss.backward()
            optimizer.step()
            updates += 1
            local_sum += float(loss.detach())
            events += torch.bincount(states, minlength=5)
            if rank == 0 and (step % 25 == 0 or step + 1 == steps):
                print(f"epoch={epoch+1}/{cfg['epochs']} step={step+1}/{steps} loss={float(loss.detach()):.6f} lr={lr:.8g}", flush=True)
        torch.cuda.synchronize()
        perf = torch.tensor([time.perf_counter() - began,
                             torch.cuda.max_memory_allocated() / 1024**3,
                             torch.cuda.max_memory_reserved() / 1024**3], device=device)
        mean_loss = torch.tensor(local_sum / steps, device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(perf, op=dist.ReduceOp.MAX)
            dist.all_reduce(mean_loss)
            dist.all_reduce(events)
        if not args.max_steps_per_epoch and events.tolist() != plan['counts']:
            raise RuntimeError('Worker B1 states do not match the main-process input plan')
        row = {'epoch': epoch + 1, 'updates': updates, 'mean_loss': mean_loss.item() / world,
               'seconds': perf[0].item(), 'seconds_per_step': perf[0].item() / steps,
               'max_rank_peak_allocated_GiB': perf[1].item(),
               'max_rank_peak_reserved_GiB': perf[2].item(), 'lr': lr,
               'states': dict(zip(STATE_NAMES, events.tolist())), 'input_plan': plan,
               'skipped_amp_updates': 0}
        # Training never reads test images. No intermediate checkpoint selection.
        if not args.max_steps_per_epoch and ((epoch + 1) % cfg['eval_every'] == 0 or epoch + 1 == cfg['epochs']):
            began_val = time.perf_counter()
            row['validation'] = evaluate(model, args.data, meta, protocol, 'val', device, rank, world)
            row['validation_seconds'] = time.perf_counter() - began_val
        if rank == 0:
            with (out / 'epochs.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(json.dumps(row, ensure_ascii=False), flush=True)
        if (epoch + 1) % cfg['save_every'] == 0 or epoch + 1 == end:
            rngs = [None] * world
            if world > 1:
                dist.all_gather_object(rngs, rng_state(generator))
            else:
                rngs[0] = rng_state(generator)
            if rank == 0:
                atomic_save(out / 'last.pth', {'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(), 'epoch': epoch + 1,
                    'updates': updates, 'run': run, 'rng_per_rank': rngs})
            if world > 1:
                dist.barrier()
    if rank == 0:
        write_json(out / 'training_status.json', {'epoch': end, 'updates': updates,
                   'complete': end == cfg['epochs'], 'smoke_only': bool(args.max_steps_per_epoch)})
        print('COMPLETE' if end == cfg['epochs'] else 'STOPPED_AT_REQUESTED_EPOCH', flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
