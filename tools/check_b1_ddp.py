"""Real CUDA/DDP checks: empty fusion rank, all-missing step and changing routes."""
import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from rgbt.b1_models import build_b1_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='m4b_b1')
    p.add_argument('--full-size', action='store_true', help='Also test worst-case full clean batch4 per GPU')
    p.add_argument('--trace-bn', action='store_true')
    args = p.parse_args()
    rank = int(os.environ['RANK'])
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=timedelta(seconds=90))
    torch.manual_seed(41)
    torch.set_num_threads(1)
    model = build_b1_model(args.model, sync_bn=True).cuda(local)
    wrapped = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True,
                                      bucket_cap_mb=512 if args.model == 'hemis_aligned_b1' else 25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    bn = [m for m in model.modules() if isinstance(m, nn.SyncBatchNorm)]
    if args.trace_bn:
        def trace_output(name):
            def forward_hook(module, inputs, output):
                if output.requires_grad:
                    output.register_hook(lambda grad: print(json.dumps({
                        'rank': rank, 'bn_backward': name,
                        'shape': None if grad is None else list(grad.shape)}), flush=True))
            return forward_hook
        for module_name, module in model.named_modules():
            if isinstance(module, nn.SyncBatchNorm):
                module.register_forward_hook(trace_output(module_name))
    cases = [('empty_rgb_rank', [1, 1] if rank == 0 else [0, 4]),
             ('all_missing', [1, 1] if rank == 0 else [2, 2]),
             ('empty_thermal_rank', [3, 0] if rank == 0 else [2, 2]),
             ('all_ignore', [0, 3] if rank == 0 else [4, 0]),
             ('mixed', [0, 2] if rank == 0 else [1, 3])]
    if args.full_size:
        cases.insert(0, ('full_clean', [0, 0, 0, 0]))
    checks = []
    for name, states in cases:
        print(json.dumps({'rank': rank, 'case': name, 'stage': 'starting'}), flush=True)
        wrapped.train()
        h, w = (480, 640) if name == 'full_clean' else (96, 128)
        a = torch.randn(len(states), 3, h, w, device=local)
        b = torch.randn_like(a)
        states = torch.tensor(states, device=local)
        a[states == 1] = 0
        b[states == 2] = 0
        target = torch.randint(0, 9, (len(states), h, w), device=local)
        target[0, :45] = 255
        if name == 'all_ignore':
            target[:] = 255
        counts = [m.num_batches_tracked.item() for m in bn]
        calls = []
        hooks = [model.backbone.patch_embed1.register_forward_pre_hook(lambda m, x: calls.append(('rgb', len(x[0])))),
                 model.backbone.extra_patch_embed1.register_forward_pre_hook(lambda m, x: calls.append(('thermal', len(x[0]))))]
        optimizer.zero_grad(set_to_none=True)
        loss = wrapped(a, b, target, states=states)
        print(json.dumps({'rank': rank, 'case': name, 'stage': 'forward_complete'}), flush=True)
        loss.backward()
        print(json.dumps({'rank': rank, 'case': name, 'stage': 'backward_complete'}), flush=True)
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if name == 'all_ignore':
            assert loss.item() == 0
        optimizer.step()
        for h in hooks:
            h.remove()
        expected = []
        if (states != 1).any():
            expected.append(('rgb', int((states != 1).sum())))
        if (states != 2).any():
            expected.append(('thermal', int((states != 2).sum())))
        assert calls == expected, (calls, expected)
        for m, before in zip(bn, counts):
            assert m.num_batches_tracked.item() == before + (name != 'all_missing')
            tensor = torch.cat((m.running_mean, m.running_var))
            copies = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
            dist.all_gather(copies, tensor)
            assert all(torch.equal(copies[0], x) for x in copies)
        checks.append({'case': name, 'rank': rank, 'loss': loss.item(), 'encoder_calls': calls,
                       'bn_count': len(bn), 'bn_consistent': True,
                       'max_peak_allocated_GiB': torch.cuda.max_memory_allocated() / 1024**3})
    model.eval()
    with torch.inference_mode():
        all_logits = model.forward_all(a, b)
        torch.testing.assert_close(all_logits['rgb_only'], model.forward_rgb_only(a))
        torch.testing.assert_close(all_logits['thermal_only'], model.forward_thermal_only(b))
        torch.testing.assert_close(all_logits['clean'], model.forward_fused(a, b))
    print(json.dumps({'model': args.model, 'checks': checks, 'evaluation_routes_match': True}), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
