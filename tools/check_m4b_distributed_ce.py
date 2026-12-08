"""Compare two-rank valid-pixel CE gradients against a combined-batch reference."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from rgbt.m4b_staged import global_ce


def main():
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl')
    if dist.get_world_size() != 2:
        raise ValueError('This check requires exactly two ranks')
    rank = dist.get_rank()
    device = torch.device('cuda', local)
    torch.manual_seed(19)
    model = nn.Conv2d(2, 3, 1).to(device)
    reference = nn.Conv2d(2, 3, 1).to(device)
    reference.load_state_dict(model.state_dict())
    wrapped = DistributedDataParallel(model, device_ids=[local])
    inputs = torch.randn(4, 2, 4, 4, device=device)
    original_labels = torch.randint(0, 3, (4, 4, 4), device=device)
    for case in ('unequal_counts', 'empty_rank', 'all_ignored'):
        labels = original_labels.clone()
        labels[0, :3] = 255
        if case in ('empty_rank', 'all_ignored'):
            labels[2:] = 255
        if case == 'all_ignored':
            labels[:] = 255
        wrapped.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        batch = slice(rank * 2, (rank + 1) * 2)
        loss = global_ce(wrapped(inputs[batch]), labels[batch])
        loss.backward()
        expected = global_ce(reference(inputs), labels)  # all_reduce sees same full batch twice
        # global_ce's world factor cancels the duplicated reference count.
        expected.backward()
        for actual, wanted in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, wanted.grad, rtol=2e-5, atol=2e-6)
        dist.all_reduce(loss)
        torch.testing.assert_close(loss / 2, expected.detach(), rtol=2e-5, atol=2e-6)
        if rank == 0:
            print(f'PASS {case}: distributed loss and gradients match combined batch', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
