"""Three-condition native SS evaluation; reuse independent stream features."""
import numpy as np
import torch

from .cmx_official import load_official_pair, normalize_hwc, official_score
from .robustness import confusion


CONDITIONS = ('clean', 'rgb_only', 'thermal_only')
GROUPS = ('overall', 'day', 'night')


@torch.inference_mode()
def evaluate(model, root, meta, protocol, split, device, rank=0, world=1, limit=0):
    model.eval()
    hist = np.zeros((3, 3, 9, 9), dtype=np.int64)
    counts = np.zeros(3, dtype=np.int64)
    names = meta['splits'][split][:limit or None]
    for item in names[rank::world]:
        rgb, thermal, gt = load_official_pair(root, item)
        a, b = [torch.from_numpy(np.ascontiguousarray(normalize_hwc(x, protocol).transpose(2, 0, 1)[None], dtype=np.float32)).to(device)
                for x in (rgb, thermal)]
        # With eval normalization/dropout, each single logit is identical to routing only
        # that healthy input. Reuse one encoder pass per modality for all metrics.
        logits = model.forward_all(a, b)
        groups = (0, 1 if item.endswith('D') else 2)
        for gi in groups:
            counts[gi] += 1
        for ci, condition in enumerate(CONDITIONS):
            matrix = confusion(gt, logits[condition].argmax(1)[0].cpu().numpy(), 9)
            for gi in groups:
                hist[ci, gi] += matrix
    if world > 1:
        import torch.distributed as dist
        matrices = torch.as_tensor(hist, device=device)
        number = torch.as_tensor(counts, device=device)
        dist.all_reduce(matrices)
        dist.all_reduce(number)
        hist, counts = matrices.cpu().numpy(), number.cpu().numpy()
    scores = {c: {g: official_score(hist[ci, gi]) for gi, g in enumerate(GROUPS)}
              for ci, c in enumerate(CONDITIONS)}
    means = {}
    for group in GROUPS:
        values = [scores[c][group]['mIoU'] for c in CONDITIONS[1:]]
        means[group] = sum(values)/2 if all(v is not None for v in values) else None
    return {'conditions': scores, 'missing_only_mean': means,
            'group_sample_counts': dict(zip(GROUPS, counts.tolist()))}
