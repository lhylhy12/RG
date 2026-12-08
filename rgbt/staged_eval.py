"""Evaluate only trained branches of a fixed staged checkpoint."""
import numpy as np
import torch

from .cmx_official import load_official_pair, normalize_hwc, official_score
from .robustness import confusion


@torch.inference_mode()
def evaluate_staged(model, root, meta, protocol, split, device, limit=0):
    model.eval()
    if model.mode.startswith('phase0_'):
        conditions = ('thermal_only',) if model.mode == 'phase0_thermal' else ('rgb_only',)
    elif model.mode == 'ce_continue':
        conditions = ('rgb_only', 'thermal_only')
    else:
        conditions = ('clean', 'rgb_only', 'thermal_only')
    groups = ('overall', 'day', 'night')
    hist = {c: {g: np.zeros((9, 9), dtype=np.int64) for g in groups} for c in conditions}
    counts = dict.fromkeys(groups, 0)
    for item in meta['splits'][split][:limit or None]:
        rgb, thermal, target = load_official_pair(root, item)
        inputs = [torch.from_numpy(np.ascontiguousarray(
            normalize_hwc(x, protocol).transpose(2, 0, 1)[None], dtype=np.float32)).to(device)
                  for x in (rgb, thermal)]
        r = model.encode(inputs[0]) if 'rgb_only' in conditions else None
        t = model.encode(inputs[1], thermal=True) if 'thermal_only' in conditions else None
        logits = {}
        if r is not None:
            logits['rgb_only'] = model._upsample(model.D_R(r), target.shape)
        if t is not None:
            logits['thermal_only'] = model._upsample(model.D_T(t), target.shape)
        if 'clean' in conditions:
            logits['clean'] = model._fuse(r, t, target.shape)
        sample_groups = ('overall', 'day' if item.endswith('D') else 'night')
        for g in sample_groups:
            counts[g] += 1
        for c, logit in logits.items():
            matrix = confusion(target, logit.argmax(1)[0].cpu().numpy(), 9)
            for g in sample_groups:
                hist[c][g] += matrix
    scores = {c: {g: official_score(hist[c][g]) for g in groups} for c in conditions}
    result = {'conditions': scores, 'group_sample_counts': counts}
    if 'rgb_only' in conditions and 'thermal_only' in conditions:
        result['missing_only_mean'] = {}
        for g in groups:
            values = [scores[c][g]['mIoU'] for c in ('rgb_only', 'thermal_only')]
            result['missing_only_mean'][g] = sum(values) / 2 if all(v is not None for v in values) else None
    return result
