"""B1 sample states and one unit of supervised CE weight per sample."""
import torch
from torch.nn import functional as F


CLEAN, RGB_MISSING, THERMAL_MISSING, RGB_DEGRADED, THERMAL_DEGRADED = range(5)
STATE_NAMES = ('clean', 'thermal_only', 'rgb_only', 'rgb_degraded', 'thermal_degraded')
# Columns: fusion, RGB, Thermal. A damaged stream has no direct single-head CE.
TASK_WEIGHTS = ((.5, .25, .25), (0., 0., 1.), (0., 1., 0.),
                (.5, 0., .5), (.5, .5, 0.))


def task_weights(states):
    if states.ndim != 1 or ((states < 0) | (states >= len(TASK_WEIGHTS))).any():
        raise ValueError('Expected one explicit B1 state (0..4) per sample')
    return torch.tensor(TASK_WEIGHTS, device=states.device)[states.long()]


def per_sample_ce(logits, targets):
    """Mean over each image's valid pixels; an all-ignore image contributes zero."""
    values = F.cross_entropy(logits, targets.long(), ignore_index=255, reduction='none')
    counts = (targets != 255).flatten(1).sum(1)
    return values.flatten(1).sum(1) / counts.clamp_min(1)


def weighted_task_sum(logits, targets, weights):
    if logits.shape[0] == 0:
        # Preserve the empty SyncBN graph: other ranks may have paired samples.
        return logits.sum() * 0.
    return (per_sample_ce(logits, targets) * weights).sum()
