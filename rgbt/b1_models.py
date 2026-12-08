"""Sparse B1 training for M4-B; no missing images enter encoders or fusion BN."""
from types import MethodType

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .b1_objective import (RGB_MISSING, THERMAL_MISSING, task_weights,
                           weighted_task_sum)
from .m4b_cmx import M4B_CMX


def empty_safe_attention(self, x1, x2):
    """Upstream CMX math with explicit token count, also defined for B=0."""
    batch, tokens, channels = x1.shape
    q1 = x1.reshape(batch, tokens, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3).contiguous()
    q2 = x2.reshape(batch, tokens, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3).contiguous()
    k1, v1 = self.kv1(x1).reshape(batch, tokens, 2, self.num_heads, channels // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
    k2, v2 = self.kv2(x2).reshape(batch, tokens, 2, self.num_heads, channels // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
    ctx1 = ((k1.transpose(-2, -1) @ v1) * self.scale).softmax(dim=-2)
    ctx2 = ((k2.transpose(-2, -1) @ v2) * self.scale).softmax(dim=-2)
    return ((q1 @ ctx2).permute(0, 2, 1, 3).reshape(batch, tokens, channels).contiguous(),
            (q2 @ ctx1).permute(0, 2, 1, 3).reshape(batch, tokens, channels).contiguous())


def allow_empty_fusion(model):
    for ffm in model.backbone.FFMs:
        ffm.cross.cross_attn.forward = MethodType(empty_safe_attention, ffm.cross.cross_attn)


def decode_allow_empty(head, features):
    if features[0].shape[0]:
        return head(features)
    # Upstream decoder uses reshape(0, -1, H, W), which is ambiguous. All layers
    # still execute on zero rows so SyncBN collectives match the nonempty ranks.
    embedded = []
    for level in (4, 3, 2, 1):
        feature = features[level - 1]
        linear = getattr(head, f'linear_c{level}')
        z = linear(feature).permute(0, 2, 1).reshape(0, linear.proj.out_features,
                                                   *feature.shape[-2:])
        embedded.append(F.interpolate(z, size=features[0].shape[-2:], mode='bilinear',
                                      align_corners=head.align_corners))
    return head.linear_pred(head.dropout(head.linear_fuse(torch.cat(embedded, dim=1))))


class SparseB1Mixin:
    """Shared routing/objective for E2 and E5; architectural decoding is overridable."""

    def fuse_features(self, r, t):
        return [module(a, b) for module, a, b in zip(self.backbone.FFMs, r, t)]

    def decode_tasks(self, features):
        heads = (self.D_fuse, self.D_R, self.D_T)
        return {key: decode_allow_empty(heads[key], value) for key, value in features.items()}

    def b1_loss(self, rgb, thermal, target, states):
        weights = task_weights(states)
        if rgb.shape != thermal.shape or len(states) != len(rgb) or len(target) != len(rgb):
            raise ValueError('B1 inputs, labels and explicit states must match')
        # All ranks agree whether fusion exists anywhere, including an entirely
        # missing local batch. Empty rows carry no observations into SyncBN.
        count = torch.tensor([len(rgb), int((weights[:, 0] > 0).sum())],
                             device=rgb.device, dtype=torch.int64)
        world = 1
        if dist.is_available() and dist.is_initialized():
            world = dist.get_world_size()
            dist.all_reduce(count)
        ridx = (states != RGB_MISSING).nonzero(as_tuple=True)[0]
        tidx = (states != THERMAL_MISSING).nonzero(as_tuple=True)[0]
        r = self.encode(rgb.index_select(0, ridx)) if len(ridx) else None
        t = self.encode(thermal.index_select(0, tidx), thermal=True) if len(tidx) else None
        task_features, task_indices = {}, {}
        for key, encoded, present in ((1, r, ridx), (2, t, tidx)):
            keep = (weights[present, key] > 0).nonzero(as_tuple=True)[0]
            if len(keep):
                task_features[key] = [x.index_select(0, keep) for x in encoded]
                task_indices[key] = present[keep]
        paired = (weights[:, 0] > 0).nonzero(as_tuple=True)[0]
        if count[1].item():
            if len(paired):
                rpos = torch.searchsorted(ridx, paired)
                tpos = torch.searchsorted(tidx, paired)
                rf = [x.index_select(0, rpos) for x in r]
                tf = [x.index_select(0, tpos) for x in t]
            else:
                reference = r if r is not None else t
                rf = [x.new_empty((0, *x.shape[1:])) for x in reference]
                tf = [x.new_empty((0, *x.shape[1:])) for x in reference]
            # Clean and degraded paired rows enter each FFM exactly once.
            task_features = {0: self.fuse_features(rf, tf), **task_features}
            task_indices[0] = paired
        logits = self.decode_tasks(task_features)
        loss = rgb.new_zeros(())
        for key, value in logits.items():
            indices = task_indices[key]
            value = self._upsample(value, target.shape[-2:])
            loss = loss + weighted_task_sum(value, target[indices], weights[indices, key])
        # DDP averages gradients. No head-specific or event-specific denominator.
        return loss * world / count[0]

    def forward(self, rgb, thermal, label=None, states=None):
        if label is None:
            return self.forward_auto(rgb, thermal)
        if states is None:
            raise ValueError('B1 training requires explicit sample states')
        return self.b1_loss(rgb, thermal, label.long(), states)


class M4BB1(SparseB1Mixin, M4B_CMX):
    def __init__(self, classes=9):
        super().__init__(classes)
        allow_empty_fusion(self)


def build_b1_model(kind, classes=9, sync_bn=False):
    if kind == 'm4b_b1':
        model = M4BB1(classes)
    elif kind == 'hemis_aligned_b1':
        from .hemis_aligned_b1 import HeMISAlignedB1
        model = HeMISAlignedB1(classes)
    else:
        raise ValueError(f'Unknown B1 model: {kind}')
    return nn.SyncBatchNorm.convert_sync_batchnorm(model) if sync_bn else model
