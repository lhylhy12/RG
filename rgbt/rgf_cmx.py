"""Independent MiT-B2 streams, shared GN single head, regional gated fusion."""
import sys

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .model import PROJECT


class RegionalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Conv2d(512, 2, 3, padding=1)
        self.residual = nn.Conv2d(512, 256, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, rgb, thermal):
        pair = torch.cat((rgb, thermal), dim=1)
        weights = self.gate(pair).softmax(dim=1)
        return weights[:, :1] * rgb + weights[:, 1:] * thermal + self.residual(pair)


class RGF_CMX(nn.Module):
    """P-Clean or availability-aware B1 training; no FRM/FFM or BatchNorm."""
    def __init__(self, classes=9):
        super().__init__()
        sys.path.insert(0, str(PROJECT / 'vendor/cmx'))
        from models.encoders.dual_segformer import mit_b2
        from models.decoders.MLPDecoder import DecoderHead
        self.backbone = mit_b2()
        # Remove unused trainable modules, rather than leaving DDP-unused parameters.
        del self.backbone.FRMs
        del self.backbone.FFMs
        projection = lambda c: nn.Sequential(nn.Conv2d(c, 256, 1, bias=False),
                                             nn.GroupNorm(16, 256), nn.GELU())
        self.Proj_R = nn.ModuleList(projection(c) for c in (64, 128, 320, 512))
        self.Proj_T = nn.ModuleList(projection(c) for c in (64, 128, 320, 512))
        self.D_sep = DecoderHead(in_channels=[256]*4, num_classes=classes, embed_dim=256,
                                 norm_layer=lambda c: nn.GroupNorm(16, c))
        self.fusion = nn.ModuleList(RegionalFusion() for _ in range(4))
        self.D_fuse = DecoderHead(in_channels=[256]*4, num_classes=classes, embed_dim=512,
                                  norm_layer=lambda c: nn.GroupNorm(32, c))
        self.criterion = nn.CrossEntropyLoss(ignore_index=255)

    def encode(self, x, *, thermal=False):
        prefix = 'extra_' if thermal else ''
        projections = self.Proj_T if thermal else self.Proj_R
        outputs = []
        for stage in range(1, 5):
            tokens, h, w = getattr(self.backbone, f'{prefix}patch_embed{stage}')(x)
            for block in getattr(self.backbone, f'{prefix}block{stage}'):
                tokens = block(tokens, h, w)
            tokens = getattr(self.backbone, f'{prefix}norm{stage}')(tokens)
            x = tokens.reshape(tokens.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()
            outputs.append(projections[stage-1](x))
        return outputs

    @staticmethod
    def _upsample(logits, size):
        return F.interpolate(logits, size=size, mode='bilinear', align_corners=False)

    def _joint_logits(self, rgb, thermal):
        r, t = self.encode(rgb), self.encode(thermal, thermal=True)
        fused = [module(a, b) for module, a, b in zip(self.fusion, r, t)]
        # GN is per sample: batching the modalities does not mix their statistics.
        singles = [torch.cat((a, b), dim=0) for a, b in zip(r, t)]
        return (self._upsample(self.D_fuse(fused), rgb.shape[-2:]),
                self._upsample(self.D_sep(singles), rgb.shape[-2:]))

    def forward_all(self, rgb, thermal):
        fused, single = self._joint_logits(rgb, thermal)
        r, t = single.chunk(2, dim=0)
        return {'clean': fused, 'rgb_only': r, 'thermal_only': t}

    def forward_rgb_only(self, rgb):
        return self._upsample(self.D_sep(self.encode(rgb)), rgb.shape[-2:])

    def forward_thermal_only(self, thermal):
        return self._upsample(self.D_sep(self.encode(thermal, thermal=True)), thermal.shape[-2:])

    def forward_fused(self, rgb, thermal):
        r, t = self.encode(rgb), self.encode(thermal, thermal=True)
        features = [module(a, b) for module, a, b in zip(self.fusion, r, t)]
        return self._upsample(self.D_fuse(features), rgb.shape[-2:])

    @staticmethod
    def dead_mask(x):
        return x.float().std(dim=(-2, -1), correction=0).amax(dim=-1) < 1e-5

    def forward_auto(self, rgb, thermal):
        if rgb.ndim != 4 or rgb.shape != thermal.shape or not rgb.shape[0]:
            raise ValueError('Expected matching nonempty RGB/T NCHW inputs')
        rd, td = self.dead_mask(rgb), self.dead_mask(thermal)
        if (rd & td).any():
            raise ValueError('Both inputs are spatially constant/dead')
        output = None
        routes = ((~rd & ~td, self.forward_fused, (rgb, thermal)),
                  (~rd & td, self.forward_rgb_only, (rgb,)),
                  (rd & ~td, self.forward_thermal_only, (thermal,)))
        for mask, call, inputs in routes:
            if mask.all():
                return call(*inputs)
            if mask.any():
                index = mask.nonzero(as_tuple=True)[0]
                logits = call(*(x.index_select(0, index) for x in inputs))
                if output is None:
                    output = logits.new_empty((rgb.shape[0], *logits.shape[1:]))
                output = output.index_copy(0, index, logits)
        return output

    def _available_loss(self, rgb, thermal, target, availability):
        """B1: each head sees only available inputs; exact global pixel means."""
        ar, at = availability[:, 0].bool(), availability[:, 1].bool()
        both = ar & at
        pixels = (target != 255).sum(dim=(-2, -1))
        counts = torch.stack(((pixels * both).sum(), (pixels * ar).sum(), (pixels * at).sum()))
        world = 1
        if dist.is_available() and dist.is_initialized():
            world = dist.get_world_size()
            # One small collective, on every rank even when a local head is empty.
            dist.all_reduce(counts)
        ridx, tidx = ar.nonzero(as_tuple=True)[0], at.nonzero(as_tuple=True)[0]
        r = self.encode(rgb.index_select(0, ridx)) if ridx.numel() else None
        t = self.encode(thermal.index_select(0, tidx), thermal=True) if tidx.numel() else None
        streams = [features for features in (r, t) if features is not None]
        if not streams:
            raise ValueError('B1 batch cannot have both modalities missing for all samples')
        single_features = [torch.cat((r[s], t[s]), dim=0) for s in range(4)] if len(streams) == 2 else streams[0]
        single = self._upsample(self.D_sep(single_features), rgb.shape[-2:])
        indices = torch.cat((ridx, tidx))
        losses = F.cross_entropy(single, target.index_select(0, indices), ignore_index=255,
                                 reduction='none').sum(dim=(-2, -1))
        sum_r, sum_t = losses[:ridx.numel()].sum(), losses[ridx.numel():].sum()
        both_idx = both.nonzero(as_tuple=True)[0]
        if both_idx.numel():
            # Subset locations are ordered identically to both_idx in each stream.
            rpos = at.index_select(0, ridx).nonzero(as_tuple=True)[0]
            tpos = ar.index_select(0, tidx).nonzero(as_tuple=True)[0]
            fused = [module(a.index_select(0, rpos), b.index_select(0, tpos))
                     for module, a, b in zip(self.fusion, r, t)]
            logits = self._upsample(self.D_fuse(fused), rgb.shape[-2:])
            sum_f = F.cross_entropy(logits, target.index_select(0, both_idx),
                                    ignore_index=255, reduction='sum')
        else:
            sum_f = losses.sum() * 0
        # DDP averages parameter gradients: multiply local sums by world size.
        denominators = counts.clamp_min(1)
        return world * (sum_f / denominators[0] + .5 * sum_r / denominators[1] + .5 * sum_t / denominators[2])

    def forward(self, rgb, thermal, label=None, availability=None):
        if label is None:
            return self.forward_auto(rgb, thermal)
        if availability is not None:
            return self._available_loss(rgb, thermal, label.long(), availability)
        fused, single = self._joint_logits(rgb, thermal)
        target = label.long()
        # P-Clean has identical GT/valid pixels for R and T. One CE over 2B is
        # exactly 0.5*CE_R + 0.5*CE_T, with only one shared-decoder/CE invocation.
        return self.criterion(fused, target) + self.criterion(single, torch.cat((target, target), dim=0))
