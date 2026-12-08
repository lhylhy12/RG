"""E5: aligned pyramids, scale-controlled FFM residuals, one shared GN512 head."""
import sys

import torch
from torch import nn

from .b1_models import SparseB1Mixin, allow_empty_fusion
from .m4b_cmx import M4B_CMX
from .model import PROJECT


class HeMISAlignedB1(SparseB1Mixin, M4B_CMX):
    def __init__(self, classes=9):
        # Do not construct or retain the two independent MLP256 heads.
        nn.Module.__init__(self)
        sys.path.insert(0, str(PROJECT / 'vendor/cmx'))
        from models.encoders.dual_segformer import mit_b2
        from models.decoders.MLPDecoder import DecoderHead

        self.backbone = mit_b2()
        del self.backbone.FRMs
        channels = (64, 128, 320, 512)

        def projection(c):
            return nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.GroupNorm(16, c))

        self.Proj_R = nn.ModuleList(projection(c) for c in channels)
        self.Proj_T = nn.ModuleList(projection(c) for c in channels)
        self.residual_norm = nn.ModuleList(nn.GroupNorm(16, c, affine=False) for c in channels)
        self.beta = nn.Parameter(torch.full((4,), -2.2))
        self.D_shared = DecoderHead(in_channels=list(channels), num_classes=classes,
                                    embed_dim=512, norm_layer=lambda c: nn.GroupNorm(32, c))
        allow_empty_fusion(self)

    def encode(self, x, *, thermal=False):
        # Project the output pyramid, never the state passed to the next stage.
        raw = M4B_CMX.encode(self, x, thermal=thermal)
        projections = self.Proj_T if thermal else self.Proj_R
        return [project(value) for project, value in zip(projections, raw)]

    def fuse_features(self, r, t):
        outputs, anchor = [], None
        for level, (a, b, ffm, norm) in enumerate(zip(r, t, self.backbone.FFMs,
                                                    self.residual_norm)):
            # A zero-valued edge orders the backward SyncBN collectives across
            # independent stages. It changes neither features nor gradients.
            ffm_input = a if anchor is None else a + anchor
            residual = norm(ffm(ffm_input, b))
            outputs.append(.5 * (a + b) + self.beta[level].sigmoid() * residual)
            anchor = residual.sum() * 0.
        return outputs

    def decode_tasks(self, features):
        keys = list(features)
        sizes = [features[key][0].shape[0] for key in keys]
        # All supervised routes use one invocation of the very same GN head.
        # GN is per image. No state-specific normalization or parameters exist.
        combined = [torch.cat([features[key][stage] for key in keys], dim=0) for stage in range(4)]
        predictions = self.D_shared(combined).split(sizes, dim=0)
        return dict(zip(keys, predictions))

    def _fuse(self, r, t, size):
        return self._upsample(self.D_shared(self.fuse_features(r, t)), size)

    def forward_all(self, rgb, thermal):
        r, t = self.encode(rgb), self.encode(thermal, thermal=True)
        # Match the deployed route's decoder batch shape during evaluation.
        # A combined 3B cuDNN/TF32 call can otherwise introduce small numeric
        # differences despite per-sample GN. Training still batches tasks once.
        features = (self.fuse_features(r, t), r, t)
        return {name: self._upsample(self.D_shared(value), rgb.shape[-2:])
                for name, value in zip(('clean', 'rgb_only', 'thermal_only'), features)}

    def forward_rgb_only(self, rgb):
        return self._upsample(self.D_shared(self.encode(rgb)), rgb.shape[-2:])

    def forward_thermal_only(self, thermal):
        return self._upsample(self.D_shared(self.encode(thermal, thermal=True)), thermal.shape[-2:])
