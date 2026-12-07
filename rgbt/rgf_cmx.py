"""Independent MiT-B2 streams, shared GN single head, regional gated fusion."""
import sys

import torch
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
    """P-Clean joint training; no CMX FRM/FFM and no BatchNorm anywhere."""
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

    def forward(self, rgb, thermal, label=None):
        if label is None:
            return self.forward_auto(rgb, thermal)
        fused, single = self._joint_logits(rgb, thermal)
        target = label.long()
        # P-Clean has identical GT/valid pixels for R and T. One CE over 2B is
        # exactly 0.5*CE_R + 0.5*CE_T, with only one shared-decoder/CE invocation.
        return self.criterion(fused, target) + self.criterion(single, torch.cat((target, target), dim=0))
