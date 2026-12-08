"""Independent MiT-B2 pyramids, separate single heads, parallel original FFM."""
import sys

import torch
from torch import nn
from torch.nn import functional as F

from .model import PROJECT


class M4B_CMX(nn.Module):
    """P-Clean three-task training; fusion never writes back into either encoder."""

    def __init__(self, classes=9, nckd=None):
        super().__init__()
        sys.path.insert(0, str(PROJECT / 'vendor/cmx'))
        from models.encoders.dual_segformer import mit_b2
        from models.decoders.MLPDecoder import DecoderHead

        self.backbone = mit_b2()
        del self.backbone.FRMs
        channels = [64, 128, 320, 512]
        # Keep the upstream FFMs, including their BN. Only the single heads use GN.
        self.D_R = DecoderHead(in_channels=channels, num_classes=classes, embed_dim=256,
                               norm_layer=lambda c: nn.GroupNorm(16, c))
        self.D_T = DecoderHead(in_channels=channels, num_classes=classes, embed_dim=256,
                               norm_layer=lambda c: nn.GroupNorm(16, c))
        self.D_fuse = DecoderHead(in_channels=channels, num_classes=classes, embed_dim=512)
        self.criterion = nn.CrossEntropyLoss(ignore_index=255)
        self.nckd = None
        if nckd is not None:
            from .nckd import NonTargetDistillation
            self.nckd = NonTargetDistillation(**nckd)

    def encode(self, x, *, thermal=False):
        prefix = 'extra_' if thermal else ''
        outputs = []
        for stage in range(1, 5):
            tokens, h, w = getattr(self.backbone, f'{prefix}patch_embed{stage}')(x)
            for block in getattr(self.backbone, f'{prefix}block{stage}'):
                tokens = block(tokens, h, w)
            tokens = getattr(self.backbone, f'{prefix}norm{stage}')(tokens)
            x = tokens.reshape(tokens.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()
            outputs.append(x)
        return outputs

    @staticmethod
    def _upsample(logits, size):
        return F.interpolate(logits, size=size, mode='bilinear', align_corners=False)

    def _fuse(self, r, t, size):
        fused = [module(a, b) for module, a, b in zip(self.backbone.FFMs, r, t)]
        return self._upsample(self.D_fuse(fused), size)

    def forward_all(self, rgb, thermal):
        r, t = self.encode(rgb), self.encode(thermal, thermal=True)
        size = rgb.shape[-2:]
        return {'clean': self._fuse(r, t, size),
                'rgb_only': self._upsample(self.D_R(r), size),
                'thermal_only': self._upsample(self.D_T(t), size)}

    def forward_fused(self, rgb, thermal):
        return self._fuse(self.encode(rgb), self.encode(thermal, thermal=True), rgb.shape[-2:])

    def forward_rgb_only(self, rgb):
        return self._upsample(self.D_R(self.encode(rgb)), rgb.shape[-2:])

    def forward_thermal_only(self, thermal):
        return self._upsample(self.D_T(self.encode(thermal, thermal=True)), thermal.shape[-2:])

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

    def forward(self, rgb, thermal, label=None, progress=0.0):
        if label is None:
            return self.forward_auto(rgb, thermal)
        logits = self.forward_all(rgb, thermal)
        target = label.long()
        ce_f = self.criterion(logits['clean'], target)
        ce_r = self.criterion(logits['rgb_only'], target)
        ce_t = self.criterion(logits['thermal_only'], target)
        loss = ce_f + 0.5 * ce_r + 0.5 * ce_t
        if self.nckd is not None:
            alpha = self.nckd.strength(progress)
            if alpha > 0:
                kd, selected, valid = self.nckd(logits['clean'], logits['rgb_only'],
                                                 logits['thermal_only'], target)
            else:
                kd = loss.new_zeros(())
                selected, valid = target.new_zeros(()), (target != 255).sum()
            weighted_kd = alpha * kd
            # Detached per-step statistics only; never enter checkpoints/state_dict.
            self.loss_stats = torch.stack((ce_f.detach(), ce_r.detach(), ce_t.detach(),
                                           kd.detach(), loss.new_tensor(alpha), weighted_kd.detach(),
                                           selected.to(loss.dtype), valid.to(loss.dtype)))
            loss = loss + weighted_kd
        return loss
