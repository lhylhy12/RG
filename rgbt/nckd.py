"""Same-forward fused-to-single non-target KL for dense segmentation."""
import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


class NonTargetDistillation(nn.Module):
    """No parameters/buffers; all-valid-pixel denominator, detached clean teacher."""

    def __init__(self, *, temperature, confidence_threshold, foreground_weight,
                 background_weight, weight, warmup_start_epoch, warmup_end_epoch):
        super().__init__()
        settings = (temperature, confidence_threshold, foreground_weight,
                    background_weight, weight, warmup_start_epoch, warmup_end_epoch)
        if not all(math.isfinite(v) for v in settings):
            raise ValueError('NCKD settings must be finite')
        if temperature <= 0 or not 0 <= confidence_threshold <= 1:
            raise ValueError('NCKD needs temperature > 0 and confidence in [0,1]')
        if min(foreground_weight, background_weight, weight) < 0:
            raise ValueError('NCKD weights must be nonnegative')
        if not 0 <= warmup_start_epoch < warmup_end_epoch:
            raise ValueError('NCKD needs 0 <= warmup_start_epoch < warmup_end_epoch')
        self.temperature = float(temperature)
        self.confidence_threshold = float(confidence_threshold)
        self.foreground_weight = float(foreground_weight)
        self.background_weight = float(background_weight)
        self.weight = float(weight)
        self.warmup_start_epoch = float(warmup_start_epoch)
        self.warmup_end_epoch = float(warmup_end_epoch)

    def strength(self, progress):
        ramp = (progress - self.warmup_start_epoch) / (self.warmup_end_epoch - self.warmup_start_epoch)
        return self.weight * min(1.0, max(0.0, ramp))

    def forward(self, teacher, rgb_student, thermal_student, target):
        valid = target != 255
        local_valid = valid.sum()
        global_valid = local_valid.clone()
        world = 1
        if dist.is_available() and dist.is_initialized():
            world = dist.get_world_size()
            dist.all_reduce(global_valid)
        classes = teacher.shape[1]
        if classes < 2:
            raise ValueError('NCKD needs at least two classes')
        with torch.no_grad():
            # Correctness/confidence are measured at T=1, before excluding GT.
            confidence, prediction = teacher.detach().float().softmax(dim=1).max(dim=1)
            selected = valid & (prediction == target) & (confidence > self.confidence_threshold)
            labels = target[selected]
            keep = torch.arange(classes, device=target.device)[None, :] != labels[:, None]
            # Physically remove GT: no -inf * 0 KL, and exactly zero direct GT gradient.
            chosen = teacher.detach().float().permute(0, 2, 3, 1)[selected]
            teacher_log = F.log_softmax(chosen[keep].reshape(-1, classes - 1) / self.temperature, dim=1)
            weights = torch.where(labels != 0, self.foreground_weight, self.background_weight)
        branch_sums = []
        for student in (rgb_student, thermal_student):
            chosen = student.float().permute(0, 2, 3, 1)[selected]
            student_log = F.log_softmax(chosen[keep].reshape(-1, classes - 1) / self.temperature, dim=1)
            pixels = F.kl_div(student_log, teacher_log, log_target=True, reduction='none').sum(dim=1)
            # Empty selected sets give a differentiable zero; no subset denominator.
            branch_sums.append((pixels * weights).sum() * self.temperature ** 2)
        # DDP averages gradients, so local sums require world/global_valid scaling.
        loss = world * 0.5 * (branch_sums[0] + branch_sums[1]) / global_valid.clamp_min(1)
        return loss, selected.sum().detach(), local_valid.detach()
