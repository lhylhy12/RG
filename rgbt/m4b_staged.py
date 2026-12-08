"""Independent single-modality CE and controlled M4-B stage-two coupling."""
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .m4b_cmx import M4B_CMX


MODES = ('phase0_rgb', 'phase0_thermal', 'ce_continue', 'df_freeze',
         'asym_freeze_r', 'sym_unfreeze', 'detached_fusion')


def encoder_modules(model, thermal=False):
    prefix = 'extra_' if thermal else ''
    return [getattr(model.backbone, f'{prefix}{name}{stage}')
            for stage in range(1, 5) for name in ('patch_embed', 'block', 'norm')]


def branch_modules(model, thermal=False):
    return encoder_modules(model, thermal) + [model.D_T if thermal else model.D_R]


def branch_key(key, thermal=False):
    prefix = 'extra_' if thermal else ''
    return key.startswith(('D_T.' if thermal else 'D_R.',) + tuple(
        f'backbone.{prefix}{name}' for name in ('patch_embed', 'block', 'norm')))


def branch_state(model, thermal=False):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if branch_key(k, thermal)}


def global_ce(logits, labels):
    """Global valid-pixel mean, including ranks with no valid labels."""
    numerator = F.cross_entropy(logits.float(), labels.long(), ignore_index=255, reduction='sum')
    count = (labels != 255).sum().to(torch.float32)
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    if world > 1:
        dist.all_reduce(count)
    return numerator * world / count.clamp_min(1)


@contextmanager
def branch_rng(tensor, seed):
    """Separate streams keep branch randomness matched when fusion is omitted."""
    devices = [tensor.device.index] if tensor.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(int(seed))
        if tensor.is_cuda:
            torch.cuda.default_generators[tensor.device.index].manual_seed(int(seed))
        yield


class StagedM4B(M4B_CMX):
    def __init__(self, mode, classes=9):
        super().__init__(classes)
        self.configure_mode(mode)

    def configure_mode(self, mode):
        if mode not in MODES:
            raise ValueError(f'Unknown staged M4-B mode: {mode}')
        self.mode = mode
        self.train_rgb = mode in ('phase0_rgb', 'ce_continue', 'sym_unfreeze', 'detached_fusion')
        self.train_thermal = mode in ('phase0_thermal', 'ce_continue', 'asym_freeze_r',
                                      'sym_unfreeze', 'detached_fusion')
        self.train_fusion = mode in ('df_freeze', 'asym_freeze_r', 'sym_unfreeze', 'detached_fusion')
        for param in self.parameters():
            param.requires_grad_(False)
        for modules, active in ((branch_modules(self), self.train_rgb),
                                (branch_modules(self, True), self.train_thermal),
                                ([self.backbone.FFMs, self.D_fuse], self.train_fusion)):
            for module in modules:
                module.requires_grad_(active)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if mode and hasattr(self, 'mode'):
            for modules, active in ((branch_modules(self), self.train_rgb),
                                    (branch_modules(self, True), self.train_thermal),
                                    ([self.backbone.FFMs, self.D_fuse], self.train_fusion)):
                if not active:
                    for module in modules:
                        module.eval()
        return self

    def forward(self, rgb, thermal, label=None, rng_seed=0):
        if label is None:
            return super().forward(rgb, thermal)
        features, single, losses = {}, {}, {}
        for name, x, is_thermal, active in (
                ('rgb', rgb, False, self.train_rgb),
                ('thermal', thermal, True, self.train_thermal)):
            if self.mode == ('phase0_rgb' if is_thermal else 'phase0_thermal'):
                continue
            with branch_rng(x, rng_seed + (100003 if is_thermal else 0)):
                with nullcontext() if active else torch.no_grad():
                    values = self.encode(x, thermal=is_thermal)
                    features[name] = values
                    if active:
                        head = self.D_T if is_thermal else self.D_R
                        single[name] = self._upsample(head(values), label.shape[-2:])
            if active:
                losses[name] = global_ce(single[name], label)
        if self.train_fusion:
            r, t = features['rgb'], features['thermal']
            if self.mode == 'detached_fusion':
                r, t = [v.detach() for v in r], [v.detach() for v in t]
            with branch_rng(rgb, rng_seed + 200003):
                logits = self._fuse(r, t, label.shape[-2:])
            losses['fusion'] = global_ce(logits, label)
        weight = 1.0 if self.mode.startswith('phase0_') else 0.5
        loss = sum(value * (1.0 if name == 'fusion' else weight)
                   for name, value in losses.items())
        self.loss_stats = {name: float(value.detach()) for name, value in losses.items()}
        return loss


def staged_parameter_groups(model, weight_decay, encoder_lr_multiplier):
    from .model import parameter_groups
    enc_ids = {id(p) for thermal in (False, True) for module in encoder_modules(model, thermal)
               for p in module.parameters()}
    groups = []
    for group in parameter_groups(model, weight_decay):
        for is_encoder in (True, False):
            params = [p for p in group['params'] if (id(p) in enc_ids) == is_encoder]
            if params:
                groups.append({'params': params, 'weight_decay': group['weight_decay'],
                               'lr_multiplier': encoder_lr_multiplier if is_encoder else 1.0,
                               'group_name': 'encoder' if is_encoder else 'head_or_fusion'})
    return groups


def apply_learning_rate(optimizer, base_lr):
    for group in optimizer.param_groups:
        group['lr'] = base_lr * group['lr_multiplier']


def load_phase0_pair(model, rgb_path, thermal_path, *, manifest_sha, seed, epochs,
                    allow_benchmark=False):
    reports = {}
    for is_thermal, path in ((False, rgb_path), (True, thermal_path)):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        run = saved['run']
        expected = 'phase0_thermal' if is_thermal else 'phase0_rgb'
        if (run['config']['stage_mode'] != expected or saved['epoch'] != epochs
                or run['config'].get('epochs') != epochs
                or run.get('checkpoint_selection') != 'fixed_final'
                or run['config'].get('checkpoint_selection') != 'fixed_final'
                or (run['benchmark_only'] and not allow_benchmark) or run['manifest_sha256'] != manifest_sha
                or run['config']['seed'] != seed):
            raise ValueError(f'Phase-0 source is not the matching final checkpoint: {path}')
        source = {k.removeprefix('module.'): v for k, v in saved['model'].items()
                  if branch_key(k.removeprefix('module.'), is_thermal)}
        target = model.state_dict()
        required = {k for k in target if branch_key(k, is_thermal)}
        if set(source) != required:
            raise ValueError(f'Incomplete Phase-0 branch: {path}')
        target.update(source)
        model.load_state_dict(target, strict=True)
        reports[expected] = {'checkpoint': str(path), 'epoch': saved['epoch'],
                             'tensors_loaded': len(source)}
    return reports


def frozen_reference(model):
    result = {}
    for thermal, active in ((False, model.train_rgb), (True, model.train_thermal)):
        if not active and not model.mode.startswith('phase0_'):
            result.update(branch_state(model, thermal))
    return result


def check_frozen(model, reference):
    actual = model.state_dict()
    changed = [key for key, value in reference.items()
               if not torch.equal(actual[key].detach().cpu(), value)]
    if changed:
        raise RuntimeError(f'Frozen branch changed: {changed[:5]}')
    return {'checked_tensors': len(reference), 'unchanged': True}
