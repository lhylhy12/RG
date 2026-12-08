"""Behavioral tests for freezing, matched random streams and gradient isolation."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from rgbt.m4b_staged import (StagedM4B, branch_modules, branch_state, global_ce,
                             apply_learning_rate, staged_parameter_groups,
                             frozen_reference, check_frozen, load_phase0_pair)


class ToyHead(nn.Sequential):
    def forward(self, value):
        return super().forward(value[-1] if isinstance(value, list) else value)


class ToyStaged(StagedM4B):
    def __init__(self, mode):
        nn.Module.__init__(self)
        self.backbone = nn.Module()
        for prefix in ('', 'extra_'):
            for stage in range(1, 5):
                self.backbone.add_module(f'{prefix}patch_embed{stage}', nn.Conv2d(3 if stage == 1 else 4, 4, 1))
                self.backbone.add_module(f'{prefix}block{stage}', nn.Sequential(nn.Dropout2d(0.2)))
                self.backbone.add_module(f'{prefix}norm{stage}', nn.GroupNorm(2, 4))
        self.backbone.FFMs = nn.ModuleList([nn.Sequential(nn.Conv2d(8, 4, 1), nn.BatchNorm2d(4)) for _ in range(4)])
        for name in ('D_R', 'D_T', 'D_fuse'):
            setattr(self, name, ToyHead(nn.Dropout2d(0.3), nn.Conv2d(4, 3, 1)))
        self.configure_mode(mode)

    def encode(self, x, thermal=False):
        prefix = 'extra_' if thermal else ''
        values = []
        for stage in range(1, 5):
            for name in ('patch_embed', 'block', 'norm'):
                x = getattr(self.backbone, f'{prefix}{name}{stage}')(x)
            values.append(x)
        return values

    def _fuse(self, r, t, size):
        features = [module(torch.cat((a, b), 1)) for module, a, b in zip(self.backbone.FFMs, r, t)]
        return self.D_fuse(sum(features))


class StagedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        self.a, self.b = torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)
        self.gt = torch.randint(0, 3, (2, 8, 8))

    def test_parent_train_keeps_frozen_branch_eval_without_freezing_ffm(self):
        model = ToyStaged('asym_freeze_r')
        model.eval().train()
        self.assertTrue(all(not m.training for m in branch_modules(model)))
        self.assertTrue(all(m.training for m in branch_modules(model, True)))
        self.assertTrue(model.backbone.FFMs.training)
        self.assertTrue(all(not p.requires_grad for m in branch_modules(model) for p in m.parameters()))

    def test_updates_obey_freeze_policies_and_parameters_do_not_drift(self):
        for mode in ('df_freeze', 'asym_freeze_r', 'sym_unfreeze', 'ce_continue', 'phase0_rgb', 'phase0_thermal'):
            with self.subTest(mode=mode):
                model = ToyStaged(mode).train()
                reference = frozen_reference(model)
                optimizer = torch.optim.AdamW(staged_parameter_groups(model, 0.01, 0.1), lr=0.01)
                before = {k: v.clone() for k, v in model.named_parameters()}
                loss = model(self.a, self.b, self.gt, rng_seed=12)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
                self.assertTrue(all(p.grad is not None for p in model.parameters() if p.requires_grad))
                optimizer.step()
                self.assertTrue(check_frozen(model, reference)['unchanged'])
                self.assertTrue(any(not torch.equal(p, before[k]) for k, p in model.named_parameters() if p.requires_grad))
                for k, p in model.named_parameters():
                    if not p.requires_grad:
                        self.assertTrue(torch.equal(p, before[k]), k)

    def test_branch_losses_match_when_other_branch_or_fusion_is_omitted(self):
        joint = ToyStaged('sym_unfreeze').train()
        control = ToyStaged('ce_continue').train()
        control.load_state_dict(joint.state_dict())
        joint(self.a, self.b, self.gt, rng_seed=42)
        control(self.a, self.b, self.gt, rng_seed=42)
        self.assertEqual(joint.loss_stats['rgb'], control.loss_stats['rgb'])
        self.assertEqual(joint.loss_stats['thermal'], control.loss_stats['thermal'])
        thermal = ToyStaged('phase0_thermal').train()
        thermal.load_state_dict(joint.state_dict())
        thermal(self.a, self.b, self.gt, rng_seed=42)
        self.assertEqual(joint.loss_stats['thermal'], thermal.loss_stats['thermal'])

    def test_detached_fusion_has_identical_branch_gradients_to_ce_control(self):
        control, coupled = ToyStaged('ce_continue'), ToyStaged('detached_fusion')
        coupled.load_state_dict(control.state_dict())
        control(self.a, self.b, self.gt, rng_seed=9).backward()
        coupled(self.a, self.b, self.gt, rng_seed=9).backward()
        actual = dict(coupled.named_parameters())
        for key, param in control.named_parameters():
            if param.requires_grad:
                torch.testing.assert_close(param.grad, actual[key].grad, rtol=0, atol=0)

    def test_lr_multiplier_survives_each_schedule_update(self):
        model = ToyStaged('sym_unfreeze')
        optimizer = torch.optim.AdamW(staged_parameter_groups(model, 0.01, 0.1), lr=0.01)
        for value in (0, 0.002, 0.0007):
            apply_learning_rate(optimizer, value)
            for group in optimizer.param_groups:
                self.assertAlmostEqual(group['lr'], value * (0.1 if group['group_name'] == 'encoder' else 1))

    def test_ignored_target_has_finite_differentiable_zero(self):
        logits = torch.randn(2, 3, 8, 8, requires_grad=True)
        loss = global_ce(logits, torch.full_like(self.gt, 255))
        self.assertEqual(float(loss), 0)
        loss.backward()
        self.assertEqual(float(logits.grad.abs().sum()), 0)

    def test_phase0_sources_must_be_matching_final_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            model = ToyStaged('sym_unfreeze')
            paths = [Path(folder) / name for name in ('r.pth', 't.pth')]
            for mode, path in zip(('phase0_rgb', 'phase0_thermal'), paths):
                saved = {'model': model.state_dict(), 'epoch': 200, 'run': {
                    'config': {'stage_mode': mode, 'seed': 12345, 'epochs': 200,
                               'checkpoint_selection': 'fixed_final'},
                    'checkpoint_selection': 'fixed_final',
                    'manifest_sha256': 'fixture', 'benchmark_only': False}}
                torch.save(saved, path)
            other = ToyStaged('df_freeze')
            load_phase0_pair(other, *paths, manifest_sha='fixture', seed=12345, epochs=200)
            for thermal in (False, True):
                for key, value in branch_state(model, thermal).items():
                    torch.testing.assert_close(value, other.state_dict()[key], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                load_phase0_pair(other, *paths, manifest_sha='fixture', seed=12345, epochs=199)
            saved['run']['config']['epochs'] = 400
            torch.save(saved, paths[1])
            with self.assertRaises(ValueError):
                load_phase0_pair(other, *paths, manifest_sha='fixture', seed=12345, epochs=200)
            saved['run']['config']['epochs'] = 200
            saved['run']['checkpoint_selection'] = 'val_best'
            torch.save(saved, paths[1])
            with self.assertRaises(ValueError):
                load_phase0_pair(other, *paths, manifest_sha='fixture', seed=12345, epochs=200)

    def test_half_logits_large_valid_count_retains_ce_and_gradients(self):
        logits = torch.zeros(1, 3, 257, 257, dtype=torch.float16, requires_grad=True)
        labels = torch.zeros(1, 257, 257, dtype=torch.long)
        loss = global_ce(logits, labels)
        self.assertAlmostEqual(float(loss), float(torch.tensor(3.0).log()), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)


if __name__ == '__main__':
    unittest.main()
