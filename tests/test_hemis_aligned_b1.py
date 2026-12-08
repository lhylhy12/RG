"""E5 architecture and shared-decoder behavior; losses/routing reuse E2 tests."""
import unittest

import torch
from torch import nn

from rgbt.b1_models import build_b1_model


class HeMISArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        cls.model = build_b1_model('hemis_aligned_b1').eval()

    def test_exact_architecture_and_projection_budget(self):
        model = self.model
        self.assertFalse(hasattr(model, 'D_R'))
        self.assertFalse(hasattr(model, 'D_T'))
        self.assertFalse(hasattr(model, 'D_fuse'))
        self.assertFalse(hasattr(model.backbone, 'FRMs'))
        self.assertEqual(len(model.backbone.FFMs), 4)
        self.assertEqual(sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()), 8)
        self.assertTrue(all(not isinstance(m, nn.BatchNorm2d) for m in model.D_shared.modules()))
        self.assertEqual(model.D_shared.linear_c1.proj.out_features, 512)
        projections = sum(p.numel() for module in (model.Proj_R, model.Proj_T) for p in module.parameters())
        self.assertEqual(projections, 774144)
        for norm in model.residual_norm:
            self.assertFalse(norm.affine)
            self.assertEqual(list(norm.parameters()), [])
        torch.testing.assert_close(model.beta, torch.full((4,), -2.2), rtol=0, atol=0)
        self.assertLess(sum(p.numel() for p in model.parameters()), 57602459)

    def test_shared_head_called_once_and_residual_scale_is_bounded(self):
        model = self.model
        with torch.no_grad():
            r = [torch.randn(2, c, 4, 5) for c in (64, 128, 320, 512)]
            t = [torch.randn_like(x) for x in r]
            fused = model.fuse_features(r, t)
            for level, (value, a, b) in enumerate(zip(fused, r, t)):
                residual_rms = (value - .5 * (a + b)).square().mean((1, 2, 3)).sqrt()
                self.assertTrue((residual_rms <= model.beta[level].sigmoid() + 1e-6).all())
            calls = []
            hook = model.D_shared.register_forward_pre_hook(lambda module, inputs: calls.append(len(inputs[0][0])))
            logits = model.decode_tasks({0: fused, 1: r, 2: t})
            hook.remove()
            self.assertEqual(calls, [6])
            for key, features in ((0, fused), (1, r), (2, t)):
                torch.testing.assert_close(logits[key], model.D_shared(features))

    def test_inference_routes_share_features_and_head(self):
        model = self.model
        with torch.inference_mode():
            a, b = torch.randn(2, 3, 64, 96), torch.randn(2, 3, 64, 96)
            result = model.forward_all(a, b)
            torch.testing.assert_close(result['clean'], model.forward_fused(a, b))
            torch.testing.assert_close(result['rgb_only'], model.forward_rgb_only(a))
            torch.testing.assert_close(result['thermal_only'], model.forward_thermal_only(b))

    def test_collective_order_edges_preserve_parallel_values_and_gradients(self):
        model = self.model
        r = [torch.randn(2, c, 4, 5, requires_grad=True) for c in (64, 128, 320, 512)]
        t = [torch.randn_like(x, requires_grad=True) for x in r]
        actual = model.fuse_features(r, t)
        expected = [.5 * (a + b) + model.beta[level].sigmoid() * norm(ffm(a, b))
                    for level, (a, b, ffm, norm) in enumerate(zip(r, t, model.backbone.FFMs,
                                                                 model.residual_norm))]
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
        parameters = [*r, *t, model.beta]
        gradients = torch.autograd.grad(sum(x.square().mean() for x in actual), parameters)
        references = torch.autograd.grad(sum(x.square().mean() for x in expected), parameters)
        for value, reference in zip(gradients, references):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
