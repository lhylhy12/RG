"""Check sample weights, damaged-head isolation, sparse routing and empty fusion."""
import copy
import sys
import unittest

import torch
from torch import nn

from rgbt.b1_models import SparseB1Mixin, empty_safe_attention
from rgbt.b1_objective import per_sample_ce, task_weights
from rgbt.model import PROJECT
from rgbt.common import read_json
from rgbt.b1_sample_data import SampleB1Dataset, set_b1_epoch
from rgbt.data import EpochTaggedSampler
from tests.test_data_workers import SyntheticDataFixture, PROTOCOL


class ToyFFM(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Conv2d(8, 4, 1)
        self.bn = nn.BatchNorm2d(4)
        self.rows = []

    def forward(self, a, b):
        self.rows.append(len(a))
        return self.bn(self.mix(torch.cat((a, b), 1)))


class ToyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 3, 1)
        self.rows = []

    def forward(self, features):
        self.rows.append(len(features[0]))
        return self.conv(sum(features))


class ToyB1(SparseB1Mixin, nn.Module):
    def __init__(self):
        super().__init__()
        self.R = nn.Conv2d(3, 4, 1)
        self.T = nn.Conv2d(3, 4, 1)
        self.backbone = nn.Module()
        self.backbone.FFMs = nn.ModuleList(ToyFFM() for _ in range(4))
        self.D_R, self.D_T, self.D_fuse = (ToyDecoder() for _ in range(3))
        self.encoded = []

    def encode(self, x, thermal=False):
        self.encoded.append((thermal, len(x)))
        return [(self.T if thermal else self.R)(x)] * 4

    @staticmethod
    def _upsample(value, size):
        return value


class SampleLossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.a, self.b = torch.randn(5, 3, 4, 5), torch.randn(5, 3, 4, 5)
        self.gt = torch.randint(0, 3, (5, 4, 5))
        self.gt[0, :3] = 255
        self.states = torch.arange(5)

    def test_exact_unit_total_weight_and_no_damaged_head_weight(self):
        weights = task_weights(self.states)
        torch.testing.assert_close(weights.sum(1), torch.ones(5), rtol=0, atol=0)
        self.assertEqual(weights[3, 1], 0)
        self.assertEqual(weights[4, 2], 0)

    def test_sparse_loss_and_gradients_equal_dense_per_image_reference(self):
        model = ToyB1().eval()
        reference = copy.deepcopy(model)
        actual = model(self.a, self.b, self.gt, states=self.states)
        r, t = reference.encode(self.a), reference.encode(self.b, thermal=True)
        features = (reference.fuse_features(r, t), r, t)
        expected = sum((per_sample_ce(head(value), self.gt) * task_weights(self.states)[:, i]).sum()
                       for i, (head, value) in enumerate(zip((reference.D_fuse, reference.D_R, reference.D_T), features))) / 5
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        for (name, p), (_, ref) in zip(model.named_parameters(), reference.named_parameters()):
            torch.testing.assert_close(p.grad, ref.grad, msg=name)

    def test_missing_encoders_and_degraded_single_heads_are_excluded(self):
        model = ToyB1().train()
        model(self.a, self.b, self.gt, states=self.states).backward()
        self.assertEqual(model.encoded, [(False, 4), (True, 4)])
        self.assertEqual(model.D_R.rows, [3])
        self.assertEqual(model.D_T.rows, [3])
        self.assertEqual(model.D_fuse.rows, [3])
        for ffm in model.backbone.FFMs:
            self.assertEqual(ffm.rows, [3])
            self.assertEqual(ffm.bn.num_batches_tracked.item(), 1)

    def test_entirely_missing_batch_never_runs_fusion_or_dead_encoder(self):
        model = ToyB1().train()
        model(self.a, self.b, self.gt, states=torch.ones(5, dtype=torch.long)).backward()
        self.assertEqual(model.encoded, [(True, 5)])
        self.assertEqual(model.D_R.rows, [])
        self.assertEqual(model.D_fuse.rows, [])
        for ffm in model.backbone.FFMs:
            self.assertEqual(ffm.rows, [])
            self.assertEqual(ffm.bn.num_batches_tracked.item(), 0)
        self.assertIsNone(model.R.weight.grad)

    def test_all_ignore_is_zero_and_finite_with_backward(self):
        model = ToyB1().train()
        value = model(self.a, self.b, torch.full_like(self.gt, 255), states=self.states)
        self.assertEqual(value.item(), 0)
        value.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_empty_safe_cross_attention_preserves_nonempty_math_and_gradients(self):
        sys.path.insert(0, str(PROJECT / 'vendor/cmx'))
        from models.net_utils import CrossAttention
        from types import MethodType
        original = CrossAttention(8, num_heads=2)
        patched = copy.deepcopy(original)
        patched.forward = MethodType(empty_safe_attention, patched)
        x, y = torch.randn(2, 9, 8), torch.randn(2, 9, 8)
        reference, result = original(x, y), patched(x, y)
        for a, b in zip(reference, result):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        sum(z.sum() for z in reference).backward()
        sum(z.sum() for z in result).backward()
        for a, b in zip(original.parameters(), patched.parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        empty = patched(torch.empty(0, 9, 8), torch.empty(0, 9, 8))
        self.assertEqual(empty[0].shape, (0, 9, 8))


class WorkerPlanTests(SyntheticDataFixture, unittest.TestCase):
    def test_persistent_workers_execute_the_recorded_epoch_plan(self):
        from torch.utils.data import DataLoader, DistributedSampler
        self.cfg.update(selection='official_periodic',
                        strong_augment=read_json(PROJECT / 'configs/mfnet_m4b_b1_full_500.json')['strong_augment'])
        dataset = SampleB1Dataset(self.root, self.cfg, PROTOCOL)
        sampler = EpochTaggedSampler(DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True))
        loader = DataLoader(dataset, batch_size=4, sampler=sampler, num_workers=2,
                            persistent_workers=True, multiprocessing_context='spawn')
        try:
            for epoch in (0, 1, 0):
                set_b1_epoch(dataset, sampler, epoch)
                self.assertEqual(sampler.epoch, epoch)
                self.assertEqual(sampler.sampler.epoch, epoch + 1)
                expected = dataset.input_plan(epoch + 1)['counts']
                states = torch.cat([batch[3] for batch in loader])
                self.assertEqual(torch.bincount(states, minlength=5).tolist(), expected)
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()


if __name__ == '__main__':
    unittest.main()
