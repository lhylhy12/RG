"""真实PyTorch状态加载回归；测试用小模型，不执行参数更新。"""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None


if torch is not None:
    from rgbt.model import load_imagenet

    class ToyDualModel(nn.Module):
        def __init__(self, sync_bn=False):
            super().__init__()
            self.backbone = nn.Module()
            for prefix in ["", "extra_"]:
                self.backbone.add_module(prefix + "patch_embed1", nn.Conv2d(3, 4, 3))
                self.backbone.add_module(prefix + "block1", nn.Linear(4, 4))
                self.backbone.add_module(prefix + "norm1", nn.LayerNorm(4))
            self.backbone.FRMs = nn.Sequential(nn.Linear(4, 4))
            norm = nn.SyncBatchNorm(4) if sync_bn else nn.BatchNorm2d(4)
            self.backbone.FFMs = nn.Sequential(nn.Conv2d(4, 4, 1), norm)
            norm.running_mean.fill_(2)
            norm.running_var.fill_(3)
            norm.num_batches_tracked.fill_(7)


@unittest.skipIf(torch is None, "requires PyTorch; run in rgbt-cmx environment")
class ModelLoadingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "imagenet.pth"

    def tearDown(self):
        self.temp.cleanup()

    def raw(self, model):
        return {k: torch.full_like(v, .25) for k,v in model.backbone.state_dict().items()
                if k.startswith(("patch_embed", "block", "norm"))}

    def snapshot(self, model):
        return {k:v.clone() for k,v in model.state_dict().items()}

    def assert_unchanged(self, model, before):
        for k,v in model.state_dict().items():
            self.assertTrue(torch.equal(v,before[k]),k)

    def test_torch_legacy_partial_load_omits_bn_counter_from_missing_keys(self):
        model = ToyDualModel()
        raw = self.raw(model)
        mapped = dict(raw, **{"extra_"+k:v for k,v in raw.items()})
        expected_missing = set(model.backbone.state_dict()) - set(mapped)
        result = model.backbone.load_state_dict(mapped,strict=False)
        self.assertEqual(expected_missing - set(result.missing_keys), {"FFMs.1.num_batches_tracked"})

    def test_both_streams_loaded_and_all_fusion_state_preserved(self):
        for sync_bn in [False,True]:
            with self.subTest(sync_bn=sync_bn):
                model = ToyDualModel(sync_bn)
                raw = self.raw(model)
                raw["head.weight"] = torch.ones(10,4)
                before = self.snapshot(model)
                torch.save(raw,self.path)
                report = load_imagenet(model,self.path)
                self.assertTrue(report["strict_complete_state_load"])
                self.assertTrue(report["fusion_initialization_unchanged"])
                self.assertEqual(report["loaded_keys_both_streams"], 2*(len(raw)-1))
                state = model.backbone.state_dict()
                for k,v in raw.items():
                    if k.startswith("head."):
                        continue
                    self.assertTrue(torch.equal(state[k],v),k)
                    self.assertTrue(torch.equal(state["extra_"+k],v),k)
                for k,v in model.state_dict().items():
                    if k.startswith(("backbone.FRMs.","backbone.FFMs.")):
                        self.assertTrue(torch.equal(v,before[k]),k)

    def test_legacy_non_zip_imagenet_checkpoint_supported(self):
        model = ToyDualModel()
        torch.save(self.raw(model),self.path,_use_new_zipfile_serialization=False)
        report = load_imagenet(model,self.path)
        self.assertTrue(report["strict_complete_state_load"])

    def test_model_wrapper_and_ddp_prefix_supported(self):
        model = ToyDualModel()
        raw = {"module."+k:v for k,v in self.raw(model).items()}
        torch.save({"model":raw},self.path)
        self.assertTrue(load_imagenet(model,self.path)["strict_complete_state_load"])

    def test_missing_encoder_key_rejected_before_loading(self):
        model = ToyDualModel()
        raw = self.raw(model)
        raw.pop("norm1.weight")
        torch.save(raw,self.path)
        before = self.snapshot(model)
        with self.assertRaisesRegex(ValueError,"norm1.weight"):
            load_imagenet(model,self.path)
        self.assert_unchanged(model,before)

    def test_wrong_shape_rejected_before_loading(self):
        model = ToyDualModel()
        raw = self.raw(model)
        raw["patch_embed1.weight"] = torch.ones(5,3,3,3)
        torch.save(raw,self.path)
        before = self.snapshot(model)
        with self.assertRaisesRegex(ValueError,"shape"):
            load_imagenet(model,self.path)
        self.assert_unchanged(model,before)

    def test_asymmetric_extra_encoder_rejected(self):
        model = ToyDualModel()
        model.backbone.extra_norm2 = nn.LayerNorm(4)
        torch.save(self.raw(model),self.path)
        before = self.snapshot(model)
        with self.assertRaisesRegex(ValueError,"映射不完整"):
            load_imagenet(model,self.path)
        self.assert_unchanged(model,before)

    def test_unrecognized_uninitialized_branch_rejected(self):
        model = ToyDualModel()
        model.backbone.unexpected_branch = nn.Linear(4,4)
        torch.save(self.raw(model),self.path)
        before = self.snapshot(model)
        with self.assertRaisesRegex(ValueError,"未声明"):
            load_imagenet(model,self.path)
        self.assert_unchanged(model,before)


if __name__ == "__main__":
    unittest.main()
