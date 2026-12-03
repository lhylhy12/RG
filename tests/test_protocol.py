import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from rgbt.common import digest, manifest, read_json, write_json
from rgbt.data import TrainDataset, load_pair, verify_files
from rgbt.robustness import all_scores, condition_list, confusion, corrupt, normalize, sample_seed, score

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = read_json(ROOT / "protocols/robust_v1.json")


class CorruptionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.rgb = rng.integers(0, 256, (41, 53, 3), dtype=np.uint8)
        t = rng.integers(0, 256, (41, 53, 1), dtype=np.uint8)
        self.thermal = np.repeat(t, 3, 2)

    def test_all_conditions_deterministic_finite_without_input_mutation(self):
        original_rgb, original_t = self.rgb.copy(), self.thermal.copy()
        cases = condition_list(PROTOCOL)
        expected = {c: corrupt(self.rgb, self.thermal, PROTOCOL, "mfnet", "one", *c) for c in cases}
        for case in reversed(cases):
            actual = corrupt(self.rgb, self.thermal, PROTOCOL, "mfnet", "one", *case)
            for a, b in zip(actual, expected[case]):
                np.testing.assert_array_equal(a, b)
                self.assertEqual(a.shape, (3, 41, 53))
                self.assertTrue(np.isfinite(a).all())
                self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(self.rgb, original_rgb)
        np.testing.assert_array_equal(self.thermal, original_t)

    def test_missing_is_normalized_zero_and_other_stream_unchanged(self):
        clean = corrupt(self.rgb, self.thermal, PROTOCOL, "mfnet", "one")
        np.testing.assert_array_equal(clean[0], normalize(self.rgb, PROTOCOL))
        for name, absent in [("rgb_only", 1), ("thermal_only", 0)]:
            result = corrupt(self.rgb, self.thermal, PROTOCOL, "mfnet", "one", name)
            np.testing.assert_array_equal(result[absent], np.zeros_like(result[absent]))
            np.testing.assert_array_equal(result[1-absent], clean[1-absent])

    def test_corruption_only_changes_selected_sensor(self):
        a, b = corrupt(self.rgb, self.thermal, PROTOCOL, "fmb", "one")
        for name in ["low_light", "glare", "motion_blur"]:
            np.testing.assert_array_equal(corrupt(self.rgb, self.thermal, PROTOCOL, "fmb", "one", name, 2)[1], b)
        for name in ["thermal_noise", "patch_drop"]:
            np.testing.assert_array_equal(corrupt(self.rgb, self.thermal, PROTOCOL, "fmb", "one", name, 2)[0], a)

    def test_seed_uses_sample_dataset_condition_severity(self):
        seeds = {sample_seed(PROTOCOL, ds, name, condition, level) for ds in ["fmb", "mfnet"]
                 for name in ["one", "two"] for condition in ["low_light", "glare"] for level in [1,2]}
        self.assertEqual(len(seeds), 16)

    def test_blur_preserves_constant_pixels_and_shape(self):
        a = np.full_like(self.rgb, 80)
        expected = normalize(a, PROTOCOL)
        for sample in ["one", "two", "three", "four"]:
            actual = corrupt(a, self.thermal, PROTOCOL, "fmb", sample, "motion_blur", 3)[0]
            np.testing.assert_allclose(actual, expected, atol=1e-6)


class MetricTests(unittest.TestCase):
    def test_known_confusion_and_ignore255(self):
        gt = np.array([[0, 1, 1], [2, 2, 255]])
        pred = np.array([[1, 1, 2], [2, 0, 0]])
        cm = confusion(gt, pred, 3)
        np.testing.assert_array_equal(cm, [[0,1,0],[0,1,1],[1,0,1]])
        self.assertEqual(int(cm.sum()), 5)
        self.assertAlmostEqual(score(cm)["mIoU"], 2/9)
        np.testing.assert_array_equal(confusion(gt, pred, 3, True), [[0,0,0],[0,1,1],[1,0,1]])

    def test_fmb_ignore_gt0_not_equivalent_to_drop_mean(self):
        cm = np.zeros((15,15), np.int64)
        cm[0,1], cm[1,1] = 90, 10
        result = all_scores(cm, "fmb")
        self.assertAlmostEqual(result["mIoU14_all_GT"]["IoU_per_class"][1], .1)
        self.assertAlmostEqual(result["mIoU14_ignore_GT0"]["IoU_per_class"][1], 1.)
        self.assertAlmostEqual(result["mIoU14_ignore_GT0"]["mIoU"], 1/14)

    def test_absent_class_keeps_fixed_denominator_and_gt_present_alternative(self):
        result = score(np.diag([5, 0, 5]))
        self.assertAlmostEqual(result["mIoU"], 2/3)
        self.assertAlmostEqual(result["present_GT_mIoU"], 1.)

    def test_global_hist_not_mean_of_per_image_iou(self):
        a, b = np.diag([100, 0]), np.array([[0,0],[1,0]])
        self.assertNotEqual(score(a+b)["mIoU"], (score(a)["mIoU"] + score(b)["mIoU"])/2)


class DataTests(unittest.TestCase):
    def test_augmentation_is_repeatable_and_label_interpolation_preserves_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = (np.indices((20,30))[0] % 3).astype(np.uint8)
            rgb = np.repeat((gt*90)[...,None],3,2)
            for folder, value in [("RGB",rgb),("Thermal",rgb),("Label",gt)]:
                (root/folder).mkdir()
                Image.fromarray(value).save(root/folder/"one.png")
            meta = {"dataset":"mfnet", "splits":{"train":["one"]}}
            meta["manifest_sha256"] = digest(meta)
            write_json(root/"manifest.json",meta)
            cfg = {"global_batch":6,"seed":42,"crop_size":[24,32],"train_scales":[0.5,1.,1.5]}
            data = TrainDataset(root,cfg,PROTOCOL)
            data.set_epoch(7)
            first = data[0]
            data[4]
            again = data[0]
            for a,b in zip(first,again):
                np.testing.assert_array_equal(a,b)
            self.assertEqual(first[0].shape,(3,24,32))
            self.assertTrue(set(np.unique(first[2])) <= {0,1,2,255})

    def test_pair_alpha_thermal_preservation_and_hash_tamper(self):
        from rgbt.common import sha256
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgba = np.zeros((20,30,4), np.uint8)
            rgba[...,0], rgba[...,3] = 150, 77
            for name, value in [("RGB",rgba[...,:3]),("Thermal",rgba[...,3]),("Label",np.zeros((20,30),np.uint8))]:
                (root/name).mkdir()
                Image.fromarray(value).save(root/name/"one.png")
            meta = {"dataset":"mfnet", "splits":{"train":["one"]}, "samples":{"one":{"sha256":{
                name:sha256(root/name/"one.png") for name in ["RGB","Thermal","Label"]}}}}
            meta["manifest_sha256"] = digest(meta)
            write_json(root/"manifest.json", meta)
            check = manifest(root)
            verify_files(root, check, ["train"])
            rgb,t,gt = load_pair(root,"one")
            self.assertTrue((t==77).all())
            self.assertTrue((rgb[...,0]==150).all())
            Image.fromarray(gt+1).save(root/"Label/one.png")
            with self.assertRaises(ValueError):
                verify_files(root,check,["train"])

    def test_manifest_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            value = {"dataset":"mfnet"}
            value["manifest_sha256"] = digest(value)
            value["dataset"] = "fmb"
            write_json(Path(tmp)/"manifest.json",value)
            with self.assertRaises(ValueError):
                manifest(tmp)


if __name__ == "__main__":
    unittest.main()
