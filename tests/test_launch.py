import tempfile
import unittest
from pathlib import Path

from rgbt.common import digest, write_json
from rgbt.launch import validate_startup


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = self.root / "config.json"
        self.weights = self.root / "weights.pth"
        self.data = self.root / "prepared"
        self.data.mkdir()
        for folder in ["RGB", "Thermal", "Label"]:
            (self.data / folder).mkdir()
        write_json(self.cfg, {"dataset": "mfnet", "classes": 9, "global_batch": 6})
        value = {"dataset": "mfnet", "class_names": [str(i) for i in range(9)]}
        value["manifest_sha256"] = digest(value)
        write_json(self.data / "manifest.json", value)
        self.weights.write_bytes(b"synthetic file presence check only")

    def tearDown(self):
        self.temp.cleanup()

    def check(self, **kwargs):
        args = {"world_size": 3, "local_rank": 0, "device_count": 3}
        args.update(kwargs)
        return validate_startup(self.cfg, self.data, self.weights, **args)

    def test_three_processes_with_one_visible_gpu_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES=0,1,2"):
            self.check(device_count=1)

    def test_missing_manifest_and_gpu_mismatch_reported_together(self):
        (self.data / "manifest.json").unlink()
        with self.assertRaises(ValueError) as result:
            self.check(device_count=1)
        self.assertIn("manifest.json", str(result.exception))
        self.assertIn("CUDA_VISIBLE_DEVICES=0,1,2", str(result.exception))

    def test_raw_data_folder_not_accepted_as_prepared_data(self):
        (self.data / "Thermal").rmdir()
        with self.assertRaisesRegex(ValueError, "Thermal"):
            self.check()

    def test_single_gpu_uses_single_process_and_keeps_global_batch(self):
        cfg, _ = self.check(world_size=1, device_count=1)
        self.assertEqual(cfg["global_batch"], 6)

    def test_invalid_local_rank_rejected(self):
        with self.assertRaisesRegex(ValueError, "LOCAL_RANK"):
            self.check(local_rank=3)

    def test_valid_three_gpu_startup(self):
        cfg, meta = self.check()
        self.assertEqual(cfg["classes"], len(meta["class_names"]))

    def test_non_divisible_global_batch_rejected(self):
        with self.assertRaisesRegex(ValueError, "global_batch"):
            self.check(world_size=4, device_count=4)

    def test_multiple_nodes_check_local_process_count(self):
        self.check(world_size=6, local_world_size=3, device_count=3, local_rank=2)

    def test_no_cuda_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            self.check(device_count=0)


if __name__ == "__main__":
    unittest.main()
