import gc
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from rgbt.common import digest, read_json, write_json
from rgbt.data import TrainDataset, EpochTaggedSampler, train_loader_options

try:
    import torch
    from torch.utils.data import DataLoader, DistributedSampler
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = read_json(ROOT / "protocols/robust_v1.json")


class ProbeDataset(TrainDataset):
    def __getitem__(self, index):
        arrays = super().__getitem__(index)
        return (*arrays, self.epoch, os.getpid())


class SyntheticDataFixture:
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = {"seed":42, "global_batch":4, "crop_size":[16,24],
                    "train_scales":[.75,1,1.25]}
        for folder in ["RGB", "Thermal", "Label"]:
            (self.root/folder).mkdir()
        names = [f"sample{i}" for i in range(6)]
        for i,name in enumerate(names):
            yy,xx = np.indices((20,30))
            rgb = np.stack([(xx*7+i*17)%256,(yy*9+i*29)%256,((xx+yy)*3+i*31)%256],axis=-1).astype(np.uint8)
            gt = ((xx//6+yy//5+i)%3).astype(np.uint8)
            for folder,array in [("RGB",rgb),("Thermal",rgb[...,::-1]),("Label",gt)]:
                Image.fromarray(array).save(self.root/folder/(name+".png"))
        meta = {"dataset":"mfnet", "splits":{"train":names}}
        meta["manifest_sha256"] = digest(meta)
        write_json(self.root/"manifest.json",meta)

    def tearDown(self):
        self.temp.cleanup()


class LoaderSettingsTests(unittest.TestCase):
    def test_loader_zero_workers_has_no_prefetch_or_persistent_workers(self):
        options=train_loader_options({"workers_per_rank":0,"persistent_workers":True})
        self.assertFalse(options["persistent_workers"])
        self.assertNotIn("prefetch_factor",options)
        self.assertNotIn("multiprocessing_context",options)

    def test_loader_uses_requested_worker_settings(self):
        options=train_loader_options({"workers_per_rank":4,"persistent_workers":True,"prefetch_factor":3})
        self.assertTrue(options["persistent_workers"])
        self.assertEqual(options["num_workers"],4)
        self.assertEqual(options["prefetch_factor"],3)
        self.assertEqual(options["multiprocessing_context"],"spawn")



@unittest.skipIf(torch is None,"requires PyTorch")
class PersistentWorkerTests(SyntheticDataFixture, unittest.TestCase):
    def test_persistent_spawn_workers_follow_epoch_and_match_zero_workers(self):
        data=ProbeDataset(self.root,self.cfg,PROTOCOL)
        base=DistributedSampler(data,num_replicas=1,rank=0,shuffle=False)
        sampler=EpochTaggedSampler(base)
        loader=DataLoader(data,batch_size=2,sampler=sampler,num_workers=2,
                          persistent_workers=True,prefetch_factor=2,multiprocessing_context="spawn")
        reference=TrainDataset(self.root,self.cfg,PROTOCOL)
        old_pids=None
        observed=[]
        try:
            for epoch in [0,1,0]:
                data.set_epoch(epoch)
                sampler.set_epoch(epoch)
                arrays=[[],[],[]]
                pids=set()
                for a,b,gt,epochs,workers in loader:
                    self.assertTrue((epochs==epoch).all())
                    pids.update(workers.tolist())
                    for parts,value in zip(arrays,[a,b,gt]):
                        parts.extend(value.numpy())
                self.assertEqual(len(pids),2)
                if old_pids is not None:
                    self.assertEqual(pids,old_pids)
                old_pids=pids
                reference.set_epoch(epoch)
                for index in range(len(reference)):
                    for actual,expected in zip(arrays,reference[index]):
                        np.testing.assert_array_equal(actual[index],expected)
                observed.append(np.stack(arrays[0]))
            self.assertFalse(np.array_equal(observed[0],observed[1]))
            np.testing.assert_array_equal(observed[0],observed[2])
        finally:
            if loader._iterator is not None:
                loader._iterator._shutdown_workers()
            del loader
            gc.collect()

    def test_two_rank_sampler_keeps_global_epoch_order(self):
        data=TrainDataset(self.root,self.cfg,PROTOCOL)
        reference=TrainDataset(self.root,self.cfg,PROTOCOL)
        for epoch in [0,1]:
            reference.set_epoch(epoch)
            for rank in [0,1]:
                sampler=EpochTaggedSampler(DistributedSampler(data,num_replicas=2,rank=rank,shuffle=False))
                sampler.set_epoch(epoch)
                self.assertEqual([index for _,index in sampler],list(range(rank,len(data),2)))
                for key in sampler:
                    for a,b in zip(data[key],reference[key[1]]):
                        np.testing.assert_array_equal(a,b)

    def test_requested_fast_backends_are_effective(self):
        from train_baseline import configure_backends
        before={"cudnn_benchmark":torch.backends.cudnn.benchmark,
                "allow_tf32":torch.backends.cuda.matmul.allow_tf32,
                "deterministic":torch.are_deterministic_algorithms_enabled()}
        before_cudnn_tf32=torch.backends.cudnn.allow_tf32
        before_cudnn_deterministic=torch.backends.cudnn.deterministic
        try:
            flags=configure_backends({"cudnn_benchmark":True,"allow_tf32":True,"deterministic":False})
            self.assertTrue(flags["cudnn_benchmark"])
            self.assertTrue(flags["matmul_allow_tf32"])
            self.assertTrue(flags["cudnn_allow_tf32"])
            self.assertFalse(flags["deterministic_algorithms"])
            self.assertFalse(flags["cudnn_deterministic"])
        finally:
            configure_backends(before)
            torch.backends.cudnn.allow_tf32=before_cudnn_tf32
            torch.backends.cudnn.deterministic=before_cudnn_deterministic


if __name__=="__main__":
    unittest.main()
