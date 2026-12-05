from pathlib import Path

import numpy as np
from PIL import Image

from .common import manifest, sha256
from .robustness import normalize, sample_seed


def load_pair(root, item):
    root = Path(root)
    with Image.open(root / "RGB" / (item + ".png")) as im:
        rgb = np.array(im.convert("RGB"))
    with Image.open(root / "Thermal" / (item + ".png")) as im:
        thermal = np.array(im.convert("RGB"))
    with Image.open(root / "Label" / (item + ".png")) as im:
        gt = np.array(im)
    if rgb.shape != thermal.shape or rgb.shape[:2] != gt.shape:
        raise ValueError(f"样本配对尺寸错误: {item}")
    return rgb, thermal, gt


def verify_files(root, meta, splits):
    for split in splits:
        for item in meta["splits"][split]:
            for folder in ["RGB", "Thermal", "Label"]:
                path = Path(root) / folder / (item + ".png")
                if sha256(path) != meta["samples"][item]["sha256"][folder]:
                    raise ValueError(f"文件 SHA256 不符: {path}")


class EpochTaggedSampler:
    """把epoch随索引送入worker，避免persistent worker停留在主进程旧epoch。"""
    def __init__(self, sampler):
        self.sampler = sampler
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.sampler.set_epoch(epoch)

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        epoch = self.epoch
        return ((epoch, index) for index in self.sampler)


def train_loader_options(config):
    workers = int(config["workers_per_rank"])
    if workers < 0:
        raise ValueError("workers_per_rank不能为负")
    options = dict(num_workers=workers, pin_memory=True, drop_last=True,
                   persistent_workers=bool(config.get("persistent_workers", True)) and workers > 0)
    if workers:
        prefetch = int(config.get("prefetch_factor", 2))
        if prefetch < 1:
            raise ValueError("prefetch_factor必须大于0")
        options["prefetch_factor"] = prefetch
        # DDP/NCCL进程已经初始化CUDA，worker使用spawn而不fork继承通信上下文。
        options["multiprocessing_context"] = "spawn"
    return options


class TrainDataset:
    """与 worker 调度无关的逐 epoch 样本和增强；每个 rank 使用相同全局样本序列。"""
    def __init__(self, root, config, protocol):
        self.root, self.config, self.protocol = root, config, protocol
        self.meta = manifest(root)
        self.names = self.meta["splits"]["train"]
        self.epoch = 0
        self.repeat = config.get("train_repeat", 1)
        if not isinstance(self.repeat,int) or self.repeat<1:raise ValueError("train_repeat must be a positive integer")
        self.official = config.get("selection") == "official_periodic"
        self.steps = len(self.names) * self.repeat // config["global_batch"] + 1
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        rng = np.random.default_rng(self.config["seed"] + epoch)
        length = self.steps * self.config["global_batch"]
        if self.official:
            # Full repeated list plus random tail, as upstream _construct_new_file_names.
            self.order=np.concatenate([np.tile(np.arange(len(self.names)),length//len(self.names)),rng.permutation(len(self.names))[:length%len(self.names)]])
        else:
            self.order = np.concatenate([rng.permutation(len(self.names)) for _ in range(length // len(self.names) + 1)])[:length]

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            epoch, index = index
            if self.epoch != epoch:
                self.set_epoch(epoch)
        item = self.names[int(self.order[index])]
        if self.official:
            from .cmx_official import load_official_pair, train_preprocess
            rgb,thermal,gt=load_official_pair(self.root,item)
            seed=sample_seed(self.protocol,self.meta["dataset"],item,f"official/{self.config['seed']}/{self.epoch}/{index}",0)
            return train_preprocess(rgb,thermal,gt,self.config,self.protocol,seed)
        rgb, thermal, gt = load_pair(self.root, item)
        rng = np.random.default_rng(sample_seed(self.protocol, self.meta["dataset"], item,
                                                f"train/{self.config['seed']}/{self.epoch}/{index}", 0))
        if rng.random() >= 0.5:
            rgb, thermal, gt = rgb[:, ::-1], thermal[:, ::-1], gt[:, ::-1]
        scale = float(rng.choice(self.config["train_scales"]))
        size = (max(1, int(rgb.shape[1] * scale)), max(1, int(rgb.shape[0] * scale)))
        rgb = np.array(Image.fromarray(rgb).resize(size, Image.Resampling.BILINEAR))
        thermal = np.array(Image.fromarray(thermal).resize(size, Image.Resampling.BILINEAR))
        gt = np.array(Image.fromarray(gt).resize(size, Image.Resampling.NEAREST))
        rgb, thermal = normalize(rgb, self.protocol), normalize(thermal, self.protocol)
        ch, cw = self.config["crop_size"]
        h, w = gt.shape
        y, x = int(rng.integers(0, max(1, h - ch + 1))), int(rng.integers(0, max(1, w - cw + 1)))
        rgb, thermal, gt = rgb[:, y:y + ch, x:x + cw], thermal[:, y:y + ch, x:x + cw], gt[y:y + ch, x:x + cw]
        ph, pw = max(0, ch - gt.shape[0]), max(0, cw - gt.shape[1])
        # 与原版一样，归一化图像 padding=0，标签 padding=255。
        rgb = np.pad(rgb, ((0, 0), (0, ph), (0, pw)))
        thermal = np.pad(thermal, ((0, 0), (0, ph), (0, pw)))
        gt = np.pad(gt, ((0, ph), (0, pw)), constant_values=255)
        return np.ascontiguousarray(rgb), np.ascontiguousarray(thermal), np.ascontiguousarray(gt, dtype=np.int64)
