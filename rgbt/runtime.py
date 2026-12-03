from pathlib import Path

import numpy as np
import torch

from .common import digest, sha256
from .data import load_pair
from .robustness import confusion, normalize


def code_identity():
    root = Path(__file__).resolve().parents[1]
    paths = [*root.glob("*.py"), *root.glob("rgbt/*.py"), *root.glob("vendor/cmx/**/*.py")]
    return digest({p.relative_to(root).as_posix(): sha256(p) for p in sorted(paths)})


@torch.inference_mode()
def validate(model, root, meta, protocol, split, device, rank=0, world=1):
    """无填充的 rank 分片；直接调用裸模型，避免 DDP 在不等长验证时挂起。"""
    model.eval()
    classes = len(meta["class_names"])
    hist = np.zeros((classes, classes), dtype=np.int64)
    for item in meta["splits"][split][rank::world]:
        rgb, thermal, gt = load_pair(root, item)
        a, b = normalize(rgb, protocol), normalize(thermal, protocol)
        logits = model(torch.from_numpy(a[None]).to(device), torch.from_numpy(b[None]).to(device))
        hist += confusion(gt, logits.argmax(1)[0].cpu().numpy(), classes)
    if world > 1:
        import torch.distributed as dist
        tensor = torch.tensor(hist, device=device, dtype=torch.int64)
        dist.all_reduce(tensor)
        hist = tensor.cpu().numpy()
    return hist


def model_state_sha(model):
    import hashlib
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        h.update(key.encode())
        value = tensor.detach().cpu().contiguous()
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()
