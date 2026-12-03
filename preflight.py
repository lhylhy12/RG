"""检查原版代码 SHA、ImageNet 双流覆盖率与最小前向；不训练。"""
import argparse
from pathlib import Path

from rgbt.common import read_json, sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--reference-checkpoint")
    p.add_argument("--output", default="reports/preflight.json")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    snapshot = read_json(root / "vendor/cmx_snapshot.json")
    for name, expected in snapshot["files"].items():
        if sha256(root / "vendor/cmx" / name) != expected:
            raise ValueError(f"原版代码被改变: {name}")
    import torch
    from rgbt.model import build_model, load_imagenet, load_segmentation
    from rgbt.runtime import model_state_sha
    torch.set_num_threads(2)
    model = build_model(9)
    report = {"vendor_unchanged": True, "vendor_commit": snapshot["commit"],
              "torch": str(torch.__version__), "pretrained": load_imagenet(model, args.pretrained),
              "parameters": sum(x.numel() for x in model.parameters())}
    model.eval()
    before = model_state_sha(model)
    with torch.inference_mode():
        y = model(torch.zeros(1, 3, 64, 96), torch.zeros(1, 3, 64, 96))
    if y.shape != (1, 9, 64, 96) or not torch.isfinite(y).all():
        raise ValueError("最小前向失败")
    if before != model_state_sha(model):
        raise ValueError("只读前向改变模型")
    report["cpu_forward_shape"] = list(y.shape)
    report["read_only_state_unchanged"] = True
    if args.reference_checkpoint:
        report["official_reference"] = load_segmentation(model, args.reference_checkpoint)
    write_json(args.output, report)
    print("COMPLETE: 原版代码、预训练覆盖率、只读最小前向通过", flush=True)


if __name__ == "__main__":
    main()
