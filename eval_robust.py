"""同一权重的 Clean / Missing / Degraded 统一评测。GT 不参与退化生成。"""
import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

from rgbt.common import digest, manifest, read_json, sha256, write_json
from rgbt.data import load_pair, verify_files
from rgbt.model import build_model, load_segmentation
from rgbt.robustness import all_scores, condition_list, confusion, corrupt
from rgbt.runtime import code_identity, model_state_sha


def validate_scales(scales):
    values = tuple(float(scale) for scale in scales)
    if not values or any(not math.isfinite(scale) or scale <= 0 for scale in values):
        raise ValueError("scales 必须是非空、有限且大于0的数值列表")
    if len(set(values)) != len(values):
        raise ValueError("scales 不允许重复，以免隐式改变尺度权重")
    return values


@torch.inference_mode()
def predict_logits(model, rgb, thermal, scales=(1.0,), flip=False):
    """两路同步缩放/水平翻转，逆对齐到原图后对各视图logits等权平均。"""
    scales = validate_scales(scales)
    original_size = rgb.shape[-2:]
    if rgb.shape != thermal.shape:
        raise ValueError("RGB与热红外张量形状必须一致")
    total, views = None, 0
    for scale in scales:
        scaled_size = tuple(max(1, round(length * scale)) for length in original_size)
        if scaled_size == original_size:
            a, b = rgb, thermal
        else:
            a = F.interpolate(rgb, size=scaled_size, mode="bilinear", align_corners=False)
            b = F.interpolate(thermal, size=scaled_size, mode="bilinear", align_corners=False)
        for flipped in ((False, True) if flip else (False,)):
            logits = model(a.flip(-1), b.flip(-1)) if flipped else model(a, b)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"非有限视图logits: scale={scale}, flip={flipped}")
            if flipped:
                logits = logits.flip(-1)
            if logits.shape[-2:] != original_size:
                logits = F.interpolate(logits, size=original_size, mode="bilinear", align_corners=False)
            total = logits if total is None else total + logits
            views += 1
    return total if views == 1 else total / views


@torch.inference_mode()
def evaluate(model, root, meta, protocol, split, condition, severity, device, limit=0,
             scales=(1.0,), flip=False):
    names = meta["splits"][split]
    if limit:
        names = names[:limit]
    classes = len(meta["class_names"])
    groups = {"overall": np.zeros((classes, classes), dtype=np.int64)}
    day = set(meta["splits"].get("test_day", []))
    if meta["dataset"] == "mfnet" and split == "test":
        groups.update(day=np.zeros((classes, classes), np.int64), night=np.zeros((classes, classes), np.int64))
    rows = []
    for index, item in enumerate(names):
        rgb, thermal, gt = load_pair(root, item)
        a, b = corrupt(rgb, thermal, protocol, meta["dataset"], item, condition, severity)
        logits = predict_logits(model, torch.from_numpy(a[None]).to(device),
                                torch.from_numpy(b[None]).to(device), scales, flip)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"非有限 logits: {item}")
        hist = confusion(gt, logits.argmax(1)[0].cpu().numpy(), classes)
        groups["overall"] += hist
        if "day" in groups:
            groups["day" if item in day else "night"] += hist
        rows.append({"sample_id": item, "confusion_matrix": hist.tolist()})
        if (index + 1) % 50 == 0:
            print(f"[{condition}/{severity}] {index+1}/{len(names)}", flush=True)
    return {"condition": condition, "severity": severity, "sample_count": len(names),
            "preview_only": bool(limit), "groups": {k: all_scores(v, meta["dataset"]) for k,v in groups.items()},
            "per_image": rows}


def write_tables(out, reports, meta, identity):
    rows = []
    for report in reports:
        for group, metrics in report["groups"].items():
            for scope, values in metrics.items():
                rows.append({"condition": report["condition"], "severity": report["severity"], "group": group,
                             "scope": scope, "mIoU_percent": 100 * values["mIoU"],
                             "present_GT_mIoU_percent": 100 * values["present_GT_mIoU"] if values["present_GT_mIoU"] is not None else None,
                             **{f"IoU_{i}_{meta['class_names'][i]}_percent": None if x is None else 100*x
                                for i,x in enumerate(values["IoU_per_class"])}})
    with open(out / "metrics.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregates = {}
    by_name = {r["condition"]: r for r in reports if r["severity"] == 0}
    if all(c in by_name for c in ["clean", "rgb_only", "thermal_only"]):
        for scope in reports[0]["groups"]["overall"]:
            values = [by_name[c]["groups"]["overall"][scope]["mIoU"] for c in ["clean", "rgb_only", "thermal_only"]]
            aggregates[scope] = {"Avg-Missing_including_clean": sum(values)/3, "Missing_only_mean": sum(values[1:])/2}
    for scope in reports[0]["groups"]["overall"]:
        degraded = [r["groups"]["overall"][scope]["mIoU"] for r in reports if r["severity"] > 0]
        if degraded:
            aggregates.setdefault(scope, {})["Degraded_mean_selected_conditions_levels"] = sum(degraded)/len(degraded)
    write_json(out / "source_report.json", {"identity": identity, "class_names": meta["class_names"],
                                           "aggregates": aggregates, "conditions": reports})
    inference = identity["inference"]
    if inference["scales"] == [1.0] and not inference["horizontal_flip"]:
        evaluation_note = "评测：FP32、原始分辨率、单尺度、不翻转；缺失=归一化后的整路输入张量置零。"
    else:
        evaluation_note = (f"评测：FP32、尺度={inference['scales']}、水平翻转={inference['horizontal_flip']}；"
                           f"每图{inference['views_per_image']}次前向，逆对齐至原图后logits等权平均；"
                           "缺失=归一化后的整路输入张量置零。")
    text = [f"数据集：{meta['dataset']}；划分：{identity['split']}；样本：{reports[0]['sample_count']}",
            evaluation_note,
            "零并集类别 IoU 记 0，固定类别分母；另报仅 GT 出现类别均值。",
            "FMB：15类全GT；14类全GT（只去掉类别0的均值）；14类忽略GT0（三者分开）。",
            "退化为自定义合成压力测试，不等同真实传感器故障。", "条件 / 等级 / 分组 / 口径 / mIoU(%)"]
    text.extend(f"{r['condition']} / {r['severity']} / {r['group']} / {r['scope']} / {r['mIoU_percent']:.4f}" for r in rows)
    text.extend(["缺失/退化汇总（数值为比例）：", json.dumps(aggregates, ensure_ascii=False, indent=2)])
    (out / "source_summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text[:6]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["val", "test", "test_day", "test_night"])
    p.add_argument("--protocol", default=str(Path(__file__).parent / "protocols/robust_v1.json"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--conditions", default="all", help="逗号分隔；如 clean,rgb_only,thermal_only")
    p.add_argument("--scales", nargs="+", type=float, default=[1.0],
                   help="推理尺度；默认1.0，多尺度示例：0.75 1.0 1.25")
    p.add_argument("--flip", action="store_true", help="每个尺度额外做水平翻转前向并逆翻转输出")
    p.add_argument("--limit", type=int, default=0, help="仅用于调试，输出标记 preview_only")
    p.add_argument("--resume", action="store_true", help="仅复用完整且身份校验一致的条件结果")
    p.add_argument("--verify-data", action="store_true")
    args = p.parse_args()
    try:
        args.scales = list(validate_scales(args.scales))
    except ValueError as exc:
        p.error(str(exc))
    meta, protocol = manifest(args.data), read_json(args.protocol)
    split = args.split or ("val" if meta["dataset"] == "mfnet" else "test")
    if split not in meta["splits"] or args.limit < 0:
        raise ValueError("划分不存在或 limit 非法")
    if args.verify_data:
        verify_files(args.data, meta, [split])
    conditions = condition_list(protocol)
    if args.conditions != "all":
        requested = set(args.conditions.split(","))
        if requested - set(protocol["conditions"]):
            raise ValueError("包含未知退化条件")
        conditions = [x for x in conditions if x[0] in requested]
    if not conditions:
        raise ValueError("评测条件为空")
    identity = {"checkpoint_sha256": sha256(args.checkpoint), "manifest_sha256": meta["manifest_sha256"],
                "protocol_sha256": digest(protocol), "code_sha256": code_identity(), "split": split,
                "limit": args.limit, "conditions": [list(x) for x in conditions], "precision": "fp32",
                "torch": str(torch.__version__), "device_type": torch.device(args.device).type,
                "inference": {"scales": args.scales, "horizontal_flip": args.flip,
                              "views_per_image": len(args.scales) * (2 if args.flip else 1),
                              "fusion": "mean_logits", "resize": "bilinear",
                              "align_corners": False, "resize_space": "normalized_input",
                              "size_rounding": "python_round", "output_size": "original"}}
    out = Path(args.output)
    if (out / "identity.json").exists():
        if not args.resume or read_json(out / "identity.json") != identity:
            raise ValueError("输出目录已存在或身份不匹配，请换目录；仅同身份可 --resume")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "identity.json", identity)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(protocol["seed"])
    model = build_model(len(meta["class_names"]))
    load_segmentation(model, args.checkpoint)
    model.to(args.device).eval()
    before = model_state_sha(model)
    reports = []
    for condition, severity in conditions:
        target = out / f"condition_{condition}_{severity}.json"
        if args.resume and target.exists():
            saved = read_json(target)
            value = saved["report"]
            if saved["identity_sha256"] != digest(identity) or saved["report_sha256"] != digest(value):
                raise ValueError(f"缓存校验失败: {target}")
        else:
            value = evaluate(model, args.data, meta, protocol, split, condition, severity, args.device,
                             args.limit, args.scales, args.flip)
            write_json(target, {"identity_sha256": digest(identity), "report_sha256": digest(value), "report": value})
        reports.append(value)
        metric = next(iter(value["groups"]["overall"].values()))["mIoU"]
        print(f"{condition}/{severity}: {100*metric:.4f}%", flush=True)
    after = model_state_sha(model)
    if before != after:
        raise RuntimeError("只读评测改变了模型参数或 buffer")
    write_tables(out, reports, meta, identity)
    write_json(out / "state_audit.json", {"before": before, "after": after, "parameter_updates": 0, "BN_updates": 0})
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
