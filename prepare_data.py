"""只读原始数据；在独立目录准备 RGB/T/Label，完整审计后生成可移植清单。"""
import argparse
import collections
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from rgbt.common import digest, sha256, write_json


MF_NAMES = ["unlabeled", "car", "person", "bike", "curve", "car_stop", "guardrail", "color_cone", "bump"]
FMB_NAMES = ["unlabeled", "road", "sidewalk", "building", "traffic_light", "traffic_sign", "vegetation",
             "sky", "person", "car", "truck", "bus", "motorcycle", "bicycle", "pole"]


def lines(path):
    result = [x.strip() for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if len(result) != len(set(result)):
        raise ValueError(f"划分含重复 ID: {path}")
    if any(Path(x).name != x or ".." in x for x in result):
        raise ValueError(f"不安全的样本 ID: {path}")
    return result


def read_image(path):
    with Image.open(path) as im:
        return np.array(im)


def file_map(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    result = {p.stem: p for p in files}
    if len(result) != len(files):
        raise ValueError(f"文件主名重复: {folder}")
    return result


def output_file(target, source=None, array=None):
    """重跑时验证已有输出，不覆盖不同内容。"""
    if target.exists():
        equal = sha256(target) == sha256(source) if source else np.array_equal(read_image(target), array)
        if not equal:
            raise ValueError(f"已有文件内容不同，拒绝覆盖: {target}")
    elif source:
        shutil.copy2(source, target)
    else:
        Image.fromarray(array).save(target)
    return sha256(target)


def prepare(kind, source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("输出必须与原始目录相互独立")
    destination.mkdir(parents=True, exist_ok=True)
    for name in ["RGB", "Thermal", "Label", "splits"]:
        (destination / name).mkdir(exist_ok=True)
    split_stats, sample_records = {}, {}
    warnings = []
    if kind == "mfnet":
        original = {s: lines(source / (s + ".txt")) for s in ["train", "val", "test", "test_day", "test_night"]}
        splits = dict(original, train=[s for s in original["train"] if not s.endswith("_flip")])
        if {s.removesuffix("_flip") for s in original["train"] if s.endswith("_flip")} != set(splits["train"]):
            raise ValueError("MFNet 翻转副本与原图不一一对应")
        expected = {"train": 784, "val": 392, "test": 393, "test_day": 205, "test_night": 188}
        if set(splits["test_day"]) & set(splits["test_night"]) or set(splits["test_day"] + splits["test_night"]) != set(splits["test"]):
            raise ValueError("day/night 与 test 划分不一致")
        class_names = MF_NAMES
        split_sources = {s: source for s in ["train", "val", "test"]}
        all_image_ids = set(file_map(source / "images"))
        used = set(splits["train"] + splits["val"] + splits["test"])
        warnings.append({"unlisted_images_not_used": sorted(all_image_ids - used), "removed_flip_entries": 784})
    else:
        split_sources = {}
        splits = {}
        for s in ["train", "test"]:
            base = source / s
            if not (base / "Visible").exists():
                base = base / s
            split_sources[s] = base
            maps = {k: file_map(base / k) for k in ["Visible", "Infrared", "Label"]}
            if not (set(maps["Visible"]) == set(maps["Infrared"]) == set(maps["Label"])):
                raise ValueError(f"FMB {s} 三路不一一对应")
            splits[s] = sorted(maps["Visible"])
        expected, class_names = {"train": 1220, "test": 280}, FMB_NAMES
    if {s: len(v) for s, v in splits.items()} != expected:
        raise ValueError(f"实际划分不符: { {s:len(v) for s,v in splits.items()} }")
    main_splits = list(split_sources)
    for i, s in enumerate(main_splits):
        for other in main_splits[i + 1:]:
            overlap = set(splits[s]) & set(splits[other])
            if overlap:
                raise ValueError(f"{s}/{other} ID 泄漏: {sorted(overlap)[:10]}")
    known_hashes = {}
    for s, base in split_sources.items():
        hist, sizes = np.zeros(len(class_names), dtype=np.int64), collections.Counter()
        thermal_rgb_equal, n255 = 0, 0
        fmb_maps = {k: file_map(base / k) for k in ["Visible", "Infrared", "Label"]} if kind == "fmb" else None
        for index, item in enumerate(splits[s]):
            if kind == "mfnet":
                path = base / "images" / (item + ".png")
                image = read_image(path)
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
                    raise ValueError(f"MFNet 必须是原始 uint8 RGBA: {path}")
                rgb, thermal = image[..., :3], image[..., 3]
                lp = base / "labels" / (item + ".png")
                paths = {"RGB": None, "Thermal": None, "Label": lp}
                original_hashes = {"RGBA": sha256(path), "Label": sha256(lp)}
            else:
                rp, tp, lp = (fmb_maps[k][item] for k in ["Visible", "Infrared", "Label"])
                rgb, thermal = read_image(rp), read_image(tp)
                if rgb.ndim != 3 or rgb.shape[2] != 3 or thermal.ndim not in (2, 3):
                    raise ValueError(f"FMB 图像格式异常: {item}")
                if thermal.ndim == 3 and thermal.shape[2] != 3:
                    raise ValueError(f"FMB 红外通道数异常: {item}")
                if thermal.ndim == 3:
                    thermal_rgb_equal += int(np.array_equal(thermal[..., 0], thermal[..., 1]) and np.array_equal(thermal[..., 0], thermal[..., 2]))
                paths = {"RGB": rp, "Thermal": tp, "Label": lp}
                original_hashes = {k: sha256(v) for k, v in paths.items()}
            gt = read_image(lp)
            if rgb.dtype != np.uint8 or thermal.dtype != np.uint8 or gt.dtype != np.uint8 or gt.ndim != 2:
                raise ValueError(f"图像/标签类型异常: {s}/{item}")
            if rgb.shape[:2] != gt.shape or thermal.shape[:2] != gt.shape:
                raise ValueError(f"三路分辨率不一致: {s}/{item}")
            values = set(np.unique(gt).tolist())
            allowed = set(range(len(class_names))) | ({255} if kind == "fmb" else set())
            if not values <= allowed:
                raise ValueError(f"标签越界: {s}/{item}: {values - allowed}")
            n255 += int((gt == 255).sum())
            hist += np.bincount(gt[gt < len(class_names)].ravel(), minlength=len(class_names))
            sizes[f"{gt.shape[0]}x{gt.shape[1]}"] += 1
            # 文件原样复制或无损拆分；红外 RGB 保留原值，训练入口读取三通道。
            hashes = {}
            for folder, array in [("RGB", rgb), ("Thermal", thermal), ("Label", gt)]:
                hashes[folder] = output_file(destination / folder / (item + ".png"), source=paths[folder], array=array)
            content_key = (hashes["RGB"], hashes["Thermal"])
            if content_key in known_hashes and known_hashes[content_key][0] != s:
                raise ValueError(f"跨划分图像内容重复: {known_hashes[content_key]} vs {s}/{item}")
            known_hashes[content_key] = (s, item)
            sample_records[item] = {"split": s, "height": int(gt.shape[0]), "width": int(gt.shape[1]),
                                    "sha256": hashes, "source_sha256": original_hashes}
            if (index + 1) % 100 == 0:
                print(f"[{kind} {s}] {index + 1}/{len(splits[s])}", flush=True)
        split_stats[s] = {"count": len(splits[s]), "sizes": dict(sizes), "label_values": np.flatnonzero(hist).tolist(),
                          "label_histogram": hist.tolist(), "ignore255_pixels": n255,
                          "thermal_equal_rgb_channels": thermal_rgb_equal if kind == "fmb" else None}
    for s, items in splits.items():
        (destination / "splits" / (s + ".txt")).write_text("\n".join(items) + "\n", encoding="utf-8")
    payload = {"protocol": "rgbt_prepared_v1", "dataset": kind, "class_names": class_names,
               "splits": splits, "stats": split_stats, "samples": sample_records,
               "warnings": warnings, "label_mapping": "identity; no subtract-one; 255 is ignored",
               "fmb_selection": "fixed final checkpoint; train uses all 1220, no test selection" if kind == "fmb" else None}
    payload["manifest_sha256"] = digest(payload)
    write_json(destination / "manifest.json", payload)
    write_json(destination / "audit_source.json", {"source": str(source), "destination": str(destination),
                                                  "manifest_sha256": payload["manifest_sha256"]})
    print(f"COMPLETE {kind}: { {s:len(x) for s,x in splits.items()} }", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mfnet", "fmb"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.dataset, args.source, args.output)


if __name__ == "__main__":
    main()
