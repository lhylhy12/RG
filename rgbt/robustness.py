import hashlib

import numpy as np

from .common import canonical, digest


def sample_seed(protocol, dataset, sample_id, condition, severity):
    value = [digest(protocol), protocol["seed"], dataset, sample_id, condition, severity]
    return int.from_bytes(hashlib.sha256(canonical(value)).digest()[:8], "little")


def normalize(array, protocol):
    a = np.asarray(array, dtype=np.float32) / np.float32(255)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    if a.shape[2] != 3:
        raise ValueError("必须输入三通道 RGB 或单通道热图")
    return np.ascontiguousarray(((a - np.array(protocol["mean"], np.float32)) /
                                np.array(protocol["std"], np.float32)).transpose(2, 0, 1))


def corrupt(rgb, thermal, protocol, dataset, sample_id, condition="clean", severity=0):
    """像素退化后再归一化；缺失则在归一化后置零。绝不改动输入数组。"""
    if condition not in protocol["conditions"]:
        raise ValueError(f"未知条件 {condition}")
    if condition not in {"clean", "rgb_only", "thermal_only"} and severity not in protocol["severity_levels"]:
        raise ValueError("退化 severity 必须是 1/2/3")
    rng = np.random.default_rng(sample_seed(protocol, dataset, sample_id, condition, severity))
    a, b = rgb.astype(np.float32) / 255, thermal.astype(np.float32) / 255
    h, w = a.shape[:2]
    if b.ndim == 2:
        b = np.repeat(b[..., None], 3, axis=2)
    params = protocol["conditions"][condition]
    level = severity - 1
    if condition == "low_light":
        a = a ** params["gamma"][level] + rng.normal(0, params["noise_sigma"][level], a.shape)
    elif condition == "glare":
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        yy, xx = np.ogrid[:h, :w]
        radius = min(h, w) * params["radius_fraction"][level]
        alpha = (np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * radius ** 2)) * params["strength"][level])[..., None]
        a = a * (1 - alpha) + alpha
    elif condition == "motion_blur":
        k = params["kernel_size"][level]
        horizontal = bool(rng.integers(0, 2))
        axis = 1 if horizontal else 0
        pads = [(0, 0)] * 3
        pads[axis] = (k // 2, k // 2)
        padded = np.pad(a, pads, mode="reflect")
        total = np.cumsum(padded, axis=axis, dtype=np.float64)
        zero_shape = list(total.shape)
        zero_shape[axis] = 1
        total = np.concatenate([np.zeros(zero_shape), total], axis=axis)
        hi, lo = [slice(None)] * 3, [slice(None)] * 3
        hi[axis], lo[axis] = slice(k, None), slice(None, -k)
        a = (total[tuple(hi)] - total[tuple(lo)]) / k
    elif condition == "thermal_noise":
        # 热像传感器是单波段；噪声在三个复制/显示通道中共享。
        b = b + rng.normal(0, params["sigma"][level], (h, w, 1))
    elif condition == "patch_drop":
        area = h * w * params["area_fraction"][level]
        aspect = float(rng.uniform(0.5, 2))
        bh, bw = min(h, max(1, round(np.sqrt(area / aspect)))), min(w, max(1, round(np.sqrt(area * aspect))))
        y, x = int(rng.integers(0, h - bh + 1)), int(rng.integers(0, w - bw + 1))
        b[y:y + bh, x:x + bw] = params["raw_fill"]
    # 不量化回 uint8，保留固定 float32 物理退化强度。
    mean, std = np.array(protocol["mean"], np.float32), np.array(protocol["std"], np.float32)
    a = np.ascontiguousarray(((np.clip(a, 0, 1).astype(np.float32) - mean) / std).transpose(2, 0, 1))
    b = np.ascontiguousarray(((np.clip(b, 0, 1).astype(np.float32) - mean) / std).transpose(2, 0, 1))
    if condition == "rgb_only":
        b.fill(0)
    elif condition == "thermal_only":
        a.fill(0)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("退化产生非有限值")
    return a, b


def condition_list(protocol):
    return [(name, 0) for name in ["clean", "rgb_only", "thermal_only"]] + [
        (name, level) for name in protocol["conditions"] if name not in {"clean", "rgb_only", "thermal_only"}
        for level in protocol["severity_levels"]]


def confusion(gt, pred, classes, ignore_zero=False):
    gt, pred = np.asarray(gt), np.asarray(pred)
    if gt.shape != pred.shape:
        raise ValueError("GT 与预测分辨率不同")
    valid = (gt >= 0) & (gt < classes)
    if ignore_zero:
        valid &= gt != 0
    if ((pred[valid] < 0) | (pred[valid] >= classes)).any():
        raise ValueError("预测类别越界")
    return np.bincount((classes * gt[valid].astype(np.int64) + pred[valid]).ravel(),
                       minlength=classes ** 2).reshape(classes, classes)


def score(hist, indices=None):
    hist = np.asarray(hist, dtype=np.int64)
    tp = np.diag(hist)
    union = hist.sum(0) + hist.sum(1) - tp
    # 固定类别分母：GT 和预测都缺席的类别计 0，避免不同模型改变均值类别数。
    iou = np.divide(tp, union, out=np.zeros(len(tp), dtype=np.float64), where=union > 0)
    selected = iou if indices is None else iou[list(indices)]
    finite = selected[np.isfinite(selected)]
    idx = np.arange(len(tp)) if indices is None else np.array(list(indices))
    present = idx[hist.sum(1)[idx] > 0]
    return {"mIoU": float(finite.mean()) if len(finite) else None,
            "IoU_per_class": [float(v) if np.isfinite(v) else None for v in iou],
            "present_GT_mIoU": float(iou[present].mean()) if len(present) else None,
            "zero_union_policy": "IoU=0; fixed class denominator",
            "absent_GT_classes": np.flatnonzero(hist.sum(1) == 0).tolist(),
            "pixel_accuracy": float(tp.sum() / hist.sum()) if hist.sum() else None,
            "evaluated_pixels": int(hist.sum()), "confusion_matrix": hist.tolist()}


def all_scores(hist, dataset):
    if dataset == "mfnet":
        return {"mIoU9": score(hist)}
    ignored = np.array(hist, copy=True)
    ignored[0] = 0
    return {"mIoU15_all_GT": score(hist),
            "mIoU14_all_GT": score(hist, range(1, 15)),
            "mIoU14_ignore_GT0": score(ignored, range(1, 15))}
