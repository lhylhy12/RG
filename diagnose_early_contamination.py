"""MFNet val只读诊断：双向FRM特征漂移、早期旁路与分割反弹。"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from rgbt.common import digest, manifest, read_json, sha256, write_json
from rgbt.data import load_pair, verify_files
from rgbt.model import build_model, load_segmentation
from rgbt.robustness import confusion, corrupt, normalize, score
from rgbt.runtime import code_identity, model_state_sha

ARMS = ("native", "bypass_s1", "bypass_s12", "cut_s1", "cut_s12")
METRICS = ("cosine_distance", "relative_l2", "norm_ratio")
ARM_LABEL = {"native": "原模型", "bypass_s1": "双向旁路S1", "bypass_s12": "双向旁路S1/2",
             "cut_s1": "单向切坏→好S1", "cut_s12": "单向切坏→好S1/2"}


def cases(levels):
    result = [("rgb_only", 0, "thermal", "rgb")]
    result += [(c, s, "thermal", "rgb") for c in ("thermal_noise", "patch_drop") for s in levels]
    result += [("thermal_raw_black", 0, "thermal", "rgb"), ("thermal_shift_4px", 0, "thermal", "rgb")]
    result += [("thermal_only", 0, "rgb", "thermal")]
    result += [(c, s, "rgb", "thermal") for c in ("low_light", "glare", "motion_blur") for s in levels]
    return result


def make_inputs(rgb, thermal, protocol, sample_id, condition="clean", severity=0):
    if condition == "thermal_raw_black":
        a, _ = corrupt(rgb, thermal, protocol, "mfnet", sample_id)
        return a, normalize(np.zeros_like(thermal), protocol)
    if condition == "thermal_shift_4px":
        if thermal.shape[1] <= 4:
            raise ValueError("4px位移要求图像宽度大于4")
        shifted = np.empty_like(thermal)
        shifted[:, 4:] = thermal[:, :-4]
        shifted[:, :4] = thermal[:, :1]  # fixed right shift, replicate edge; no wrap or black fill
        a, _ = corrupt(rgb, thermal, protocol, "mfnet", sample_id)
        return a, normalize(shifted, protocol)
    return corrupt(rgb, thermal, protocol, "mfnet", sample_id, condition, severity)


def profile_name(arm, healthy):
    return arm + "_" + healthy if arm.startswith("cut_") else arm


def profiles():
    return [("native", None), ("bypass_s1", None), ("bypass_s12", None)] + [
        (arm, stream) for stream in ("rgb", "thermal") for arm in ("cut_s1", "cut_s12")]


def feature_metrics(current, reference):
    """Per-image flattened features. Undefined zero-norm ratios are JSON null."""
    x, c = current.detach().float(), reference.detach().float()
    if x.shape != c.shape or not torch.isfinite(x).all() or not torch.isfinite(c).all():
        raise ValueError("特征shape不一致或含非有限值")
    if torch.equal(x, c):
        if bool(torch.count_nonzero(c)):
            return dict(zip(METRICS, (0.0, 0.0, 1.0)))
        return dict.fromkeys(METRICS)
    nc, nx = torch.linalg.vector_norm(c), torch.linalg.vector_norm(x)
    delta = torch.linalg.vector_norm(x - c)
    dot = torch.sum(x * c)
    values = torch.stack((nc, nx, delta, dot)).double().cpu().numpy()
    nc, nx, delta, dot = values.tolist()
    if nc == 0:
        return dict.fromkeys(METRICS)
    cosine = None if nx == 0 else 1.0 - max(-1.0, min(1.0, dot / (nc * nx)))
    return dict(zip(METRICS, (cosine, delta / nc, nx / nc)))


class FRMProbe:
    def __init__(self, model, arm="native", healthy=None, references=None):
        if arm not in ARMS or (arm.startswith("cut_") and healthy not in ("rgb", "thermal")):
            raise ValueError("未知旁路或单向健康流")
        if len(model.backbone.FRMs) != 4:
            raise ValueError("需要CMX四阶段FRM")
        self.model, self.arm, self.healthy = model, arm, healthy
        self.references = references
        self.features, self.drift, self.handles = {}, [], []

    def hook(self, stage):
        def callback(module, inputs, outputs):
            if len(inputs) != 2 or not isinstance(outputs, tuple) or len(outputs) != 2:
                raise ValueError("FRM接口与双流返回值不符")
            effective = list(outputs)
            count = 2 if self.arm.endswith("s12") else 1
            if self.arm != "native" and stage < count:
                if self.arm.startswith("bypass"):
                    effective = list(inputs)
                else:
                    k = 0 if self.healthy == "rgb" else 1
                    effective[k] = inputs[k]  # reverse direction retains original FRM output
            for position, pair in (("pre", inputs), ("post", effective)):
                for k, stream in enumerate(("rgb", "thermal")):
                    key = (stage + 1, position, stream)
                    tensor = pair[k]
                    if self.references is None:
                        self.features[key] = tensor.detach().clone()
                    elif stream == self.healthy:
                        for reference_name, features in self.references.items():
                            self.drift.append({"stage": stage + 1, "position": position, "stream": stream,
                                               "reference": reference_name, **feature_metrics(tensor, features[key])})
            return tuple(effective)
        return callback

    def __enter__(self):
        try:
            for stage, module in enumerate(self.model.backbone.FRMs):
                self.handles.append(module.register_forward_hook(self.hook(stage)))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *unused):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def predict(model, a, b):
    logits = model(a, b)
    if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise FloatingPointError("诊断必须得到有限FP32 logits")
    if logits.shape != (1, 9, *a.shape[-2:]):
        raise ValueError("输出分辨率或类别数量错误")
    return logits.argmax(1)[0].cpu().numpy()


def events(gt, native, alternative):
    valid = (gt >= 0) & (gt < 9)
    return {"changed": int(((native != alternative) & valid).sum()),
            "corrected": int(((native != gt) & (alternative == gt) & valid).sum()),
            "harmed": int(((native == gt) & (alternative != gt) & valid).sum())}


@torch.inference_mode()
def evaluate_image(model, rgb, thermal, gt, protocol, sample_id, selected_cases, device):
    records, clean_features = [], {}
    a, b = make_inputs(rgb, thermal, protocol, sample_id)
    a, b = (torch.from_numpy(x[None]).to(device) for x in (a, b))
    for arm, healthy in profiles():
        profile = profile_name(arm, healthy)
        with FRMProbe(model, arm, healthy) as probe:
            pred = predict(model, a, b)
        clean_features[profile] = probe.features
        records.append({"kind": "clean", "arm": arm, "profile": profile, "condition": "clean", "severity": 0,
                        "damaged": "none", "healthy": healthy or "both",
                        "confusion_matrix": confusion(gt, pred, 9).tolist(), "drift": []})
    native_clean = clean_features["native"]
    for record in records:
        for key, tensor in clean_features[record["profile"]].items():
            stage, position, stream = key
            if record["healthy"] in ("both", stream):
                record["drift"].append({"stage": stage, "position": position, "stream": stream,
                    "reference": "native_clean", **feature_metrics(tensor, native_clean[key])})
    for condition, severity, damaged, healthy in selected_cases:
        x, y = make_inputs(rgb, thermal, protocol, sample_id, condition, severity)
        x, y = (torch.from_numpy(t[None]).to(device) for t in (x, y))
        native_pred = None
        for arm in ARMS:
            profile = profile_name(arm, healthy)
            references = {"native_clean": native_clean, "matched_clean": clean_features[profile]}
            with FRMProbe(model, arm, healthy, references) as probe:
                pred = predict(model, x, y)
            if arm == "native":
                native_pred = pred
            records.append({"kind": "damaged", "arm": arm, "profile": profile, "condition": condition,
                "severity": severity, "damaged": damaged, "healthy": healthy,
                "confusion_matrix": confusion(gt, pred, 9).tolist(), "drift": probe.drift,
                "paired_events_vs_native": events(gt, native_pred, pred)})
    return {"sample_id": sample_id, "records": records}


class Accumulator:
    def __init__(self):
        self.rows, self.features = {}, {}
        self.sample_count = 0

    def add(self, image):
        self.sample_count += 1
        for record in image["records"]:
            key = tuple(record[k] for k in ("kind", "profile", "condition", "severity", "healthy"))
            if key not in self.rows:
                self.rows[key] = {k: record[k] for k in ("kind", "profile", "arm", "condition", "severity", "damaged", "healthy")}
                self.rows[key].update(hist=np.zeros((9, 9), np.int64), samples=0,
                                      paired_events_vs_native={k: 0 for k in ("changed", "corrected", "harmed")})
            target = self.rows[key]
            target["hist"] += np.asarray(record["confusion_matrix"], dtype=np.int64)
            target["samples"] += 1
            for k, value in record.get("paired_events_vs_native", {}).items():
                target["paired_events_vs_native"][k] += value
            for feature in record["drift"]:
                fkey = key + tuple(feature[k] for k in ("reference", "stage", "position", "stream"))
                agg = self.features.setdefault(fkey, {"sum": np.zeros(3), "count": np.zeros(3, np.int64)})
                for i, metric in enumerate(METRICS):
                    value = feature[metric]
                    if value is not None:
                        if not np.isfinite(value):
                            raise ValueError("特征统计包含非有限值")
                        agg["sum"][i] += value
                        agg["count"][i] += 1

    def find(self, profile, condition, severity=0):
        values = [v for v in self.rows.values() if (v["profile"], v["condition"], v["severity"]) == (profile, condition, severity)]
        if len(values) != 1:
            raise ValueError(("统计单元不唯一", profile, condition, severity))
        return values[0]


def append_image(handle, image):
    handle.write(json.dumps({"payload": image, "payload_sha256": digest(image)}, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def resume_images(path, names, accumulator):
    if not path.exists():
        return 0
    valid_end, count = 0, 0
    with path.open("rb") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # Only an interrupted last write is discarded; complete malformed lines fail.
                break
            saved = json.loads(line)
            image = saved["payload"]
            if count >= len(names) or image["sample_id"] != names[count] or digest(image) != saved["payload_sha256"]:
                raise ValueError("逐图证据顺序、内容或SHA不符，拒绝恢复")
            accumulator.add(image)
            count += 1
            valid_end = f.tell()
    if path.stat().st_size != valid_end:
        with path.open("r+b") as f:
            f.truncate(valid_end)
    return count


def baseline_expectations(path, identity, names, preview):
    if not path:
        return {}
    report = read_json(path)
    old = report["identity"]
    for key in ("checkpoint_sha256", "manifest_sha256", "protocol_sha256"):
        if old.get(key) != identity[key]:
            raise ValueError("既有val报告与本轮身份不符: " + key)
    inference = old.get("inference", {"scales": [1.0], "horizontal_flip": False})
    if old["split"] != "val" or old["precision"] != "fp32" or inference["scales"] != [1.0] or inference["horizontal_flip"]:
        raise ValueError("基准报告必须是val、FP32、单尺度、不翻转")
    result = {}
    for row in report["conditions"]:
        key = row["condition"], row["severity"]
        if preview:
            per_image = {r["sample_id"]: r["confusion_matrix"] for r in row["per_image"]}
            result[key] = sum((np.asarray(per_image[n], np.int64) for n in names), np.zeros((9, 9), np.int64))
        else:
            if row["sample_count"] != len(names):
                raise ValueError("val样本数与基准报告不一致")
            result[key] = np.asarray(row["groups"]["overall"]["mIoU9"]["confusion_matrix"], np.int64)
    if ("clean", 0) not in result:
        raise ValueError("基准报告没有clean混淆矩阵")
    return result


@torch.inference_mode()
def clean_preflight(model, root, names, protocol, device):
    hist = np.zeros((9, 9), np.int64)
    for index, name in enumerate(names):
        rgb, thermal, gt = load_pair(root, name)
        a, b = make_inputs(rgb, thermal, protocol, name)
        a, b = (torch.from_numpy(t[None]).to(device) for t in (a, b))
        hist += confusion(gt, predict(model, a, b), 9)
        if (index + 1) % 50 == 0:
            print(f"[原模型Clean复现] {index+1}/{len(names)}", flush=True)
    return hist


def feature_rows(accumulator):
    rows = []
    for key, value in accumulator.features.items():
        base = accumulator.rows[key[:5]]
        reference, stage, position, stream = key[5:]
        row = {k: base[k] for k in ("kind", "arm", "profile", "condition", "severity", "damaged", "healthy")}
        row.update(reference=reference, stage=stage, position=position, stream=stream, sample_count=base["samples"])
        for i, metric in enumerate(METRICS):
            row[metric] = float(value["sum"][i] / value["count"][i]) if value["count"][i] else None
            row[metric + "_valid_images"] = int(value["count"][i])
        rows.append(row)
    return rows


def segmentation_rows(accumulator, class_names):
    result = []
    clean_native = 100 * score(accumulator.find("native", "clean")["hist"])["mIoU"]
    for base in accumulator.rows.values():
        metrics = score(base["hist"])
        value = 100 * metrics["mIoU"]
        clean_arm = 100 * score(accumulator.find(base["profile"], "clean")["hist"])["mIoU"]
        native = 100 * score(accumulator.find("native", base["condition"], base["severity"])["hist"])["mIoU"]
        row = {k: base[k] for k in ("kind", "arm", "profile", "condition", "severity", "damaged", "healthy")}
        row.update(sample_count=base["samples"], mIoU9_percent=value,
                   present_GT_mIoU_percent=100*metrics["present_GT_mIoU"], delta_vs_native_pp=value-native,
                   own_clean_mIoU9_percent=clean_arm, clean_delta_vs_native_pp=clean_arm-clean_native,
                   damage_vs_own_clean_pp=value-clean_arm,
                   clean_adjusted_rebound_pp=(value-native)-(clean_arm-clean_native),
                   **base["paired_events_vs_native"])
        for name, iou in zip(class_names, metrics["IoU_per_class"]):
            row["IoU_" + name + "_percent"] = 100 * iou
        result.append((row, metrics))
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(out, acc, meta, identity, selected_cases, preflight_hist, audit, seconds):
    segmentation = segmentation_rows(acc, meta["class_names"])
    features = feature_rows(acc)
    write_csv(out / "segmentation.csv", [row for row, _ in segmentation])
    write_csv(out / "feature_drift.csv", features)
    write_json(out / "source_report.json", {"protocol": "cmx_early_contamination_val_v1", "identity": identity,
        "sample_count": acc.sample_count, "preview_only": bool(identity["limit"]), "elapsed_seconds": seconds,
        "class_names": meta["class_names"], "clean_preflight": score(preflight_hist), "state_audit": audit,
        "segmentation": [{"comparison": row, "metrics": metrics} for row, metrics in segmentation],
        "feature_drift": features, "per_image_evidence": "per_image.jsonl",
        "per_image_evidence_sha256": sha256(out / "per_image.jsonl"),
        "notes": ["Feature metrics are equal-image means on flattened features, without GT-based feature selection.",
                  "native_clean: same-image original-model Clean; matched_clean: same-image same-intervention Clean.",
                  "Undefined zero-norm metrics are null with separate valid-image counts.",
                  "FFM is unchanged. Reduced drift alone does not establish segmentation benefit.",
                  "clean_adjusted_rebound_pp is a difference of mIoU differences, not proof of real-world causality."]})
    index = {(row["profile"], row["condition"], row["severity"]): row for row, _ in segmentation}
    f_index = {(r["profile"],r["condition"],r["severity"],r["reference"],r["stage"],r["position"],r["stream"]):r for r in features}
    lines = [f"数据集：MFNet；划分：val；样本：{acc.sample_count}；预览：{bool(identity['limit'])}",
             "固定权重、FP32、原分辨率、单尺度不翻转；参数更新0、BN更新0；FFM保留。",
             "原模型Clean及既有退化混淆矩阵均与基准报告逐项核验；新增黑图/位移无既有对照。",
             "特征：逐图整幅展平的余弦距离、相对L2、范数比，再对图像等权平均。零范数未定义项单列有效计数。",
             "两套参照：原模型同图Clean；同干预同图Clean。旁路自己的Clean变化不混称输入损伤。",
             "额外T原始黑图=像素0再归一化；T位移=向右4px、边缘复制；GT不变。", "",
             "Clean对照 / mIoU9(%) / 相对原Clean(百分点)"]
    for row, _ in segmentation:
        if row["kind"] == "clean":
            lines.append(f"{row['profile']} / {row['mIoU9_percent']:.4f} / {row['clean_delta_vs_native_pp']:+.4f}")
    lines += ["", "受损条件 / 等级 / 健康流 / 原模型mIoU9(%) / 双旁路S1增益 / 双旁路S1/2增益 / 单向S1增益 / 单向S1/2增益（百分点）"]
    for condition, severity, damaged, healthy in selected_cases:
        native = index[("native",condition,severity)]
        gains = [index[(profile_name(arm,healthy),condition,severity)]["delta_vs_native_pp"] for arm in ARMS[1:]]
        lines.append(f"{condition} / {severity} / {healthy} / {native['mIoU9_percent']:.4f} / " + " / ".join(f"{v:+.4f}" for v in gains))
    lines += ["", "原模型健康流相对L2：条件 / 等级 / S1前,后 / S2前,后 / S3前,后 / S4前,后（原Clean参照）"]
    def fmt(value):
        return "未定义" if value is None else f"{value:.6f}"
    for condition, severity, damaged, healthy in selected_cases:
        pairs=[]
        for stage in range(1,5):
            values=[f_index[("native",condition,severity,"native_clean",stage,pos,healthy)]["relative_l2"] for pos in ("pre","post")]
            pairs.append(",".join(fmt(v) for v in values))
        lines.append(f"{condition} / {severity} / " + " / ".join(pairs))
    lines += ["", "旁路联合判读：条件 / 等级 / 干预 / mIoU增益 / Clean代价 / 扣除Clean变化后的增益(百分点) / S4后L2变化(原Clean参照,同干预Clean参照)"]
    for condition, severity, damaged, healthy in selected_cases:
        for arm in ARMS[1:]:
            profile=profile_name(arm,healthy); row=index[(profile,condition,severity)]
            deltas=[]
            for ref in ("native_clean","matched_clean"):
                original=f_index[("native",condition,severity,ref,4,"post",healthy)]["relative_l2"]
                changed=f_index[(profile,condition,severity,ref,4,"post",healthy)]["relative_l2"]
                deltas.append(None if original is None or changed is None else changed-original)
            lines.append(f"{condition} / {severity} / {profile} / {row['delta_vs_native_pp']:+.4f} / {row['clean_delta_vs_native_pp']:+.4f} / {row['clean_adjusted_rebound_pp']:+.4f} / " + ",".join(fmt(v) for v in deltas))
    lines += ["", "L2变化为负表示漂移降低；余弦距离与范数比及各阶段完整数字见feature_drift.csv。",
              "漂移降低但分割不反弹，只能说明表征变化，不足以证明有害早期污染。反弹还需结合Clean代价、逐类IoU和配对修对/损害像素判断。",
              "单向旁路仅阻断指定FRM的直接坏→好加法，反方向与FFM仍然存在；旁路结果不是训练后新方法成绩。",
              f"耗时：{seconds:.1f}秒；COMPLETE"]
    (out/"source_summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines[:6]+lines[7:7+len(profiles())+1]),flush=True)
    print(f"完整结果：{out / 'source_summary.txt'}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--baseline-report",required=True,help="既有val18的source_report.json，用于原模型混淆矩阵逐项复现")
    p.add_argument("--output",required=True)
    p.add_argument("--split",choices=["val"],default="val")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--severity-levels",nargs="+",type=int,choices=[1,2,3],default=[1,2,3])
    p.add_argument("--limit",type=int,default=0,help="只读前N张预览，所有输出标记preview_only")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--verify-data",action="store_true")
    args=p.parse_args()
    if args.limit<0 or len(set(args.severity_levels))!=len(args.severity_levels):
        p.error("limit不能为负，等级不允许重复")
    levels=sorted(args.severity_levels)
    root=Path(__file__).resolve().parent
    meta=manifest(args.data); protocol=read_json(root/"protocols/robust_v1.json")
    if meta["dataset"]!="mfnet" or len(meta["class_names"])!=9 or len(meta["splits"]["val"])!=392:
        raise ValueError("本诊断只接受既定MFNet val392协议")
    names=meta["splits"]["val"][:args.limit or None]
    if args.verify_data:
        verify_files(args.data,meta,["val"])
    snapshot=read_json(root/"vendor/cmx_snapshot.json")
    for name,expected in snapshot["files"].items():
        if sha256(root/"vendor/cmx"/name)!=expected:
            raise ValueError("vendor原版文件已变化："+name)
    selected_cases=cases(levels)
    identity={"protocol":"cmx_early_contamination_val_v1","checkpoint_sha256":sha256(args.checkpoint),
        "manifest_sha256":meta["manifest_sha256"],"protocol_sha256":digest(protocol),
        "code_sha256":code_identity(),"baseline_report_sha256":sha256(args.baseline_report),
        "split":"val","limit":args.limit,"cases":[list(c) for c in selected_cases],"arms":list(ARMS),
        "precision":"fp32","torch":str(torch.__version__),"device_type":torch.device(args.device).type,
        "inference":{"scales":[1.0],"horizontal_flip":False,"resolution":"native","TF32":False},
        "feature_metric_definition":"per-image flattened cosine distance; Frobenius relative L2; Frobenius norm ratio; equal-image mean",
        "feature_references":["native_clean","matched_clean"],
        "extra_thermal_inputs":{"raw_black":"raw pixel 0 then normalize","shift_4px":"right 4, replicate left edge; no wrap"}}
    expected=baseline_expectations(args.baseline_report,identity,names,bool(args.limit))
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):
        if not args.resume or not (out/"identity.json").exists() or read_json(out/"identity.json")!=identity:
            raise ValueError("输出目录已有内容或身份不匹配；仅相同身份可--resume")
    out.mkdir(parents=True,exist_ok=True);write_json(out/"identity.json",identity)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.manual_seed(protocol["seed"])
    model=build_model(9);load_segmentation(model,args.checkpoint);model.to(args.device).eval()
    before=model_state_sha(model)
    hooks_before=[len(module._forward_hooks) for module in model.backbone.FRMs]
    began=time.perf_counter();acc=Accumulator(); preflight_hist=None
    try:
        preflight_hist=clean_preflight(model,args.data,names,protocol,args.device)
        if not np.array_equal(preflight_hist,expected[("clean",0)]):
            raise ValueError("原模型Clean混淆矩阵未逐项复现既有val报告，停止干预")
        print(f"Clean混淆矩阵逐项复现：{100*score(preflight_hist)['mIoU']:.4f}%",flush=True)
        journal=out/"per_image.jsonl"
        start=resume_images(journal,names,acc) if args.resume else 0
        print(f"默认19种受损输入；当前{len(selected_cases)}种×5种干预，每图另有7次Clean对照；已恢复{start}/{len(names)}张",flush=True)
        with journal.open("a",encoding="utf-8",newline="\n") as f:
            for i,name in enumerate(names[start:],start):
                rgb,thermal,gt=load_pair(args.data,name)
                image=evaluate_image(model,rgb,thermal,gt,protocol,name,selected_cases,args.device)
                append_image(f,image);acc.add(image)
                print(f"[诊断] {i+1}/{len(names)} {name} elapsed={time.perf_counter()-began:.1f}s",flush=True)
        if acc.sample_count!=len(names):
            raise ValueError("逐图证据数量不完整")
        # Native hooks must leave every original v1 condition unchanged, not just Clean.
        native_keys={("clean",0)}|{(c,s) for c,s,_,_ in selected_cases if (c,s) in expected}
        for condition,severity in native_keys:
            if not np.array_equal(acc.find("native",condition,severity)["hist"],expected[(condition,severity)]):
                raise ValueError(f"原模型{condition}/{severity}混淆矩阵与既有val报告不同")
    except BaseException as exc:
        write_json(out/"state_audit.json",{"before":before,"after":model_state_sha(model),
            "parameter_updates":0,"BN_updates":0,"status":"failed","error":str(exc),
            "FRM_hooks_restored":[len(m._forward_hooks) for m in model.backbone.FRMs]==hooks_before})
        raise
    after=model_state_sha(model)
    hooks_ok=[len(m._forward_hooks) for m in model.backbone.FRMs]==hooks_before
    audit={"before":before,"after":after,"parameter_updates":0,"BN_updates":0,
           "FRM_hooks_restored":hooks_ok,"all_modules_eval":not any(m.training for m in model.modules()),
           "baseline_native_confusion_matrices_matched":len(native_keys),"status":"passed"}
    if before!=after or not hooks_ok or not audit["all_modules_eval"]:
        audit["status"]="failed";write_json(out/"state_audit.json",audit)
        raise RuntimeError("模型状态或FRM hook未恢复")
    write_json(out/"state_audit.json",audit)
    write_report(out,acc,meta,identity,selected_cases,preflight_hist,audit,time.perf_counter()-began)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
