"""保留 vendor 模型结构；对加载覆盖率进行强制校验，防止 silent strict=False。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from .common import sha256


PROJECT = Path(__file__).resolve().parents[1]


def state_dict_from_checkpoint(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    for key in ["model", "state_dict"]:
        if isinstance(raw, dict) and key in raw:
            raw = raw[key]
            break
    if not isinstance(raw, dict) or not raw or not all(isinstance(x, torch.Tensor) for x in raw.values()):
        raise ValueError("不支持的权重格式；必须为纯 tensor state_dict，或 model/state_dict 包装")
    return {k.removeprefix("module."): v for k, v in raw.items()}


def build_model(classes, sync_bn=False, kind="cmx", nckd=None):
    if nckd is not None and kind != "m4b_cmx":
        raise ValueError('NCKD currently supports M4-B only')
    if kind == "m4b_cmx":
        from .m4b_cmx import M4B_CMX
        model = M4B_CMX(classes, nckd=nckd)
        return nn.SyncBatchNorm.convert_sync_batchnorm(model) if sync_bn else model
    if kind == "rgf_cmx":
        from .rgf_cmx import RGF_CMX
        return RGF_CMX(classes)
    if kind != "cmx":
        raise ValueError(f"Unknown model: {kind}")
    sys.path.insert(0, str(PROJECT / "vendor" / "cmx"))
    from models.builder import EncoderDecoder
    norm = nn.SyncBatchNorm if sync_bn else nn.BatchNorm2d
    cfg = SimpleNamespace(backbone="mit_b2", decoder="MLPDecoder", decoder_embed_dim=512,
                          num_classes=classes, pretrained_model=None, bn_eps=1e-3, bn_momentum=0.1)
    return EncoderDecoder(cfg, criterion=nn.CrossEntropyLoss(ignore_index=255), norm_layer=norm)


def load_imagenet(model, path):
    raw = state_dict_from_checkpoint(path)
    target = model.backbone.state_dict()
    primary = ("patch_embed", "block", "norm")
    required = {k for k in target if k.startswith(primary)}
    if not required:
        raise ValueError("未识别到MiT主编码器权重键")
    if not required <= set(raw):
        raise ValueError(f"预训练格式不兼容，缺失 {len(required - set(raw))} 个主编码器键，例如 {sorted(required - set(raw))[:5]}。不要直接重命名 Hugging Face 权重。")
    mapped = {}
    for k in sorted(required):
        for name in [k, "extra_" + k]:
            if name not in target or raw[k].shape != target[name].shape:
                raise ValueError(f"预训练 shape 不符: {name}")
            mapped[name] = raw[k]
    encoder_keys = {k for k in target if k.startswith(primary + tuple("extra_" + p for p in primary))}
    if encoder_keys != set(mapped):
        raise ValueError(f"双编码器映射不完整: 未映射={sorted(encoder_keys - set(mapped))}, 多余={sorted(set(mapped) - encoder_keys)}")
    preserved_keys = set(target) - set(mapped)
    unrecognized = {k for k in preserved_keys if not k.startswith(("FRMs.", "FFMs."))}
    if unrecognized:
        raise ValueError(f"发现未声明的非预训练状态: {sorted(unrecognized)}")
    # 旧的partial load无版本元数据时，BatchNorm会自动补num_batches_tracked，
    # 因而load_state_dict返回的missing_keys不等于简单集合差，不能据此判断覆盖失败。
    # 保留融合层刚初始化的完整状态与_metadata，再覆盖两路编码器，以strict=True加载。
    preserved = {k: target[k].detach().clone() for k in preserved_keys}
    target.update(mapped)
    result = model.backbone.load_state_dict(target, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"完整状态加载异常: missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    loaded = model.backbone.state_dict()
    for key, value in mapped.items():
        if not torch.equal(loaded[key], value):
            raise ValueError(f"加载值不一致: {key}")
    for key, value in preserved.items():
        if not torch.equal(loaded[key], value):
            raise ValueError(f"融合层初始化状态被改变: {key}")
    return {"path": str(path), "sha256": sha256(path), "primary_keys": len(required),
            "loaded_keys_both_streams": len(mapped), "new_fusion_keys": sorted(preserved_keys),
            "strict_complete_state_load": True, "fusion_initialization_unchanged": True,
            "preserved_BN_counter_keys": sorted(k for k in preserved_keys if k.endswith(".num_batches_tracked")),
            "ignored_imagenet_classifier_keys": sorted(set(raw) - required)}


def load_segmentation(model, path):
    value = state_dict_from_checkpoint(path)
    model.load_state_dict(value, strict=True)
    return {"sha256": sha256(path), "loaded_keys": len(value), "strict": True}


def parameter_groups(model, weight_decay):
    decay, no_decay = [], []
    norm_ids = {id(p) for module in model.modules() if isinstance(module, (nn.LayerNorm, nn.BatchNorm2d,
                nn.SyncBatchNorm, nn.GroupNorm, nn.BatchNorm1d)) for p in module.parameters(recurse=False)}
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if name.endswith(".bias") or id(p) in norm_ids else decay).append(p)
    if {id(p) for p in decay + no_decay} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("优化器参数覆盖不完整")
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
