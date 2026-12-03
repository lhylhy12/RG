"""在 CUDA 设备选择和 NCCL 初始化之前检查启动参数；不依赖 PyTorch。"""
from pathlib import Path

from .common import manifest, read_json


def validate_startup(config_path, data_root, pretrained, *, world_size, local_rank,
                     device_count, local_world_size=None):
    local_world_size = world_size if local_world_size is None else local_world_size
    problems = []
    if world_size < 1 or local_world_size < 1:
        problems.append("进程数必须大于0")
    if device_count < 1:
        problems.append("没有可用的CUDA GPU；本入口需要服务器CUDA环境")
    elif local_world_size > device_count:
        problems.append(
            f"当前只可见 {device_count} 张GPU，却在本机启动 {local_world_size} 个进程。"
            "三卡请使用 CUDA_VISIBLE_DEVICES=0,1,2 和 --nproc_per_node=3；"
            "单卡请使用 CUDA_VISIBLE_DEVICES=0 和 --nproc_per_node=1。")
    elif local_rank < 0 or local_rank >= min(local_world_size, device_count):
        problems.append(f"LOCAL_RANK={local_rank} 超出本机可见GPU/进程范围")
    required = [("配置", Path(config_path)), ("预训练权重", Path(pretrained)),
                ("数据清单", Path(data_root) / "manifest.json")]
    for label, path in required:
        if not path.is_file():
            problems.append(f"缺少{label}：{path.resolve()}")
    for folder in ["RGB", "Thermal", "Label"]:
        path = Path(data_root) / folder
        if not path.is_dir():
            problems.append(f"缺少整理后的数据目录：{path.resolve()}")
    if problems:
        if any(not (Path(data_root) / name).exists() for name in ["manifest.json", "RGB", "Thermal", "Label"]):
            problems.append("--data 必须指向完整整理后的数据集根目录（包含manifest.json、RGB、Thermal、Label），"
                            "不是原始RGBA数据目录。相对路径以当前终端目录为基准；可改用正确的绝对路径。"
                            "请复制完整准备数据或先执行prepare_data.py；不要手工伪造manifest.json。")
        raise ValueError("启动前检查失败（尚未选择CUDA设备或初始化NCCL）：\n- " + "\n- ".join(problems))
    cfg, meta = read_json(config_path), manifest(data_root)
    batch = cfg.get("global_batch")
    if not isinstance(batch, int) or batch < 1 or batch % world_size:
        raise ValueError(f"global_batch={batch} 必须为正整数并能被 world_size={world_size} 整除；禁止默默取整")
    if cfg["dataset"] != meta["dataset"] or cfg["classes"] != len(meta["class_names"]):
        raise ValueError("配置与数据集不匹配")
    return cfg, meta
