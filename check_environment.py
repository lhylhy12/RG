"""训练前检查 Python、依赖导入、CUDA 和可见 GPU；不训练、不读取数据集。"""
import argparse
import importlib
import importlib.metadata
import platform
import sys

from rgbt.common import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--min-gpus", type=int, default=0)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.min_gpus < 0:
        parser.error("--min-gpus 不能为负数")
    report = {"python": platform.python_version(), "python_executable": sys.executable,
              "packages": {}, "errors": [], "training_updates": 0}
    expected = {"torch": ("torch", "2.5.1"), "torchvision": ("torchvision", "0.20.1"),
                "numpy": ("numpy", "1.26.4"), "Pillow": ("PIL", "11.3.0"), "timm": ("timm", "0.6.13")}
    loaded = {}
    for package, (module, version) in expected.items():
        try:
            loaded[package] = importlib.import_module(module)
            actual = importlib.metadata.version(package)
            report["packages"][package] = actual
            if actual.split("+")[0] != version:
                report["errors"].append(f"{package} 版本与配置不符：{actual}，预期 {version}")
        except Exception as exc:
            report["packages"][package] = "IMPORT_FAILED"
            report["errors"].append(f"{package} 导入失败：{type(exc).__name__}: {exc}")
    if "torch" in loaded:
        torch = loaded["torch"]
        cuda = torch.cuda.is_available()
        count = torch.cuda.device_count() if cuda else 0
        report.update(cuda_available=cuda, torch_cuda_version=torch.version.cuda, visible_gpu_count=count,
                      nccl_available=torch.distributed.is_nccl_available(), gpus=[])
        if args.require_cuda and not cuda:
            report["errors"].append("CUDA 不可用，请检查安装的PyTorch版本与服务器驱动")
        if count < args.min_gpus:
            report["errors"].append(f"只检测到 {count} 张可见GPU，至少需要 {args.min_gpus} 张")
        if args.min_gpus > 1 and not report["nccl_available"]:
            report["errors"].append("NCCL不可用，不能运行当前Linux多卡训练入口")
        if cuda:
            for index in range(count):
                try:
                    with torch.cuda.device(index):
                        # 真正执行一次CUDA运算，而不只检查驱动枚举。
                        value = (torch.ones(4, device=f"cuda:{index}") * 2).sum().item()
                        if value != 8:
                            raise RuntimeError("CUDA计算结果异常")
                    prop = torch.cuda.get_device_properties(index)
                    report["gpus"].append({"index": index, "name": prop.name,
                                           "total_memory_GiB": prop.total_memory / 1024**3,
                                           "cuda_operation_passed": True})
                except Exception as exc:
                    report["errors"].append(f"GPU {index} CUDA运算失败：{exc}")
    report["passed"] = not report["errors"]
    if args.output:
        write_json(args.output, report)
    print(f"Python: {report['python']}\nExecutable: {sys.executable}")
    for name, version in report["packages"].items():
        print(f"{name}: {version}")
    if "visible_gpu_count" in report:
        print(f"CUDA: {report['torch_cuda_version']}; visible GPUs: {report['visible_gpu_count']}; NCCL: {report['nccl_available']}")
        for gpu in report["gpus"]:
            print(f"GPU {gpu['index']}: {gpu['name']}, {gpu['total_memory_GiB']:.1f} GiB, CUDA operation passed")
    for error in report["errors"]:
        print(f"ERROR: {error}")
    print("COMPLETE" if report["passed"] else "FAILED: 环境尚未通过检查")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
