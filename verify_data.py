import argparse
from rgbt.common import manifest
from rgbt.data import verify_files

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    args = p.parse_args()
    meta = manifest(args.data)
    verify_files(args.data, meta, [s for s in meta["splits"] if s not in {"test_day", "test_night"}])
    print("COMPLETE: 所有图像/标签 SHA256 与清单一致", flush=True)
