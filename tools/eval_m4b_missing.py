"""Evaluate M4-B clean/RGB-only/Thermal-only on a fixed val/test checkpoint."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.eval_rgf_missing import main


if __name__ == '__main__':
    main(model_kind='m4b_cmx')
