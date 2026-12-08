"""Evaluate a fixed RGF-CMX checkpoint on clean/RGB-only/Thermal-only."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from rgbt.common import manifest, read_json, write_json
from rgbt.model import build_model
from rgbt.rgf_eval import CONDITIONS, GROUPS, evaluate


def main(model_kind='rgf_cmx'):
    model_name = 'M4-B' if model_kind == 'm4b_cmx' else 'RGF-CMX'
    p = argparse.ArgumentParser(description=f'Evaluate a fixed {model_name} checkpoint on clean/RGB-only/Thermal-only.')
    p.add_argument('--data', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    meta = manifest(args.data)
    if meta['dataset'] != 'mfnet' or len(meta['class_names']) != 9:
        raise ValueError('MFNet9 only')
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new output directory')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = saved['run']['config']
    if cfg.get('model') != model_kind:
        raise ValueError(f'Expected a {model_kind} checkpoint')
    if cfg.get('nckd') is not None:
        model_name += '+NCKD'
    allow_tf32 = bool(cfg.get('allow_tf32', True))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = True
    model = build_model(9, kind=model_kind)
    model.load_state_dict({k.removeprefix('module.'): v for k, v in saved['model'].items()}, strict=True)
    epoch = saved['epoch']
    del saved
    model.to(args.device).eval()
    protocol = read_json(ROOT / 'protocols/robust_v1.json')
    scores = evaluate(model, args.data, meta, protocol, args.split, args.device)
    rows = []
    for group in GROUPS:
        for condition in (*CONDITIONS, 'missing_only_mean'):
            metric = scores['missing_only_mean'][group] if condition == 'missing_only_mean' else scores['conditions'][condition][group]['mIoU']
            rows.append({'group': group, 'condition': condition,
                         'mIoU_percent': None if metric is None else metric * 100})
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'missing_eval_summary.json', {'checkpoint': str(Path(args.checkpoint).resolve()),
        'model': model_name, 'data_root': str(Path(args.data).resolve()),
        'training_distillation': cfg.get('nckd'),
        'epoch': epoch, 'split': args.split, 'precision': 'fp32', 'allow_tf32': allow_tf32,
        'color_order': 'BGR', 'scales': [1.0], 'flip': False,
        'evaluation': 'Reuse independent per-modality features in eval mode for three equivalent branch predictions',
        'selection': 'Explicit fixed checkpoint; no automatic test selection',
        'manifest_sha256': meta['manifest_sha256'], 'class_names': meta['class_names'],
        **scores, 'summary': rows})
    with (out / 'missing_eval_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f'{model_name} / {args.split} / epoch {epoch} / FP32 / TF32={allow_tf32} / BGR / native SS / no flip']
    for row in rows:
        value = row['mIoU_percent']
        lines.append(f"{row['group']} / {row['condition']} / " + ('NA' if value is None else f'{value:.4f}'))
    lines.append('COMPLETE')
    (out / 'source_summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
