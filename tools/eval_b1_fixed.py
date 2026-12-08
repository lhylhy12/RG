"""Evaluate a specified B1 checkpoint; the primary comparison uses fixed ep500."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from rgbt.b1_models import build_b1_model
from rgbt.common import manifest, read_json, sha256, write_json
from rgbt.rgf_eval import CONDITIONS, GROUPS, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'checkpoint', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--split', choices=('val', 'test'), required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--smoke-limit', type=int, default=0)
    args = p.parse_args()
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new evaluation directory')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    run, epoch = saved['run'], saved['epoch']
    cfg = run['config']
    meta = manifest(args.data)
    if meta['manifest_sha256'] != run['manifest_sha256']:
        raise ValueError('Evaluation data differs from training manifest')
    if args.split == 'test' and not args.smoke_limit and (run['smoke_only'] or epoch != cfg['epochs']):
        raise ValueError('Full test evaluation requires the fixed final formal checkpoint')
    torch.backends.cuda.matmul.allow_tf32 = cfg['allow_tf32']
    torch.backends.cudnn.allow_tf32 = cfg['allow_tf32']
    torch.backends.cudnn.benchmark = cfg['cudnn_benchmark']
    model = build_b1_model(cfg['model'], cfg['classes'])
    model.load_state_dict(saved['model'], strict=True)
    del saved
    model.to(args.device).eval()
    protocol = read_json(ROOT / 'protocols/robust_v1.json')
    scores = evaluate(model, args.data, meta, protocol, args.split, args.device, limit=args.smoke_limit)
    rows = []
    for group in GROUPS:
        for condition in (*CONDITIONS, 'missing_only_mean'):
            value = scores['missing_only_mean'][group] if condition == 'missing_only_mean' else scores['conditions'][condition][group]['mIoU']
            rows.append({'group': group, 'condition': condition,
                         'mIoU_percent': None if value is None else value * 100})
    write_json(out / 'missing_eval_summary.json', {'model': cfg['model'], 'epoch': epoch,
        'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_sha256': sha256(args.checkpoint),
        'manifest_sha256': meta['manifest_sha256'], 'class_names': meta['class_names'],
        'split': args.split, 'selection': 'fixed-final', 'partial_evaluation': bool(args.smoke_limit),
        'smoke_checkpoint': run['smoke_only'], 'precision': 'fp32', 'allow_tf32': cfg['allow_tf32'],
        'color_order': 'BGR', 'scales': [1.], 'flip': False, **scores, 'summary': rows})
    with (out / 'missing_eval_summary.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(json.dumps(row), flush=True)
    print('SMOKE_COMPLETE' if args.smoke_limit else 'COMPLETE', flush=True)


if __name__ == '__main__':
    import json
    main()
