"""Evaluate a fixed final checkpoint; never select a model from test results."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from rgbt.common import manifest, read_json, write_json
from rgbt.m4b_staged import StagedM4B
from rgbt.staged_eval import evaluate_staged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'checkpoint', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--limit', type=int, default=0, help='Smoke only; partial evaluation is explicitly marked')
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new empty evaluation output directory')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg, meta = saved['run']['config'], manifest(args.data)
    if saved['run']['manifest_sha256'] != meta['manifest_sha256']:
        raise ValueError('Evaluation dataset differs from training dataset')
    if saved['run']['benchmark_only'] and not args.limit:
        raise ValueError('Benchmark checkpoint is not a formal experiment result')
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get('allow_tf32', True))
    torch.backends.cudnn.allow_tf32 = bool(cfg.get('allow_tf32', True))
    model = StagedM4B(cfg['stage_mode'], cfg['classes'])
    model.load_state_dict(saved['model'], strict=True)
    epoch, run, frozen = saved['epoch'], saved['run'], saved.get('frozen_check')
    del saved
    if not args.limit and epoch != cfg['epochs']:
        raise ValueError('Formal staged evaluation requires the fixed final epoch')
    model.to(args.device).eval()
    protocol = read_json(Path(__file__).resolve().parents[1] / 'protocols/robust_v1.json')
    scores = evaluate_staged(model, args.data, meta, protocol, args.split, args.device, args.limit)
    rows = []
    for group in ('overall', 'day', 'night'):
        for condition, values in scores['conditions'].items():
            value = values[group]['mIoU']
            rows.append({'group': group, 'condition': condition,
                         'mIoU_percent': None if value is None else value * 100})
        if 'missing_only_mean' in scores:
            value = scores['missing_only_mean'][group]
            rows.append({'group': group, 'condition': 'missing_only_mean',
                         'mIoU_percent': None if value is None else value * 100})
    write_json(out / 'missing_eval_summary.json', {
        'model': 'M4-B staged', 'stage_mode': model.mode, 'epoch': epoch,
        'split': args.split, 'checkpoint': str(Path(args.checkpoint).resolve()),
        'checkpoint_selection': 'fixed_final', 'partial_evaluation': bool(args.limit),
        'limit': args.limit, 'precision': 'fp32', 'allow_tf32': cfg['allow_tf32'],
        'color_order': 'BGR', 'scales': [1.0], 'flip': False,
        'class_names': meta['class_names'], 'frozen_check': frozen,
        'phase0_sources': run['phase0_sources'], **scores, 'summary': rows})
    with (out / 'missing_eval_summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('group', 'condition', 'mIoU_percent'))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f'M4-B / {model.mode} / {args.split} / final epoch {epoch} / partial={bool(args.limit)}']
    for row in rows:
        value = row['mIoU_percent']
        lines.append(f'{row["group"]} / {row["condition"]} / ' + ('NA' if value is None else f'{value:.4f}'))
    lines.append('COMPLETE')
    (out / 'source_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
