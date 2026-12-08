"""Run fixed val/test evaluations sequentially; resume completed summaries only."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'checkpoint', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    for split in ('val', 'test'):
        output = Path(args.output) / split
        summary = output / 'missing_eval_summary.json'
        if summary.exists():
            value = json.loads(summary.read_text(encoding='utf-8'))
            if (value['checkpoint'] != str(Path(args.checkpoint).resolve())
                    or value['split'] != split or value['partial_evaluation']):
                raise ValueError('Existing summary belongs to a different or partial evaluation')
            print(f'Existing completed {split} evaluation retained', flush=True)
            continue
        subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('eval_m4b_staged.py')),
                        '--data', args.data, '--checkpoint', args.checkpoint,
                        '--split', split, '--output', str(output)], check=True)


if __name__ == '__main__':
    main()
