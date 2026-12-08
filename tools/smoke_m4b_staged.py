"""Exercise the actual two-GPU training/evaluation entry points with two steps."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'pretrained', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    code = Path(__file__).resolve().parents[1]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    modes = ('phase0_rgb', 'phase0_thermal', 'df_freeze', 'asym_freeze_r', 'sym_unfreeze', 'ce_continue')
    records = []
    for mode in modes:
        epochs = 200 if mode.startswith('phase0_') else 100
        cfg = json.loads((code / 'configs' / f'mfnet_m4b_{mode}_full_{epochs}.json').read_text(encoding='utf-8'))
        cfg.update(epochs=1, warmup_epochs=0, phase0_epochs=1,
                   purpose='SMOKE ONLY, two updates; not an experiment score')
        config_path = output / f'{mode}_smoke.json'
        config_path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
        destination = output / mode
        command = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone',
                   '--nnodes=1', '--nproc_per_node=2', str(code / 'train_m4b_staged.py'),
                   '--config', str(config_path), '--data', args.data, '--pretrained', args.pretrained,
                   '--output', str(destination), '--benchmark-epochs', '1', '--max-steps', '2']
        if not mode.startswith('phase0_'):
            command += ['--rgb-source', str(output / 'phase0_rgb/last.pth'),
                        '--thermal-source', str(output / 'phase0_thermal/last.pth')]
        print(f'SMOKE START {mode}', flush=True)
        with (output / f'{mode}.log').open('w', encoding='utf-8') as stream:
            subprocess.run(command, cwd=code, stdout=stream, stderr=subprocess.STDOUT, check=True)
        eval_command = [sys.executable, '-B', str(code / 'tools/eval_m4b_staged.py'),
                        '--data', args.data, '--checkpoint', str(destination / 'last.pth'),
                        '--split', 'val', '--limit', '2', '--output', str(destination / 'eval_smoke')]
        env = os.environ.copy()
        # The eval subprocess needs only the first physical GPU selected for this smoke.
        env['CUDA_VISIBLE_DEVICES'] = env.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')[0]
        with (output / f'{mode}_eval.log').open('w', encoding='utf-8') as stream:
            subprocess.run(eval_command, cwd=code, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        summary = json.loads((destination / 'timing_summary.json').read_text(encoding='utf-8'))
        assert summary['benchmark_only'] and summary['records'][0]['steps'] == 2
        records.append({'mode': mode, 'passed': True, 'training': summary})
        print(f'SMOKE PASS {mode}', flush=True)
    (output / 'smoke_summary.json').write_text(json.dumps({'all_passed': True,
        'not_experiment_results': True, 'records': records}, indent=2) + '\n', encoding='utf-8')
    print('ALL SIX REAL TWO-GPU TRAIN/EVAL SMOKES PASSED', flush=True)


if __name__ == '__main__':
    main()
