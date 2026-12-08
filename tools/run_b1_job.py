"""Run one isolated training job, then evaluate its fixed-final val and test."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbt.common import read_json, write_json

WORKSPACE = Path('/home/data/disk3/lhy/RGBT')


def inside_workspace(value):
    path = Path(value).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()):
        raise ValueError('Path outside the authorized workspace: ' + str(path))
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'data', 'pretrained', 'output', 'gpus'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--resume')
    args = p.parse_args()
    inside_workspace(ROOT)
    out, config, data, pretrained = (inside_workspace(x) for x in
                                    (args.output, args.config, args.data, args.pretrained))
    gpus = [int(x) for x in args.gpus.split(',')]
    if len(gpus) != 2 or len(set(gpus)) != 2:
        raise ValueError('Each main job uses two distinct GPUs')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'job_status.json').exists() and not args.resume:
        raise ValueError('Job already recorded; do not launch it twice')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.gpus, PYTHONPATH=str(ROOT),
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1')
    state = {'pid': os.getpid(), 'gpus': gpus, 'code_directory': str(ROOT),
             'output': str(out), 'selection': 'fixed_final', 'phase': 'starting'}
    commands = [('train', [sys.executable, '-B', '-m', 'torch.distributed.run',
                '--standalone', '--nproc_per_node=2', str(ROOT / 'train_b1_sample.py'),
                '--config', str(config), '--data', str(data), '--pretrained', str(pretrained),
                '--output', str(out)])]
    if args.resume:
        commands[0][1].extend(['--resume', str(inside_workspace(args.resume))])
    for split in ('val', 'test'):
        commands.append((split, [sys.executable, '-B', str(ROOT / 'tools/eval_b1_fixed.py'),
                         '--data', str(data), '--checkpoint', str(out / 'last.pth'),
                         '--split', split, '--output', str(out / 'evaluation' / split)]))
    for phase, command in commands:
        if phase != 'train':
            completed = read_json(out / 'training_status.json')
            if not completed['complete'] or completed['smoke_only']:
                raise ValueError('Training has not reached the formal final epoch')
        state.update(phase=phase, command=command)
        write_json(out / 'job_status.json', state)
        with (out / (phase + '.log')).open('a', encoding='utf8') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            state['child_pid'] = child.pid
            write_json(out / 'job_status.json', state)
            code = child.wait()
        state['exit_code'] = code
        if code:
            state['phase'] = 'failed_' + phase
            write_json(out / 'job_status.json', state)
            raise SystemExit(code)
    state['phase'] = 'completed'
    write_json(out / 'job_status.json', state)
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
