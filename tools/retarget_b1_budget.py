"""Audit and copy a B1 checkpoint into an explicitly shortened training budget.

Original outputs are preserved. Model/optimizer/RNG state is never reinitialized.
Only the trainer's LR lookup and its new schedule module may differ in runtime.
"""
import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from rgbt.common import digest, read_json, sha256, write_json
from rgbt.b1_schedule import learning_rate
from train_b1_sample import atomic_save, source_identity
from tools.run_b1_job import inside_workspace


def runtime_files(root):
    paths = [*root.glob('*.py'), *root.glob('rgbt/*.py'), *root.glob('vendor/cmx/**/*.py')]
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(paths)}


def source_identity_at(root):
    return digest({'runtime': digest(runtime_files(root)), 'tools': {
        name: sha256(root / 'tools' / name)
        for name in ('eval_b1_fixed.py', 'run_b1_job.py')}})


def check_transition(saved, cfg, old_code, new_code):
    old = saved['run']
    previous = old['config']
    if old['config_sha256'] != digest(previous):
        raise ValueError('Source config hash mismatch')
    if old['code_sha256'] != source_identity_at(old_code):
        raise ValueError('Source runtime differs from checkpoint')
    before, after = runtime_files(old_code), runtime_files(new_code)
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    allowed = {'train_b1_sample.py', 'rgbt/b1_schedule.py'}
    if changed - allowed:
        raise ValueError('Unexpected runtime changes: ' + str(sorted(changed - allowed)))
    for name in ('eval_b1_fixed.py', 'run_b1_job.py'):
        if sha256(old_code / 'tools' / name) != sha256(new_code / 'tools' / name):
            raise ValueError('Evaluation/supervisor changed: ' + name)
    permitted = {'epochs', 'protocol', 'purpose', 'lr_retarget'}
    delta = {k for k in previous.keys() | cfg.keys() if previous.get(k) != cfg.get(k)}
    if delta - permitted or 'lr_retarget' in previous:
        raise ValueError('Unexpected config changes: ' + str(sorted(delta)))
    change = cfg['lr_retarget']
    epoch = saved['epoch']
    if (change['original_epochs'] != previous['epochs'] or
            not epoch <= change['switch_epoch'] < cfg['epochs'] < previous['epochs']):
        raise ValueError('Invalid budget transition boundary')
    if old['smoke_only'] or saved['updates'] != epoch * old['steps_per_epoch']:
        raise ValueError('Only complete formal epoch checkpoints can be migrated')
    steps = old['steps_per_epoch']
    # The entire saved trajectory must be exactly the original LR trajectory.
    for update in range(saved['updates']):
        if learning_rate(previous, update, steps) != learning_rate(cfg, update, steps):
            raise ValueError('New schedule differs inside the saved history')
    return sorted(changed), sorted(delta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source-code', 'source-output', 'config', 'output'):
        p.add_argument('--' + name, required=True)
    args = p.parse_args()
    inside_workspace(ROOT)
    old_code, old_out, config_path, out = (inside_workspace(x) for x in
        (args.source_code, args.source_output, args.config, args.output))
    if old_code == ROOT or old_out == out or out.exists():
        raise ValueError('Use new code and output directories; preserve originals')
    checkpoint = old_out / 'last.pth'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = read_json(config_path)
    files, keys = check_transition(saved, cfg, old_code, ROOT)
    record = {'reason': 'User shortened both E2/E5 final budgets from 500 to 300',
        'source_code': str(old_code), 'source_output': str(old_out),
        'source_checkpoint_sha256': sha256(checkpoint),
        'source_code_sha256': saved['run']['code_sha256'],
        'source_config_sha256': saved['run']['config_sha256'],
        'resume_epoch': saved['epoch'], 'updates': saved['updates'],
        'target_epochs': cfg['epochs'], 'lr_retarget': cfg['lr_retarget'],
        'changed_runtime_files': files, 'changed_config_keys': keys,
        'state_preserved': ['model', 'optimizer', 'rng_per_rank', 'epoch', 'updates'],
        'new_code_sha256': source_identity(), 'new_config_sha256': digest(cfg),
        'selection': 'fixed epoch 300; no intermediate selection',
        'protocol_note': 'Shared 500-epoch LR prefix through epoch80, then continuous decay to epoch300; not a from-scratch 300-epoch schedule'}
    original_run = copy.deepcopy(saved['run'])
    saved['run'].update(config=cfg, config_sha256=digest(cfg), experiment=cfg['protocol'],
        code_sha256=source_identity(), planned_updates=cfg['epochs'] * saved['run']['steps_per_epoch'],
        budget_transition=record)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'source_run_500.json', original_run)
    write_json(out / 'budget_transition.json', record)
    write_json(out / 'run.json', saved['run'])
    rows = (old_out / 'epochs.jsonl').read_text(encoding='utf8').splitlines()
    import json
    kept = [row for row in rows if json.loads(row)['epoch'] <= saved['epoch']]
    if [json.loads(row)['epoch'] for row in kept] != list(range(1, saved['epoch'] + 1)):
        raise ValueError('Source epoch log is not contiguous through checkpoint')
    (out / 'epochs.jsonl').write_text('\n'.join(kept) + '\n', encoding='utf8')
    atomic_save(out / 'last.pth', saved)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
