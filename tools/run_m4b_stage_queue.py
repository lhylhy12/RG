"""Six fixed-budget M4-B jobs, at most four GPUs, all writes under one workspace."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbt.common import read_json, write_json


def inside(path, workspace):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(workspace):
        raise ValueError(f'Path outside permitted workspace: {resolved}')
    return resolved


def free_gpus(allowed):
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                             check=True, capture_output=True, text=True)
    memory = {int(row.split(',')[0]): int(row.split(',')[1])
              for row in result.stdout.splitlines() if row.strip()}
    return [gpu for gpu in allowed if memory.get(gpu, 999999) < 500]


def complete_checkpoint(job):
    summary = Path(job['output']) / 'timing_summary.json'
    checkpoint = Path(job['output']) / 'last.pth'
    if not summary.is_file() or not checkpoint.is_file():
        return False
    value = read_json(summary)
    return not value['benchmark_only'] and value['completed_epochs'] == job['epochs']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--pretrained', required=True)
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--poll-seconds', type=int, default=30)
    args = parser.parse_args()
    workspace = Path(args.workspace).resolve()
    code = inside(Path(__file__).resolve().parents[1], workspace)
    output = inside(args.output_root, workspace)
    data, pretrained = inside(args.data, workspace), inside(args.pretrained, workspace)
    if not 2 <= len(set(args.gpus)) <= 4 or len(args.gpus) != len(set(args.gpus)):
        parser.error('Choose two to four distinct GPU indices; each job uses two GPUs')
    if args.poll_seconds < 5:
        parser.error('Polling interval must be at least five seconds')
    output.mkdir(parents=True, exist_ok=True)
    tmp = inside(output / 'tmp', workspace)
    tmp.mkdir(exist_ok=True)
    state_path = output / 'queue_state.json'
    lock_path = output / 'queue.lock'
    # flock is process-scoped and releases automatically on exit; the file remains harmlessly.
    import fcntl
    lock = lock_path.open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('A scheduler already owns this experiment output directory')
    modes = ('phase0_rgb', 'phase0_thermal', 'df_freeze', 'asym_freeze_r', 'sym_unfreeze', 'ce_continue')
    jobs = []
    for mode in modes:
        epochs = 200 if mode.startswith('phase0_') else 100
        jobs.append({'id': mode, 'epochs': epochs,
                     'config': str(code / 'configs' / f'mfnet_m4b_{mode}_full_{epochs}.json'),
                     'output': str(output / mode), 'status': 'pending', 'gpus': []})
    previous = read_json(state_path) if state_path.exists() else None
    if previous:
        if previous['code_directory'] != str(code) or previous['allowed_gpus'] != args.gpus:
            raise ValueError('Resume the queue with its original code directory and GPU set')
        # A detached child from a terminated scheduler may still own its GPUs. Do not duplicate it.
        for job in previous['jobs']:
            if job['status'] in ('running', 'evaluating'):
                try:
                    os.kill(job['pid'], 0)
                except ProcessLookupError:
                    pass
                else:
                    raise SystemExit(f'Previous child {job["pid"]} still exists; inspect it before restarting queue')
        by_id = {job['id']: job for job in previous['jobs']}
        for job in jobs:
            old = by_id[job['id']]
            if old['status'] in ('completed', 'failed', 'blocked'):
                job.update(old)
            elif (Path(job['output']) / 'run.json').exists():
                job['resume'] = str(Path(job['output']) / 'last.pth')
                if not Path(job['resume']).is_file():
                    raise SystemExit(f'Incomplete job without recoverable checkpoint: {job["id"]}')
    state = {'code_directory': str(code), 'workspace': str(workspace), 'python': sys.executable,
             'allowed_gpus': args.gpus, 'max_parallel_gpus': 4, 'phase0_epochs': 200,
             'stage2_epochs': 100, 'data': str(data), 'pretrained': str(pretrained),
             'scheduler_pid': os.getpid(), 'jobs': jobs}
    active = {}
    def save():
        state['updated_unix_time'] = time.time()
        write_json(state_path, state)
    def launch(job, pair, evaluation=False):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=','.join(map(str, pair)), PYTHONPATH=str(code),
                   PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp),
                   XDG_CACHE_HOME=str(output / 'cache'), TORCH_HOME=str(output / 'cache' / 'torch'),
                   TRITON_CACHE_DIR=str(output / 'cache' / 'triton'),
                   MPLCONFIGDIR=str(output / 'cache' / 'matplotlib'),
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        if evaluation:
            command = [sys.executable, '-B', str(code / 'tools/eval_m4b_staged_pair.py'),
                       '--data', str(data), '--checkpoint', str(Path(job['output']) / 'last.pth'),
                       '--output', str(Path(job['output']) / 'evaluation')]
            log_name, status = 'evaluation.log', 'evaluating'
        else:
            command = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone',
                       '--nnodes=1', '--nproc_per_node=2', str(code / 'train_m4b_staged.py'),
                       '--config', job['config'], '--data', str(data), '--pretrained', str(pretrained),
                       '--output', job['output']]
            if not job['id'].startswith('phase0_'):
                command += ['--rgb-source', str(output / 'phase0_rgb/last.pth'),
                            '--thermal-source', str(output / 'phase0_thermal/last.pth')]
            if job.get('resume'):
                command += ['--resume', job['resume']]
            log_name, status = 'train.log', 'running'
        Path(job['output']).mkdir(parents=True, exist_ok=True)
        log = (Path(job['output']) / log_name).open('a', encoding='utf-8')
        process = subprocess.Popen(command, cwd=code, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        job.update(status=status, gpus=pair, pid=process.pid, command=command)
        active[job['id']] = (process, log)
        print(f'{status}: {job["id"]}, GPUs={pair}, PID={process.pid}', flush=True)
        save()
    save()
    while True:
        for job in jobs:
            if job['id'] not in active:
                continue
            process, log = active[job['id']]
            rc = process.poll()
            if rc is None:
                continue
            log.close()
            del active[job['id']]
            job['exit_code'] = rc
            if rc != 0:
                job.update(status='failed', reason=f'{job["status"]} exited {rc}')
                print(f'FAILED: {job["id"]}; inspect its log', flush=True)
            elif job['status'] == 'running':
                if complete_checkpoint(job):
                    job['status'] = 'awaiting_evaluation'
                else:
                    job.update(status='failed', reason='Final checkpoint or completed-epoch witness missing')
            else:
                expected = [Path(job['output']) / 'evaluation' / split / 'missing_eval_summary.json'
                            for split in ('val', 'test')]
                if all(path.is_file() and not read_json(path)['partial_evaluation'] for path in expected):
                    job['status'] = 'completed'
                else:
                    job.update(status='failed', reason='Evaluation did not produce both complete summaries')
            job['gpus'] = []
            save()
        parents = jobs[:2]
        failed_parent = any(job['status'] in ('failed', 'blocked') for job in parents)
        for job in jobs[2:]:
            if failed_parent and job['status'] == 'pending':
                job.update(status='blocked', reason='Phase-0 prerequisite failed; no Stage-2 launch')
        busy = {gpu for job in jobs if job['id'] in active for gpu in job['gpus']}
        available = [gpu for gpu in free_gpus(args.gpus) if gpu not in busy]
        for job in jobs:
            if job['status'] == 'awaiting_evaluation' and available:
                pair, available = available[:1], available[1:]
                launch(job, pair, evaluation=True)
            elif job['status'] == 'pending' and len(available) >= 2:
                if not job['id'].startswith('phase0_') and not all(j['status'] == 'completed' for j in parents):
                    continue
                pair, available = available[:2], available[2:]
                launch(job, pair)
        save()
        if all(job['status'] in ('completed', 'failed', 'blocked') for job in jobs):
            print('QUEUE FINISHED: ' + json.dumps({j['id']: j['status'] for j in jobs}), flush=True)
            if any(job['status'] != 'completed' for job in jobs):
                raise SystemExit(1)
            return
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
