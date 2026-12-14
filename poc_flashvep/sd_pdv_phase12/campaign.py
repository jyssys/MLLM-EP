"""Register a scope and release its GPUs through the existing burner guard."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from time import time

from ..sd_pdv_phase10.release import git_state, preserve
from ..sd_pdv_phase7.common import digest, read, write


BASE = Path('/home/esjung/MLLM-EP-github')
WORK = Path(__file__).resolve().parents[2]
PREVIOUS = Path('/home/esjung/external/sd-pdv-phase11-20261214')
RAW = Path('/home/esjung/external/sd-pdv-phase12-20261214')
PYTHON = Path('/home/esjung/external/pd-prefill-composability-20261203/vllm032cu129/bin/python')
COLLECTOR = Path('/home/esjung/external/sd-pdv-phase2-20261210/build/sd2_mapped.so')
TRACK_LIMITS = {'A': 16, 'B': 24, 'C': 24, 'D': 16}


def initialize(root):
    previous = read(PREVIOUS / 'campaign_start.json')
    receipt = preserve(previous)
    if not receipt['passed']:
        raise RuntimeError('Protected checkout, checkpoint, or stopped process changed.')
    root.mkdir()
    for d in ('jobs', 'plans', 'leases', 'runs', 'inputs', 'gpu_locks', 'caches'):
        (root / d).mkdir()
    start = time()
    protected = previous['preservation'] | {
        '/home/esjung/MLLM-EP-sd-pdv-phase11': git_state(Path('/home/esjung/MLLM-EP-sd-pdv-phase11')),
    }
    write(root / 'campaign_start.json', dict(repository=str(WORK), base=str(BASE), source=git_state(WORK)['head'],
          preservation=protected, resume=previous['resume'], tts_processes=previous['tts_processes'],
          start_epoch=start, cutoff_epoch=start + 10 * 3600, total_GPU_bound_hours=80,
          track_GPU_bound_hours=TRACK_LIMITS, collector_sha256=digest(COLLECTOR),
          runtime=read(PREVIOUS / 'runtime_environment.json')))


def register(root, name, gpus, track, cpus, timeout, argv):
    """Run one bounded command. Reject overlaps, reuse, and budget overruns."""
    if not re.fullmatch(r'[a-z][a-z0-9_]*', name) or not argv:
        raise ValueError('Use a fresh simple scope name and a command.')
    parsed = sorted(map(int, gpus.split(',')))
    if not parsed or len(set(parsed)) != len(parsed) or not set(parsed) <= set(range(8)):
        raise ValueError('Reserve distinct authorized physical GPUs only.')
    start = read(root / 'campaign_start.json')
    if timeout <= 0 or time() + timeout + 180 > start['cutoff_epoch']:
        raise ValueError('The scope would exceed the wall-clock budget.')
    charged = 0.
    for f in (root / 'plans').glob('*.json'):
        plan = read(f)
        lease = root / 'leases' / (f.stem + '.json')
        if plan['track'] != track:
            continue
        if not lease.is_file():
            charged += plan['upper_gpu_seconds']
            continue
        data = read(lease)
        if data.get('started_epoch') is not None:
            charged += len(data['gpus']) * (data['ended_epoch'] - data['started_epoch'])
    if (charged + len(parsed) * (timeout + 120)) / 3600 > TRACK_LIMITS[track]:
        raise ValueError(f'Track {track} would exceed its GPU-hour budget.')
    plan = root / 'plans' / (name + '.json')
    job = root / 'jobs' / name
    job.mkdir()
    write(plan, dict(gpus=parsed, track=track, timeout_s=timeout, command=argv,
                     upper_gpu_seconds=len(parsed) * (timeout + 120), registered_epoch=time()))
    env = os.environ | dict(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
                            TRANSFORMERS_OFFLINE='1', VLLM_NO_USAGE_STATS='1',
                            CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONPATH=str(WORK),
                            VLLM_USE_V2_MODEL_RUNNER='1', OMP_NUM_THREADS='2',SD12_RAW_ROOT=str(root))
    cmd = [sys.executable, '-B', '-m', __package__+'.scope',
           '--base', str(BASE), '--registry', str(root / 'gpu_locks'),
           '--receipt', str(root / 'leases' / (name + '.json')), '--gpus', gpus,
           '--after-burner', '--wait', '90', '--', 'taskset', '-c', cpus,
           'timeout', '--signal=TERM', '--kill-after=45', str(timeout), *argv]
    with (job / 'transcript.log').open('xb') as log:
        process = subprocess.Popen(cmd, cwd=WORK, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write(job / 'spawn.json', dict(pid=process.pid, plan=str(plan), plan_sha256=digest(plan), command=cmd))
    print(f'Registered {name}: GPU {gpus}, PID {process.pid}', flush=True)


def ledger(root, out):
    rows = []
    for p in sorted((root / 'plans').glob('*.json')):
        plan = read(p)
        job_path=root/'jobs'/p.stem
        job = read(job_path/'spawn.json')
        receipt_file=root/'leases'/p.name
        if receipt_file.exists():
            receipt=read(receipt_file)
        else:
            log=(job_path/'transcript.log').read_text()
            proc=subprocess.run(['ps','-p',str(job['pid']),'-o','stat='],capture_output=True,text=True)
            if any(line.startswith('RESERVED') for line in log.splitlines()) or (proc.stdout and not proc.stdout.lstrip().startswith('Z')):
                raise ValueError(f'Incomplete reservation: {p.name}')
            if 'Traceback' not in log:
                raise ValueError(f'Missing reservation and failure trace: {p.name}')
            receipt=dict(gpus=plan['gpus'],status='FAILED_GUARD_BEFORE_RESERVATION',
                         ended_epoch=(job_path/'transcript.log').stat().st_mtime)
        before = receipt.get('started_epoch')
        ended = receipt['ended_epoch']
        if digest(p) != job['plan_sha256'] or receipt['gpus'] != plan['gpus']:
            raise ValueError(f'Reservation does not match the plan: {p.name}')
        rows.append(dict(scope=p.stem, track=plan['track'], gpus=','.join(map(str, plan['gpus'])),
                         status=receipt['status'], experiment_start_epoch=before,
                         experiment_end_epoch=receipt.get('experiment_ended_epoch'),
                         restoration_end_epoch=ended,
                         reserved_gpu_hours=(0 if before is None else len(plan['gpus']) * (ended-before)/3600),
                         plan_sha256=job['plan_sha256']))
    active = [r for r in rows if r['experiment_start_epoch'] is not None]
    for i, a in enumerate(active):
        for b in active[i+1:]:
            if (set(a['gpus'].split(',')) & set(b['gpus'].split(',')) and
                min(a['restoration_end_epoch'], b['restoration_end_epoch']) >
                max(a['experiment_start_epoch'], b['experiment_start_epoch'])):
                raise ValueError(f'Overlapping GPU scopes: {a["scope"]}, {b["scope"]}')
    by_track = {t: sum(r['reserved_gpu_hours'] for r in rows if r['track']==t) for t in TRACK_LIMITS}
    if any(by_track[t] > TRACK_LIMITS[t] for t in by_track):
        raise ValueError('GPU-hour budget exceeded.')
    proof = preserve(read(root / 'campaign_start.json'))
    if not proof['passed']:
        raise ValueError('Preservation did not pass.')
    out.mkdir(parents=True, exist_ok=True)
    import csv
    with (out / 'gpu_reservations.csv').open('x') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write(out / 'gpu_budget.json', dict(gpu_hours=sum(by_track.values()), tracks=by_track,
                                        reserved_scopes=len(active), total_scopes=len(rows)))
    write(out / 'preservation.json', proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=RAW)
    s = p.add_subparsers(dest='action', required=True)
    s.add_parser('init')
    a = s.add_parser('run')
    a.add_argument('--name', required=True)
    a.add_argument('--gpus', required=True)
    a.add_argument('--track', choices=TRACK_LIMITS, required=True)
    a.add_argument('--cpus', required=True)
    a.add_argument('--timeout', type=int, required=True)
    a.add_argument('argv', nargs=argparse.REMAINDER)
    a = s.add_parser('ledger')
    a.add_argument('--out', type=Path, required=True)
    x = p.parse_args()
    if x.action == 'init':
        initialize(x.root)
    elif x.action == 'run':
        register(x.root, x.name, x.gpus, x.track, x.cpus, x.timeout, x.argv[1:] if x.argv[:1]==['--'] else x.argv)
    else:
        ledger(x.root, x.out)


if __name__ == '__main__':
    main()
