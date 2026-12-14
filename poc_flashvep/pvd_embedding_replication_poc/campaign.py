"""Borrow an idle pair without taking a Phase XIII reservation."""

import fcntl
from time import time
from unittest.mock import patch

from ..sd_pdv_phase12 import campaign as retained
from ..sd_pdv_phase12.campaign import BASE, WORK, digest, git_state, preserve, read, write

PHASE12 = retained.RAW
RAW = PHASE12.with_name('pvd-embedding-replication-20261214')
PHASE13 = PHASE12.with_name('sd-pdv-phase13-20261214')
PHASE13_WORK = BASE.with_name('MLLM-EP-sd-pdv-phase13')
register_retained = retained.register
LIMITS = {'audit':4}


def phase13_active():
    checks = []
    for path in sorted((PHASE13/'plans').glob('*.json')):
        if (PHASE13/'leases'/path.name).is_file():
            continue
        plan = read(path)
        checks.append(dict(scope=path.stem,gpus=plan['gpus']))
    return checks


def initialize(root):
    previous = read(PHASE12/'campaign_start.json')
    if not preserve(previous)['passed']:
        raise RuntimeError('The earlier preservation check failed.')
    protected = dict(previous['preservation'])
    for tree in sorted(BASE.parent.glob('MLLM-EP-sd-pdv-phase*')):
        protected[str(tree)] = git_state(tree)
    tracked_changes = {str(p):digest(p) for p in sorted(
        (PHASE13_WORK/'poc_flashvep/sd_pdv_phase13').glob('*')) if p.is_file()}
    root.mkdir()
    for name in ('jobs','plans','leases','runs','gpu_locks','caches'):
        (root/name).mkdir()
    start=time()
    write(root/'campaign_start.json',dict(start_epoch=start,cutoff_epoch=start+3600,
          total_GPU_bound_hours=4,track_GPU_bound_hours=LIMITS,repository=str(WORK),
          source=git_state(WORK)['head'],base=str(BASE),runtime=previous['runtime'],
          resume=previous['resume'],tts_processes=previous['tts_processes'],
          preservation=protected,phase13_source_digests=tracked_changes,
          phase13_active_at_registration=phase13_active()))


def register(root,name,gpus,track,cpus,timeout,argv):
    pair=set(map(int,gpus.split(',')))
    if len(pair)!=2:
        raise ValueError('Use two distinct GPUs.')
    with (root/'submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if any(pair.intersection(s['gpus']) for s in phase13_active()):
            raise RuntimeError('HOLD_GPU_AVAILABILITY: this pair has a Phase XIII reservation.')
        return register_retained(root,name,gpus,track,cpus,timeout,argv)


def main():
    with patch.multiple(retained,RAW=RAW,TRACK_LIMITS=LIMITS,initialize=initialize,
                        register=register,__package__=__package__):
        retained.main()


if __name__=='__main__':
    main()
