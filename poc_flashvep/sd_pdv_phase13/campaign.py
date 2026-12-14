"""Use the guarded Phase XII scope with the Phase XIII budget and receipts."""

import fcntl
from pathlib import Path
from time import time
from unittest.mock import patch

from ..sd_pdv_phase12 import campaign as retained
from ..sd_pdv_phase12.campaign import BASE, PYTHON, WORK, digest, git_state, preserve, read, write

PREVIOUS = retained.RAW
RAW = PREVIOUS.with_name('sd-pdv-phase13-20261214')
LIMITS = dict(audit=12, discovery=28, implementation=28, online=24, contingency=4)
retained_register = retained.register


def initialize(root):
    previous = read(PREVIOUS / 'campaign_start.json')
    if not preserve(previous)['passed']:
        raise RuntimeError('Stop: prior preservation check failed.')
    protected = dict(previous['preservation'])
    for path in sorted(BASE.parent.glob('MLLM-EP-sd-pdv-phase*')):
        if path != WORK and path.is_dir():
            protected[str(path)] = git_state(path)
    root.mkdir()
    for name in ('jobs', 'plans', 'leases', 'runs', 'inputs', 'gpu_locks', 'caches'):
        (root / name).mkdir()
    began = time()
    write(root / 'campaign_start.json', dict(
        repository=str(WORK), base=str(BASE), source=git_state(WORK)['head'],
        preservation=protected, resume=previous['resume'], tts_processes=previous['tts_processes'],
        runtime=previous['runtime'], collector_sha256=digest(retained.COLLECTOR),
        start_epoch=began, cutoff_epoch=began + 12 * 3600,
        total_GPU_bound_hours=sum(LIMITS.values()), track_GPU_bound_hours=LIMITS))


def register(root, *args):
    with (root / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return retained_register(root, *args)


def main():
    with patch.multiple(retained, RAW=RAW, TRACK_LIMITS=LIMITS, initialize=initialize,
                        register=register, __package__=__package__):
        retained.main()


if __name__ == '__main__':
    main()
