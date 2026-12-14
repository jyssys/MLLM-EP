"""Recognize approved burners and confirm only the GPUs borrowed here."""

from contextlib import ExitStack
import fcntl
import sys
from unittest.mock import patch

from ..sd_pdv_phase12 import scope as retained
from .campaign import PHASE13, RAW, phase13_active

owner_for = retained.scoped_owner


def owner(root):
    owner_for(root)
    from poc_flashvep.mllm_epd_prefill_heavy_token_split import common
    make = common.resources

    def resources():
        guard=make()
        guard.APPROVED_LOGS.update((PHASE13/'burner/burner.log', PHASE13.with_name(
            'sd-pdv-phase12-20261214')/'burner/burner.log'))
        return guard

    common.resources=resources
    return resources()


def main():
    with patch.multiple(retained,RAW=RAW,scoped_owner=owner):
        pair = sorted(map(int,sys.argv[sys.argv.index('--gpus')+1].split(',')))
        if len(pair)!=2 or len(set(pair))!=2 or not set(pair)<=set(range(8)):
            raise ValueError('Pass the exact borrowed pair. Never restore all GPUs from this tool.')
        active=phase13_active()
        if any(set(pair).intersection(s['gpus']) for s in active):
            raise RuntimeError('HOLD_GPU_AVAILABILITY: do not modify a Phase XIII GPU.')
        with ExitStack() as locks:
            # Use existing lock inodes, opened read-only, so no Phase XIII files
            # are created or edited. If a reservation starts first, fail closed.
            for gpu in pair:
                path=PHASE13/'gpu_locks'/f'gpu{gpu}.lock'
                if path.is_file():
                    lock=locks.enter_context(path.open('rb'))
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if any(set(pair).intersection(s['gpus']) for s in phase13_active()):
                raise RuntimeError('HOLD_GPU_AVAILABILITY: a Phase XIII reservation started.')
            retained.main()


if __name__=='__main__':
    main()
