"""Recognize previously approved burners without modifying their checkout."""

from pathlib import Path
from unittest.mock import patch

from ..sd_pdv_phase12 import scope as previous
from .campaign import PREVIOUS, RAW

make_owner = previous.scoped_owner


def owner(root):
    make_owner(root)
    from poc_flashvep.mllm_epd_prefill_heavy_token_split import common

    resources = common.resources

    def extend():
        guard = resources()
        guard.APPROVED_LOGS.update((
            PREVIOUS / 'burner' / 'burner.log',
            RAW.with_name('pvd-embedding-replication-20261214') / 'burner' / 'burner.log',
        ))
        return guard

    common.resources = extend
    return extend()


def main():
    with patch.multiple(previous, RAW=RAW, scoped_owner=owner):
        previous.main()


if __name__ == '__main__':
    main()
