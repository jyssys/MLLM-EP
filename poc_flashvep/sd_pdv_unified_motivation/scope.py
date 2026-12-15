"""Use only idle GPUs or approved burner sessions."""

from unittest.mock import patch

from ..sd_pdv_phase13 import scope as retained
from .campaign import PREVIOUS, RAW


def owner(root):
    retained.owner(root)
    from poc_flashvep.mllm_epd_prefill_heavy_token_split import common

    resources = common.resources

    def scoped():
        guard = resources()
        guard.APPROVED_LOGS.add(PREVIOUS / "burner" / "burner.log")
        return guard

    common.resources = scoped
    return scoped()


def main():
    with patch.multiple(retained.previous, RAW=RAW, scoped_owner=owner):
        retained.previous.main()


if __name__ == "__main__":
    main()
