"""Bound and record reservations without changing existing experiments."""

import os
from pathlib import Path
from time import time
from unittest.mock import patch

from ..sd_pdv_phase12 import campaign as base
from ..sd_pdv_phase13.campaign import RAW as PREVIOUS, register

RAW = PREVIOUS.with_name("sd-pdv-unified-motivation-20261215")
LIMITS = {"motivation": 24}


def initialize(root):
    old = base.read(PREVIOUS / "campaign_start.json")
    if not base.preserve(old)["passed"]:
        raise RuntimeError("The existing checkout or the stopped TTS state changed.")
    proof = dict(old["preservation"])
    for folder in (base.BASE.parent / "MLLM-EP-sd-pdv-phase13",
                   base.BASE.parent / "MLLM-EP-pvd-embedding-replication",
                   base.BASE.parent / "MLLM-EP-sd-pdv-handoff-20261215"):
        proof[str(folder)] = base.git_state(folder)
    began = float(os.environ.get("SDUM_START_EPOCH", str(time())))
    if not 0 <= time() - began < 9000:
        raise ValueError("Use the actual start of the current experiment.")
    root.mkdir()
    for name in ("jobs", "plans", "leases", "runs", "inputs", "gpu_locks", "caches"):
        (root / name).mkdir()
    base.write(root / "campaign_start.json", dict(
        repository=str(base.WORK), source=base.git_state(base.WORK)["head"], base=str(base.BASE),
        start_epoch=began, cutoff_epoch=began + 9000, gpu_dispatch_cutoff_epoch=began + 7500,
        total_GPU_bound_hours=24, track_GPU_bound_hours=LIMITS, preservation=proof,
        resume=old["resume"], tts_processes=old["tts_processes"], runtime=old["runtime"],
        collector_sha256=base.digest(base.COLLECTOR)))


def bounded(root, name, gpus, track, cpus, timeout, argv):
    finish = base.read(root / "campaign_start.json")["gpu_dispatch_cutoff_epoch"]
    if time() + timeout + 120 > finish:
        raise ValueError("The proposed GPU lease would invade the final 25 minute closeout.")
    return register(root, name, gpus, track, cpus, timeout, argv)


def main():
    with patch.multiple(base, RAW=RAW, TRACK_LIMITS=LIMITS, initialize=initialize,
                        register=bounded, __package__=__package__):
        base.main()


if __name__ == "__main__":
    main()
