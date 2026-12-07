"""Restore approved burners on idle GPUs without interrupting a Native scope."""

import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import sys
from time import sleep, time


def idle(owner):
    return set(range(8)) - set(owner.burners()) - {r["gpu"] for r in owner.processes()}


def restore_unleased(owner, registry, targets):
    with ExitStack() as stack:
        acquired = set()
        for gpu in sorted(targets):
            with ExitStack() as attempt:
                lock = attempt.enter_context((registry / f"gpu{gpu}.lock").open("r"))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                acquired.add(gpu)
                stack.enter_context(attempt.pop_all())
        free = sorted(acquired & idle(owner)) if acquired else []
        if free:
            owner.restore(free)
        return free


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=25)
    args = parser.parse_args()
    if args.interval < 10:
        parser.error("Allow at least ten seconds between occupancy checks.")
    registry = args.root / "gpu_locks"
    if not all((registry / f"gpu{x}.lock").is_file() for x in range(8)):
        parser.error("Use the actual Method reservation registry.")
    cutoff = json.loads((args.root / "environment.json").read_text())["cutoff_epoch"]
    sys.path.insert(0, str(args.base.resolve()))
    from poc_flashvep.mllm_epd_prefill_heavy_token_split.common import resources
    owner = resources()
    previous = set()
    while time() < cutoff and not (args.root / "restore_ready.json").exists():
        try:
            current = idle(owner)
            restored = restore_unleased(owner, registry, previous & current)
            if restored:
                print(json.dumps(dict(epoch=time(), restored=restored)), flush=True)
            previous = current - set(restored)
        except Exception as exc:
            print(json.dumps(dict(epoch=time(), error=repr(exc))), flush=True)
            previous = set()
        sleep(min(args.interval, max(0, cutoff - time())))


if __name__ == "__main__":
    main()
