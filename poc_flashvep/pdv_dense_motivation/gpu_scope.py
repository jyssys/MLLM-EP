"""Reserve a validated set of GPUs, stop approved burners, and restore idle GPUs."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--after-burner", action="store_true",
                   help="Wait for the prior experiment to restore an approved burner on every GPU.")
    p.add_argument("--after-receipt",type=Path,action="append",default=[],
                   help="Wait for these prior scope receipts before trying to reserve a GPU.")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    gpus = sorted(map(int, a.gpus.split(",")))
    if len(set(gpus)) != len(gpus) or not set(gpus) <= set(range(8)):
        p.error("Select each approved GPU at most once, from 0 through 7.")
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        p.error("Supply a command for the reserved GPUs.")
    if a.receipt.exists():
        p.error("Use a fresh reservation receipt.")
    sys.path.insert(0, str(a.base.resolve()))
    from poc_flashvep.mllm_epd_prefill_heavy_token_split.common import resources

    owner = resources()
    a.registry.mkdir(parents=True, exist_ok=True)
    a.receipt.parent.mkdir(parents=True, exist_ok=True)

    def occupancy():
        approved = owner.burners()
        occupied = [x for x in owner.processes() if x["gpu"] in gpus]
        unknown = []
        for item in occupied:
            pid = item["pid"]
            try:
                if (Path("/proc", str(pid)).stat().st_uid != os.getuid()
                        or os.getsid(pid) != approved.get(item["gpu"])):
                    unknown.append(item)
            except (FileNotFoundError, ProcessLookupError):
                unknown.append(item)
        return approved, occupied, unknown

    receipt = dict(requested_epoch=time.time(), gpus=gpus, command=cmd,
                   status="BLOCKED", started_epoch=None)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        with ExitStack() as locks:
            deadline = time.monotonic() + a.wait
            while not all(path.is_file() for path in a.after_receipt):
                if time.monotonic()>=deadline:
                    raise TimeoutError("A predecessor has not produced its scope receipt.")
                time.sleep(3)
            while True:
                # Release an incomplete lock set before waiting. A pending
                # wider experiment must not block a probe on an idle GPU.
                with ExitStack() as attempt:
                    try:
                        for gpu in gpus:
                            lock = attempt.enter_context((a.registry / f"gpu{gpu}.lock").open("a"))
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise
                    else:
                        approved, occupied, unknown = occupancy()
                        pending = a.after_burner and not set(gpus) <= approved.keys()
                        if (not unknown and not pending) or time.monotonic() >= deadline:
                            locks.enter_context(attempt.pop_all())
                            break
                time.sleep(2)
            receipt.update(initial_burners=approved, initial_processes=occupied, unknown_processes=unknown)
            if unknown or pending:
                raise RuntimeError("The GPU predecessor did not release the workspace safely; no signal sent.")
            child = None
            try:
                borrowing = [gpu for gpu in gpus if gpu in approved]
                if borrowing:
                    owner.stop(borrowing)
                _, residual, _ = occupancy()
                if residual:
                    raise RuntimeError("GPU is not empty after releasing approved burners.")
                receipt["started_epoch"] = time.time()
                print(f"RESERVED {gpus}", flush=True)
                child = subprocess.Popen(cmd)
                receipt["exit_status"] = child.wait()
                receipt["status"] = "COLLECTED" if receipt["exit_status"] == 0 else "FAILED_COMMAND"
            finally:
                if child is not None and child.poll() is None:
                    child.terminate()
                    child.wait(timeout=65)
                receipt["experiment_ended_epoch"] = time.time()
                approved, active, unknown = occupancy()
                restore = [gpu for gpu in gpus if gpu not in approved
                           and all(item["gpu"] != gpu for item in active)]
                if restore:
                    owner.restore(restore)
                receipt["final_burners"], receipt["final_processes"], receipt["final_unknown"] = occupancy()
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        raise
    except KeyboardInterrupt:
        receipt["status"] = "INTERRUPTED" if receipt["started_epoch"] is not None else "CANCELLED_BEFORE_RESERVATION"
        raise
    finally:
        receipt["ended_epoch"] = time.time()
        with a.receipt.open("x") as f:
            json.dump(receipt, f, indent=2)
    return receipt.get("exit_status", 1)


if __name__ == "__main__":
    raise SystemExit(main())
