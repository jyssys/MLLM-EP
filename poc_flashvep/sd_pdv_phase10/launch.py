"""Launch a registered GPU lease without modifying other GPU sessions."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from time import time

from ..sd_pdv_phase7.common import digest, read, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--scope", required=True)
    p.add_argument("--python", required=True, type=Path)
    p.add_argument("--cpus", required=True)
    p.add_argument("--after", action="append", default=[])
    a = p.parse_args()
    if not all(re.fullmatch("[a-z][a-z0-9_]*", s) for s in [a.scope, *a.after]):
        p.error("Use registered scope names.")
    root = a.root.resolve(strict=True)
    plan = root / "plans" / (a.scope + ".json")
    entry = read(plan)
    if entry["cutoff_epoch"] < time() + 60:
        p.error("The plan has less than one minute remaining.")
    job = root / "jobs" / a.scope
    log = job / "transcript.log"
    receipt = root / "leases" / (a.scope + ".json")
    if receipt.exists():
        p.error("This lease already has a terminal receipt.")
    job.mkdir()
    guard = Path(__file__).resolve().parents[1] / "pdv_dense_motivation" / "gpu_scope.py"
    argv = [
        sys.executable, "-B", str(guard), "--base", str(a.base), "--registry", str(root/"gpu_locks"),
        "--receipt", str(receipt), "--gpus", entry["gpus"], "--after-burner", "--wait",
        str(max(1, int(entry["cutoff_epoch"] - time() - 180))),
    ]
    for parent in a.after:
        argv += ["--after-receipt", str(root / "leases" / (parent + ".json"))]
    argv += [
        "--", "taskset", "-c", a.cpus, str(a.python), "-B", "-m", __package__+".batch",
        "--plan", str(plan), "--root", str(root), "--gpus", entry["gpus"],
    ]
    env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}
    with log.open("xb") as stream:
        child = subprocess.Popen(argv, cwd=Path(__file__).resolve().parents[2], env=env,
                                 stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    write(job/"spawn.json", dict(pid=child.pid, cwd=str(Path(__file__).resolve().parents[2]),
                                 requested_epoch=time(), command=argv, plan=str(plan),
                                 plan_sha256=digest(plan), track=entry["track"], log=str(log)))
    print(f"Registered {a.scope}: GPU {entry['gpus']}, lease PID {child.pid}", flush=True)


if __name__ == "__main__":
    main()
