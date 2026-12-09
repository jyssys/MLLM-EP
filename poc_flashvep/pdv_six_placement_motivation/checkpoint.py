"""Pause only verified Method IV dispatchers. Leave leased suites running."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
from time import time


MODULE = "poc_flashvep.pdv_trace_guided_static_placement.study"


def identity(pid):
    proc = Path("/proc") / str(pid)
    if proc.stat().st_uid != os.getuid():
        raise ValueError("Unexpected dispatcher owner.")
    argv = proc.joinpath("cmdline").read_bytes().decode().rstrip("\0").split("\0")
    tail = proc.joinpath("stat").read_text().rsplit(") ", 1)[1].split()
    return dict(pid=pid, argv=argv, process_start=tail[19]), tail[0]


def pause(args):
    work = args.worktree.resolve()
    rows = []
    for pid, case in args.dispatcher:
        row, state = identity(int(pid))
        argv = row["argv"]
        if (argv[1:4] != ["-B", "-m", MODULE] or argv[-2:] != ["--ids", case] or
            Path(os.readlink(f"/proc/{pid}/cwd")) != work or state not in ("S", "R")):
            raise ValueError(f"Not the registered dispatcher for {case}.")
        root = Path(argv[argv.index("--root")+1])
        current = max((root/"design").glob(case+"_*.registration.json"),key=lambda f:f.stat().st_mtime)
        reg = json.loads(current.read_text())
        if (root/"leases"/(reg["name"]+".json")).exists():
            raise ValueError(f"Check the next submitted scope for {case}.")
        row.update(case=case,active_scope=reg["name"],gpu_ids=reg["gpus"],
                   registration_sha256=hashlib.sha256(current.read_bytes()).hexdigest(),
                   lease_receipt=str(root/"leases"/(reg["name"]+".json")))
        rows.append(row)
    pending = ["m1_3g_high remaining finals, m5think15_3g, ThinkPRM-14B ratio, 3GPU fixed N512",
               "m1_3g_k4 remaining A/B/C and finals, low-load one-pass control, m1_3g_b8",
               "m1_2g_confirmation remaining finals, m1_2g_aime, reports"]
    r = dict(epoch=time(), worktree=str(work), dispatchers=rows, pending=pending,
             head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=work,text=True).strip(),
             status=subprocess.check_output(["git","status","--short"],cwd=work,text=True).splitlines(),
             policy="Stopped dispatchers only. Detached Native suites drain and restore their own GPUs.")
    with args.receipt.open("x") as f:
        json.dump(r,f,indent=2)
    stopped = []
    try:
        for row in rows:
            actual, _ = identity(row["pid"])
            if any(row[k]!=actual[k] for k in actual):
                raise ValueError("Dispatcher identity changed.")
            os.kill(row["pid"], signal.SIGSTOP)
            stopped.append(row["pid"])
    except BaseException:
        for pid in stopped:
            os.kill(pid, signal.SIGCONT)
        raise
    print(json.dumps({r["case"]:identity(r["pid"])[1] for r in rows}))


def resume(args):
    r = json.loads(args.receipt.read_text())
    for row in r["dispatchers"]:
        actual,state = identity(row["pid"])
        if any(row[k]!=actual[k] for k in actual) or state not in ("T","t"):
            raise ValueError(f"Cannot resume {row['case']} safely.")
        if not Path(row["lease_receipt"]).is_file():
            raise ValueError(f"The previous scope is not closed: {row['case']}.")
    resumed = []
    try:
        for row in r["dispatchers"]:
            os.kill(row["pid"], signal.SIGCONT)
            resumed.append(row["case"])
    finally:
        with args.resumed.open("x") as f:
            json.dump(dict(epoch=time(),resumed=resumed,original_receipt=str(args.receipt)),f,indent=2)
    print(json.dumps(resumed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--worktree", type=Path)
    p.add_argument("--dispatcher", action="append", nargs=2)
    p.add_argument("--resumed", type=Path)
    a = p.parse_args()
    if a.resumed:
        resume(a)
    else:
        pause(a)


if __name__=="__main__":
    main()
