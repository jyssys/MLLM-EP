"""Checkpoint a priority handoff without interrupting a reserved GPU job."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
from hashlib import sha256
from time import sleep, time


def cmd(*args,cwd=None):
    return subprocess.check_output(args,cwd=cwd,text=True).strip()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def process_state(pid):
    p=Path(f"/proc/{pid}/status")
    if not p.is_file():
        return "EXITED"
    return next((x.split()[1] for x in p.read_text().splitlines() if x.startswith("State:")),"UNKNOWN")


def pending_only(source, path, jobs):
    command=source["command"]
    pid=source["pid"]
    proc=Path(f"/proc/{pid}")
    if (not proc.exists() or proc.stat().st_uid!=os.getuid() or
        not Path(command[2]).name=="gpu_scope.py" or
        proc.joinpath("cmdline").read_bytes().rstrip(b"\0").split(b"\0")!=[str(x).encode() for x in command] or
        os.getsid(pid)!=pid):
        return "NO_MATCHED_LIVE_GUARD"
    fd=os.pidfd_open(pid)
    try:
        # Freeze the verified guard itself, not its worker or GPU descendants.
        # Check the paused state so a handoff race cannot stop an active arm.
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        try:
            for _ in range(20):
                if process_state(pid) in ("T","t","Z","EXITED"):
                    break
                sleep(.02)
            if process_state(pid) not in ("T","t"):
                return "UNVERIFIED_STOP_STATE"
            children=proc.joinpath("task",str(pid),"children").read_text().split()
            lines=path.joinpath("transcript.log").read_text(errors="replace")
            open_fds=[os.readlink(f) for f in proc.joinpath("fd").iterdir()]
            registered=command[command.index("--registry")+1]
            if children or "RESERVED [" in lines or any(x.startswith(registered+"/") for x in open_fds):
                return "DRAIN_AT_NATURAL_BOUNDARY"
            signal.pidfd_send_signal(fd,signal.SIGTERM)
            return "CANCELLED_UNRESERVED_GUARD"
        finally:
            try:
                signal.pidfd_send_signal(fd,signal.SIGCONT)
            except ProcessLookupError:
                pass
    finally:
        os.close(fd)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--worktree",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    paths=[q for q in (a.root/"jobs").iterdir() if q.joinpath("spawn.json").is_file()]
    jobs={q.name:json.loads(q.joinpath("spawn.json").read_text()) for q in paths}
    def deps(k):
        c=jobs[k]["command"]
        return [Path(c[i+1]).stem for i,v in enumerate(c) if v=="--after-receipt"]
    def depth(k, seen=()):
        if k in seen:
            raise ValueError("A job dependency is cyclic.")
        return max((1+depth(v,(*seen,k)) for v in deps(k) if v in jobs),default=0)
    actions={}
    for k in sorted(jobs,key=lambda s:(-depth(s),s)):
        q=a.root/"jobs"/k
        lease=a.root/"leases"/(k+".json")
        if lease.is_file():
            actions[k]="ALREADY_RELEASED"
        else:
            try:
                actions[k]=pending_only(jobs[k],q,jobs)
            except (FileNotFoundError,ProcessLookupError):
                actions[k]="GUARD_EXITED_DURING_CHECK"
    tree=a.worktree
    files=cmd("git","ls-files","--others","--exclude-standard",cwd=tree).splitlines()
    status=cmd("git","status","--short","--branch",cwd=tree)
    snapshot=dict(epoch=time(),branch=cmd("git","branch","--show-current",cwd=tree),head=cmd(
        "git","rev-parse","HEAD",cwd=tree),status=status,untracked_sha256={
        f:sha(tree/f) for f in files},source_plans={p.name:sha(p) for p in (a.root/"design").glob("*.json")},
        jobs={k:dict(**v,pausing=actions[k],dependencies=deps(k)) for k,v in jobs.items()},
        next_action="Allow reserved scopes to finish. Reserve no new method jobs until motivation work ends.")
    with a.out.open("x") as f:
        json.dump(snapshot,f,indent=1)
    print(json.dumps(actions,sort_keys=True))


if __name__=="__main__":
    main()
