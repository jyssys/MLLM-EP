"""Extend unreserved child waits without changing a sealed Native experiment."""

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
from time import sleep, time

from ..pause import pending_only, process_state


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


@contextmanager
def hold_reader(pid, lock, previous, family):
    """Freeze only our receipt reader while archiving a cancelled pending job."""
    proc=Path("/proc")/str(pid)
    argv=(proc/"cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    required=(str(lock),previous,family+"_heldout","pdv_capacity_aware_placement.measure")
    shell=(len(argv)==3 and argv[:2]==[b"/bin/bash",b"-lc"] and
           all(x.encode() in argv[2] for x in required))
    coordinator=(b"poc_flashvep.pdv_uncertainty_aware_placement.analysis.durable_release" in argv and
                 b"--root" in argv and argv[argv.index(b"--root")+1]==os.fsencode(lock.parent.parent) and
                 any(v.startswith(family.encode()+b"=") for v in argv))
    if (proc.stat().st_uid!=os.getuid() or not (shell or coordinator) or
            process_state(pid) in ("T","t","Z","EXITED")):
        raise ValueError("Use our verified waiting shell or assigned durable collector.")
    fd=os.pidfd_open(pid)
    try:
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        try:
            for _ in range(40):
                if process_state(pid)=="T":
                    break
                sleep(.02)
            if process_state(pid)!="T":
                raise RuntimeError("The checked receipt reader did not pause.")
            if coordinator and (proc/"task"/str(pid)/"children").read_text().strip():
                raise RuntimeError("Retry when the durable collector is waiting without a child.")
            yield
        finally:
            signal.pidfd_send_signal(fd,signal.SIGCONT)
    finally:
        os.close(fd)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("root","worktree","lock","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--wait",type=int,required=True)
    parser.add_argument("--tag",required=True)
    parser.add_argument("--last-only-reader",type=int,
                        help="Verified receipt reader PID; renew only the final unreserved start.")
    a=parser.parse_args()
    if not a.tag.isalnum() or a.out.exists():
        parser.error("Use a fresh alphanumeric renewal and receipt.")
    cutoff=read(a.root/"environment.json")["cutoff_epoch"]
    if a.wait<300 or time()+a.wait+300>cutoff:
        parser.error("Keep the same registered campaign cutoff.")
    lock=read(a.lock)
    order=sorted(lock["cases"])
    first,*children=order
    if not children or any(k.rsplit("_",1)[0]!=first.rsplit("_",1)[0] for k in children):
        parser.error("Use one sealed sequential family.")
    leases=a.root/"leases"
    jobs=a.root/"jobs"
    if a.last_only_reader:
        if any((not (leases/(k+".json")).is_file() or
                read(leases/(k+".json"))["status"]!="COLLECTED") for k in order[:-1]):
            parser.error("All earlier starts must have collected receipts.")
        first,children=order[-2],order[-1:]
    parent=read(jobs/first/"spawn.json")
    if not a.last_only_reader and ((leases/(first+".json")).exists() or
            "RESERVED [" not in (jobs/first/"transcript.log").read_text()):
        parser.error("Renew only when the first scope is still reserved.")
    expected={k:str(leases/(k+".json")) for k in children}
    outsiders=[p for p in jobs.glob("*/spawn.json") if p.parent.name not in children]
    def predecessors(path):
        command=read(path)["command"]
        return {command[i+1] for i,v in enumerate(command) if v=="--after-receipt"}
    if any(predecessors(p) & set(expected.values()) for p in outsiders):
        parser.error("Another registered scope depends on a child receipt.")
    commands={}
    for previous,k in zip([first,*children[:-1]],children,strict=True):
        original=read(jobs/k/"spawn.json")
        cmd=original["command"]
        if (str(Path(expected[k]))!=cmd[cmd.index("--receipt")+1] or
                str(leases/(previous+".json"))!=cmd[cmd.index("--after-receipt")+1] or
                "--suite" not in cmd):
            raise ValueError("The expected guard order changed.")
        recorded=Path(cmd[cmd.index("--suite")+1])
        if (digest(recorded)!=lock["cases"][k]["suite_sha256"] or (a.root/k).exists() or
                Path(expected[k]).exists() or (jobs/(k+"_"+a.tag)).exists() or
                (leases/(k+"_"+a.tag+".json")).exists()):
            raise ValueError("Use only intact, unreserved child scopes.")
        commands[k]=original
    reader=(hold_reader(a.last_only_reader,a.lock,first,lock["cases"][first]["family"])
            if a.last_only_reader else nullcontext())
    with reader:
        for k in reversed(children):
            action=pending_only(commands[k],jobs/k,commands)
            if action!="CANCELLED_UNRESERVED_GUARD":
                raise RuntimeError(f"Do not touch a reserved or unverified child: {k} {action}.")
            l=Path(expected[k])
            for _ in range(80):
                if l.is_file() and l.stat().st_size:
                    break
                sleep(.1)
            row=read(l)
            if row["status"]!="CANCELLED_BEFORE_RESERVATION" or row["started_epoch"] is not None:
                raise RuntimeError(f"Unexpected pre-reservation close: {k}.")
        previous_source={}
        for k in children:
            l=Path(expected[k])
            archive=leases/(k+"_"+a.tag+".json")
            before=jobs/(k+"_"+a.tag)
            previous_source[k]=dict(sha256=digest(l),old_pid=commands[k]["pid"],
                                    archived_lease=str(archive),archived_job=str(before))
            l.rename(archive)
            (jobs/k).rename(before)
        with a.out.open("x") as f:
            json.dump(dict(scope="RENEWAL_OF_WAIT_ONLY",epoch=time(),parent_pid=parent["pid"],
                           receipt_reader=a.last_only_reader,lock_sha256=digest(a.lock),
                           children=previous_source,new_wait_s=a.wait),f,indent=2)
        for k in children:
            cmd=commands[k]["command"].copy()
            cmd[cmd.index("--wait")+1]=str(a.wait)
            subprocess.run([cmd[0],"-B","-m","poc_flashvep.pdv_dense_motivation.detach",
                     "--job",str(jobs/k),"--cwd",str(a.worktree),"--",*cmd],
                     cwd=a.worktree,check=True)


if __name__=="__main__":
    main()
