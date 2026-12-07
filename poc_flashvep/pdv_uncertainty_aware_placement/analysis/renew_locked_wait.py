"""Extend unreserved child waits without changing a sealed Native experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import sleep, time

from ..pause import pending_only


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("root","worktree","lock","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--wait",type=int,required=True)
    parser.add_argument("--tag",required=True)
    a=parser.parse_args()
    if not a.tag.isalnum() or a.out.exists():
        parser.error("Use a fresh alphanumeric renewal and receipt.")
    cutoff=read(a.root/"environment.json")["cutoff_epoch"]
    if a.wait<300 or time()+a.wait+300>cutoff:
        parser.error("Keep the same registered campaign cutoff.")
    lock=read(a.lock)
    first,*children=sorted(lock["cases"])
    if not children or any(k.rsplit("_",1)[0]!=first.rsplit("_",1)[0] for k in children):
        parser.error("Use one sealed sequential family.")
    leases=a.root/"leases"
    jobs=a.root/"jobs"
    parent=read(jobs/first/"spawn.json")
    if (leases/(first+".json")).exists() or "RESERVED [" not in (jobs/first/"transcript.log").read_text():
        parser.error("Renew only when the first scope is still reserved.")
    expected={k:str(leases/(k+".json")) for k in children}
    outsiders=[p for p in jobs.glob("*/spawn.json") if p.parent.name not in children]
    if any(set(read(p)["command"]) & set(expected.values()) for p in outsiders):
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
    actions={}
    for k in reversed(children):
        actions[k]=pending_only(commands[k],jobs/k,commands)
        if actions[k]!="CANCELLED_UNRESERVED_GUARD":
            raise RuntimeError(f"Do not touch a reserved or unverified child: {k} {actions[k]}.")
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
                       lock_sha256=digest(a.lock),children=previous_source,new_wait_s=a.wait),f,indent=2)
    for k in children:
        cmd=commands[k]["command"].copy()
        cmd[cmd.index("--wait")+1]=str(a.wait)
        subprocess.run([cmd[0],"-B","-m","poc_flashvep.pdv_dense_motivation.detach",
                 "--job",str(jobs/k),"--cwd",str(a.worktree),"--",*cmd],
                 cwd=a.worktree,check=True)


if __name__=="__main__":
    main()
