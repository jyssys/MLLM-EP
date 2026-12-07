"""Extend only pre-reservation GPU waits without changing a registered plan."""

import argparse
import json
from pathlib import Path
import subprocess
from time import sleep, time

from ..pause import pending_only, sha


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as f:
        json.dump(value,f,indent=2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","worktree","controller","receipt"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--study",type=Path,action="append",required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--wait",type=int,required=True)
    a=p.parse_args()
    if not a.tag.isascii() or not a.tag.isalnum() or a.wait<300:
        p.error("Use a fresh simple tag and an adequate wait.")
    env=read(a.root/"environment.json")
    if time()+a.wait+1800>env["cutoff_epoch"]:
        p.error("The wait and scope reserve must remain within the cutoff.")
    prior={}
    docs={}
    for study in a.study:
        if study.parent!=a.root/"design" or not study.name.endswith(".study.json"):
            p.error("Use a registered study in the run root.")
        d=read(study)
        if sha(Path(d["forecast"]))!=d["forecast_sha256"]:
            p.error("A frozen forecast changed.")
        dst=study.with_name(study.name.replace(".study.json","_"+a.tag+".study.json"))
        if dst.exists() or a.receipt.exists():
            p.error("Preserve existing records.")
        docs[study]=(d,dst)
        for case in d["profiles"].values():
            k=case["job"]
            j=a.root/"jobs"/k
            old_lease=a.root/"leases"/(k+".json")
            new_key=k+"_"+a.tag
            new_lease=a.root/"leases"/(new_key+".json")
            if sha(Path(case["plan"]))!=case["plan_sha256"]:
                p.error("A frozen portfolio plan changed.")
            if old_lease.exists():
                continue
            if any(x.exists() for x in (new_lease,a.root/"jobs"/new_key,a.root/new_key)):
                p.error(f"Use a fresh scope for {k}.")
            spawn=read(j/"spawn.json")
            command=spawn["command"]
            if (Path(command[2]).name!="gpu_scope.py" or
                    command[command.index("--receipt")+1]!=str(old_lease) or
                    command[command.index("--plan")+1]!=case["plan"] or
                    command[command.index("--out")+1]!=str(a.root/k) or
                    command[command.index("--gpus")+1]!=",".join(map(str,case["physical"]))):
                p.error(f"Guard does not match the registered scope: {k}.")
            prior[k]=(j,old_lease,new_lease,new_key,spawn)
    jobs={k:x[-1] for k,x in prior.items()}

    def depth(k,seen=()):
        if k in seen:
            raise ValueError("Cyclic guard dependencies.")
        command=jobs[k]["command"]
        deps=[Path(command[i+1]).stem for i,v in enumerate(command) if v=="--after-receipt"]
        return max([1+depth(d,(*seen,k)) for d in deps if d in jobs],default=0)

    statuses={}
    for k in sorted(prior,key=lambda x:(-depth(x),x)):
        j,lease,_,_,spawn=prior[k]
        if lease.exists():
            continue
        try:
            statuses[k]=pending_only(spawn,j,jobs)
        except (FileNotFoundError,ProcessLookupError):
            statuses[k]="GUARD_EXITED_DURING_CHECK"

    replace={}
    for k,v in statuses.items():
        if v!="CANCELLED_UNRESERVED_GUARD":
            continue
        _,old_lease,new_lease,_,_=prior[k]
        for _ in range(90):
            if old_lease.is_file():
                break
            sleep(.1)
        r=read(old_lease)
        if r["status"]!="CANCELLED_BEFORE_RESERVATION" or r["started_epoch"] is not None:
            raise ValueError(f"Unexpected reservation receipt for {k}.")
        replace[str(old_lease)]=str(new_lease)
    renewed={}
    for k,(_,old_lease,_,name,spawn) in prior.items():
        if str(old_lease) not in replace:
            continue
        command=[replace.get(x,x) for x in spawn["command"]]
        command[command.index("--wait")+1]=str(a.wait)
        command[command.index("--out")+1]=str(a.root/name)
        renewed[k]=dict(name=name,command=command,old_lease_sha256=sha(old_lease))
    revisions={}
    for src,(d,dst) in docs.items():
        for case in d["profiles"].values():
            old=case["job"]
            if old in renewed:
                case["source_job"]=old
                case["job"]=renewed[old]["name"]
        d["renewed_from"]=dict(path=str(src),sha256=sha(src))
        write(dst,d)
        revisions[str(dst)]=sha(dst)
    write(a.receipt,dict(scope="UNRESERVED_GUARD_RENEWAL",epoch=time(),status=statuses,
                        renewed=renewed,studies=revisions))
    for job in renewed.values():
        subprocess.run([str(a.controller),"-B","-m","poc_flashvep.pdv_dense_motivation.detach",
                        "--job",str(a.root/"jobs"/job["name"]),"--cwd",str(a.worktree),
                        "--",*job["command"]],cwd=a.worktree,check=True)
    print(len(renewed),"unreserved waits renewed;",len(prior)-len(renewed),"kept unchanged")


if __name__=="__main__":
    main()
