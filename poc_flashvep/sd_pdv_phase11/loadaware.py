"""Seal an optional historical load-aware contrast before held-out results."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from ..sd_pdv_phase7.common import digest, read, write
from .selection import POLICIES, choose, development_rows, freeze


def config(x):
    return (x["layout"],x["ks"],x["producer_k"]) if x else None


def proposal(raw, study, lock, points):
    book=read(raw/"inputs"/"manifest.json")
    cases=read(study)
    fixed_a=read(lock)
    dev=list(development_rows(raw,book))
    selections=[]
    for w,q in points:
        original=next(s for s in cases if s["workload"]==w)
        prior={r["system"]:r["configuration"] for r in fixed_a["arms"].values()
               if r["case_id"]==original["id"]}
        use=set(prior)&{"HOM","H8","H9"}
        if use!={"HOM","H8","H9"} or q not in original["sustained"]:
            continue
        new=original|dict(id=original["id"]+f"_pb_{q:g}".replace(".","p"),
            protocol="B",qps=[q],sustained=[q],target_qps=q,systems=sorted(use),
            protocol_a_lock_sha256=digest(lock))
        registry=read(Path(original["correctness"]))
        selected={}
        differences=[]
        for system in sorted(use):
            picked,_=choose(dev,new,system,POLICIES,registry)
            if picked:
                selected[system]=picked
            if config(picked)!=config(prior[system]):
                differences.append(system)
        if set(selected)==use:
            selections.append((new|dict(fixed=selected),differences))
    return selections


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","base","python"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("parent","scope","cpus"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--cutoff",type=int,required=True)
    p.add_argument("--after",action="append",default=[])
    p.add_argument("--at",action="append",nargs=2,required=True,metavar=("WORKLOAD","QPS"))
    a=p.parse_args()
    parent=a.raw/"decision_receipts"/a.parent
    lock=a.raw/("sealed_"+a.parent)/"selection_lock.json"
    while not (parent/"stage_receipt.json").is_file():
        if time()>a.cutoff-600:
            print("The fixed deployment was not sealed in time.",flush=True)
            return
        sleep(15)
    requests=proposal(a.raw,parent/"study.json",lock,[(w,float(q)) for w,q in a.at])
    root=a.raw/"decision_receipts"/a.scope
    root.mkdir(parents=True)
    write(root/"loadaware_proposals.json",dict(
        proposals=[dict(study=one,config_changes=delta) for one,delta in requests],
        protocol_A_lock_sha256=digest(lock),
        selection_scope="Nearest historical development QPS, not held-out performance."))
    needed=[row for row,delta in requests if delta]
    if not needed:
        print("No qualified load-aware contrast changes the fixed deployment.",flush=True)
        return
    study=root/"study.json"
    write(study,needed)
    sealed=a.raw/("sealed_"+a.scope)
    freeze(a.raw,study,a.raw/"inputs",sealed)
    jobs=read(sealed/"heldout_commands.json")
    gpus=needed[0]["gpus"]
    write(a.raw/"plans"/(a.scope+".json"),dict(track="C",gpus=",".join(map(str,gpus)),
                                            cutoff_epoch=a.cutoff,runs=jobs))
    subprocess.run([sys.executable,"-B","-m",__package__+".launch","--root",str(a.raw),
        "--base",str(a.base),"--scope",a.scope,"--python",str(a.python),
        "--cpus",a.cpus,*(arg for n in [a.parent,*a.after] for arg in ("--after",n))],check=True)


if __name__=="__main__":
    main()
