"""Repeat a pre-declared capacity bracket without tuning the deployment."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from ..sd_pdv_phase7.common import digest, read, write
from .evaluation import scores
from .selection import freeze
from .study import confirmation


def boundaries(raw, lock, *, refine=False):
    result={}
    h=digest(lock)
    parent=read(lock)
    for run,arm in parent["arms"].items():
        data=[]
        for i,p in enumerate(arm["points"]):
            f=raw/"runs"/run/arm["layout"]/f"{i:02d}_{p['workload']}_0.json"
            if p["intended_sustained"] and f.is_file():
                row=scores(f,arm,h)[0]
                if row["evidence"]=="SUSTAINED_HELDOUT":
                    data.append(row)
        if data:
            case=arm["case_id"]
            result.setdefault(case,{})[arm["system"]]=data
    keep={}
    for case,arms in result.items():
        if not {"H9","H8","HOM"} <= arms.keys():
            continue
        tests=[{r["qps"]:r["primary_feasible"] for r in arms[s]}
               for s in ("H9","H8","HOM")]
        common=sorted(set.intersection(*(set(x) for x in tests)))
        if not common:
            continue
        # Repeat the high observed feasible load and the first higher failed
        # load. If none passed, repeat the lowest common sustained load.
        qualifying=[q for q in common if any(t[q] for t in tests)]
        lower=max(qualifying,default=common[0])
        higher=[q for q in common if q>lower]
        priorities=[lower]
        if higher:
            priorities.append(min(higher))
        if case.endswith("_w6"):
            # A change in the ordering of methods near the boundary can
            # require an earlier repeat even if one method passes higher.
            boundaries=[max([q for q in common if t[q]],default=common[0]) for t in tests]
            if min(boundaries) not in priorities:
                priorities.append(min(boundaries))
            # A large bracket may have a registered short point in the
            # middle. Promote at most one such load to a sustained test.
            # Use only the planned grid, not the short-run outcomes.
            if refine and qualifying and higher and min(higher)-lower>=4.:
                matched=[{x["qps"] for x in a["points"]}
                         for a in parent["arms"].values()
                         if a["case_id"]==case and a["system"] in {"HOM","H8","H9"}]
                grid=set.intersection(*matched)
                candidates=[q for q in grid if lower<q<min(higher)]
                if candidates:
                    middle=(lower+min(higher))/2
                    priorities.append(min(candidates,key=lambda q:(abs(q-middle),q)))
        keep[case]=sorted(priorities)
    return keep


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","base","python"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("first","scope","cpus"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--after",action="append",default=[])
    p.add_argument("--cutoff",type=int,required=True)
    p.add_argument("--ready",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    dependencies=[a.first,*a.after]
    while not all((a.raw/"leases"/(name+".json")).is_file() for name in dependencies):
        if time()>=a.cutoff-600:
            raise TimeoutError("No time remains for the independent starts.")
        sleep(15)
    if not a.ready:
        os.execv(sys.executable,[sys.executable,"-B","-m",__package__+".confirm",
                                 *sys.argv[1:],"--ready"])
    before=a.raw/("sealed_"+a.first)/"selection_lock.json"
    gate=a.raw/"decision_receipts"/a.first/"study.json"
    refine=a.cutoff-time()>=80*60
    keep=boundaries(a.raw,before,refine=refine)
    plan=confirmation(gate,before,keep)
    parent=a.raw/"decision_receipts"/a.scope
    parent.mkdir(parents=True)
    write(parent/"repeat_points.json",dict(points=keep,allow_grid_refinement=refine,
                                          scope="Repeat the shared bracket. With time, promote one existing short grid point to a sustained test. No configuration change.",
                                          previous_lock_sha256=digest(before)))
    if not plan:
        print("No common sustained bracket to repeat.",flush=True)
        return
    # Limit additional testing to the sustained natural and mixed settings.
    # The conditional inclusion is fixed before any held-out experiment.
    recurring=[x for x in plan if x["workload"] in {"w6","mix"}]
    for x in recurring:
        retain={"HOM","H8","H9","TP_PVD2","TP_PVD4"}
        x["systems"]=[s for s in reversed(x["systems"]) if s in retain]
        if "TP_PVD4" in x["systems"]:
            # Repeat one common anchor before spending the full 5-GPU
            # boundary budget. Keep the original TP deployment fixed.
            anchor=min(x["qps"])
            x["system_grids"]=(x.get("system_grids",{})|
                               {"TP_PVD4":dict(qps=[anchor],sustained=[anchor])})
    if not recurring:
        return
    study=parent/"study.json"
    write(study,recurring)
    locked=a.raw/("sealed_"+a.scope)
    freeze(a.raw,study,a.raw/"inputs",locked)
    gpus=",".join(map(str,recurring[0]["gpus"]))
    write(a.raw/"plans"/(a.scope+".json"),dict(gpus=gpus,track="C",cutoff_epoch=a.cutoff,
          runs=read(locked/"heldout_commands.json")))
    subprocess.run([sys.executable,"-B","-m",__package__+".launch","--root",str(a.raw),
                   "--base",str(a.base),"--scope",a.scope,"--python",str(a.python),
                   "--cpus",a.cpus,*(z for n in dependencies for z in ("--after",n))],check=True)


if __name__=="__main__":
    main()
