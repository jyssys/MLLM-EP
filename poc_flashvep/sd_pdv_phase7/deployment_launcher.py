"""Run one frozen held-out arm on its reserved physical GPUs."""

import argparse
from pathlib import Path
import sys
from time import time
from types import SimpleNamespace
from unittest.mock import patch

from .common import digest, read, write
from .test_contracts import BurstyRandom


GRAPH=["--shared-policy","bounded","--shared-merge-us","250",
       "--shared-transport","mapped_host","--shared-control","packed",
       "--shared-single-view","--shared-telemetry","--shared-draft-graph","FULL_DECODE_ONLY"]


def registered_arm(lock,case_id,group):
    matches=[c for c in lock["cases"] if c["case"]==case_id]
    if len(matches)!=1:
        raise ValueError("The selection receipt has no unique case.")
    c=matches[0]
    b=c["baseline_selection"]
    if group=="native":
        pool=[l["name"] for l in c["candidate_layouts"]]
        first=[c["predictions"][m]["best_effort"] for m in ("M2","M1","M0")]
        layouts=list(dict.fromkeys([x for x in first if x in pool]+pool))
        method,k=c["method"],c["k"]
    elif group=="external":
        layouts=[b["B8"]] if b.get("B8") else []
        method,k=c["method"],c["k"]
    elif group=="ar":
        layouts=[x for x in dict.fromkeys((b.get("B9a"),b.get("B9p"),"agg")) if x]
        method,k="ar",0
    else:
        raise ValueError("Unknown group.")
    if not layouts:
        raise ValueError("No registered arm in this group.")
    return c,layouts,method,k


def serving_args(c,layouts,method,k,gpus,port,cache,out,group,repeat):
    if list(map(int,gpus.split(",")))!=c["gpus"]:
        raise ValueError("The lease does not match the registered physical GPUs.")
    if repeat>=c.get("repeats",1) or repeat<0:
        raise ValueError("This independent start was not registered.")
    if group=="native":
        # Rotate launch order across repeat starts without changing any
        # candidate's prompt order or arrival schedule.
        i=repeat%len(layouts)
        layouts=layouts[i:]+layouts[:i]
    bank=Path(c["bank"])
    if digest(bank)!=c["bank_sha256"]:
        raise ValueError("The launch input hash does not match the selection lock.")
    arr="poisson" if c["arrival"]=="bursty" else c["arrival"]
    return ["--gpus",gpus,"--out",str(out),"--method",method,"--k",str(k),"--layouts",",".join(layouts),
            "--pools",str(bank.parent),"--split","confirm","--workloads",f"{c['workload']}:{c['qps']}",
            "--n",str(c["n"]),"--warm",str(c["warm"]),"--seed",str(c["seed"]),"--port",str(port),
            "--cache",str(cache/f"cache_{method}"),"--timeout","600","--context",str(c["context"]),
            "--arrival",arr,"--monitor-memory",*(GRAPH if group=="external" else [])]


def continue_args(cmd,completed):
    """Keep the locked layout order, minus validated complete receipts."""
    i=cmd.index("--layouts")+1
    planned=cmd[i].split(",")
    complete=set(completed)
    if not complete<=set(planned):
        raise ValueError("Recovered layout is not part of the registered arm.")
    remaining=[label for label in planned if label not in complete]
    if not remaining:
        raise ValueError("This registered arm has no missing layout to run.")
    return cmd[:i]+[",".join(remaining)]+cmd[i+1:]


def recovered_layouts(receipts,out,lock_sha,case,group,repeat,locked_at):
    from .evaluation import read_arms

    for f in receipts:
        if (f.parent.resolve()!=out.parent.resolve()
                or not f.name.startswith("b_eval_") or not f.name.endswith(".deployment.json")):
            raise ValueError("Prior arm receipt must be in the same experiment runs directory.")
        r=read(f)
        if (r["case"],r["group"],r["repeat"])!=(case["case"],group,repeat):
            raise ValueError("Prior arm does not match the registered case, group and start.")
    arms,_=read_arms(out.parent.parent,lock_sha,{case["case"]:case},locked_at,receipt_files=receipts)
    return sorted({a["layout"] for a in arms})


def main():
    from ..sd_pdv_motivation_discovery import serve as native
    from ..sd_pdv_phase6 import serve

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--lock-sha256",required=True)
    p.add_argument("--case",required=True)
    p.add_argument("--group",choices=("native","ar","external"),required=True)
    p.add_argument("--repeat",type=int,default=0)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--continue-from",type=Path,action="append",default=[],
                   help="Validate prior receipts and run only the missing registered layouts.")
    a=p.parse_args()
    if digest(a.lock)!=a.lock_sha256:
        p.error("The selection file changed after the launch was registered.")
    lock=read(a.lock)
    c,layouts,m,k=registered_arm(lock,a.case,a.group)
    if lock["completed_epoch"]>=time() or a.out.exists():
        p.error("The online arm must follow the sealed selection.")
    cmd=serving_args(c,layouts,m,k,a.gpus,a.port,a.cache_root,a.out,a.group,a.repeat)
    preserved=[]
    if a.continue_from:
        preserved=recovered_layouts(a.continue_from,a.out,a.lock_sha256,c,a.group,a.repeat,
                                    lock["completed_epoch"])
        cmd=continue_args(cmd,preserved)
    receipt=a.out.with_suffix(".deployment.json")
    write(receipt,dict(epoch=time(),lock_sha256=a.lock_sha256,case=c["case"],group=a.group,
                       repeat=a.repeat,args=cmd,profile="off",configured_arrival=c["arrival"],
                       continued_from=[str(f) for f in a.continue_from],
                       preserved_layouts=preserved,launcher_source_sha256=digest(Path(__file__))))
    with patch.object(sys,"argv",[sys.argv[0],*cmd]):
        if c["arrival"]=="bursty":
            with patch.object(native,"random",SimpleNamespace(Random=BurstyRandom)):
                serve.main()
        else:
            serve.main()


if __name__=="__main__":
    main()
