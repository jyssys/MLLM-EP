"""Calibrate a small, balanced Native runtime grid alongside controlled placement."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from . import baselines, demand, optimizer
from .matrix import FOUR, THREE
from .placement import from_measurement
from .plans import PAIRS, TWO, arm, suite


VARIANTS=("controlled", "v_room", "small_chunk")


def args(pair,variant):
    p=PAIRS[pair]
    g,v,vs,chunk=p.g_kv,p.v_kv,p.v_seqs,4096
    if variant=="v_room":
        room=4 if pair=="m1" else 2
        g,v,vs=g-room,v+room,vs+16
    if variant=="small_chunk":
        chunk=2048
    if variant not in VARIANTS:
        raise ValueError("Unknown calibration candidate.")
    flags=list(p.worker_args())
    for k,value in {"gen-kv":g,"v-kv":v,"v-seqs":vs,"gen-batch":chunk}.items():
        flags[flags.index("--"+k)+1]=str(value)
    return flags


def make(pair,budget,port,seed,selection):
    if pair not in ("m1","m3"):
        raise ValueError("The identical tuning budget applies to the two main scoring pairs.")
    layouts={2:TWO,3:THREE,4:FOUR}[budget]
    configs={k+"__"+profile:layouts[k] for k in (selection or layouts.keys()) for profile in VARIANTS}
    qlow,qhigh={2:(1.5,3.0),3:(2.0,4.0),4:(2.5,4.5)}[budget]
    if pair=="m3":
        qlow,qhigh=qlow*.8,qhigh*.8
    arms=[
        arm("beam4_1_tune",pair,qps=qhigh,count=48,arrival_seed=seed,manifest="cap_cal"),
        arm("bon4_tune",pair,algorithm="bon",qps=qlow,count=48,arrival_seed=seed,manifest="cap_cal"),
    ]
    return suite(pair,configs,arms,port=port,
                 settings={k:args(pair,k.rsplit("__",1)[1]) for k in configs})


def select(rows):
    cells=defaultdict(dict)
    for r in rows:
        if ("__" not in r["case"] or "tune" not in r["experiment"].lower().split("_")
                or r["pair"] not in ("m1","m3")):
            continue
        variant=r["case"].rsplit("__",1)[1]
        if variant not in VARIANTS:
            continue
        w=demand.from_run(r,optimizer.DEADLINES[r["pair"]])
        tag=(w.pair,w.budget,from_measurement(r).key,r["trace_key"])
        if variant in cells[tag]:
            raise ValueError("Two tuning attempts occupied the same candidate and trace.")
        cells[tag][variant]=dict(baselines.truth(r,w),path=r["path"],
            preemptions=sum((p.get("native_preemptions") or 0.) for p in r["native"].values()))
    summary=defaultdict(list)
    for (pair,budget,key,trace),observations in sorted(cells.items()):
        summary[pair,budget,key].append(dict(trace=trace,variants=observations))
    result={}
    for (pair,budget,key),samples in summary.items():
        # Record missing or unqualified trials. Never use a failed run as a
        # small denominator to select that variant.
        supported=[x for x in samples if set(x["variants"])==set(VARIANTS)]
        quality_gate=[]
        rank=[]
        for v in VARIANTS:
            xs=[x["variants"][v] for x in supported]
            if len(xs)<2 or not all(x["qualified_warm"] and x["p95_ms"] is not None for x in xs):
                continue
            if not all(x["accuracy"]>=o["variants"]["controlled"]["accuracy"]-.05
                       for x,o in zip(xs,supported,strict=True)):
                quality_gate.append(v)
                continue
            # Compare coverage first. Normalize valid goodput within a trace.
            fractions=[x["goodput"]/max(1e-9,max(p["goodput"] for p in o["variants"].values()))
                       for x,o in zip(xs,supported,strict=True)]
            rank.append((v,sum(x["eligible"] for x in xs),mean(fractions),
                         sum(x["preemptions"] for x in xs),mean(x["p95_ms"] for x in xs)))
        winners=sorted(rank,key=lambda x:(-x[1],-x[2],x[3],x[4],x[0]!="controlled",x[0]))
        chosen=winners[0][0] if winners else "controlled"
        result.setdefault(pair,{}).setdefault(str(budget),{})[key]=dict(
            profile=chosen,worker=args(pair,chosen),rank=winners,quality_guard=quality_gate,
            matched_traces=len(supported),receipts=samples)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="command",required=True)
    g=s.add_parser("grid")
    g.add_argument("--pair",required=True)
    g.add_argument("--budget",type=int,required=True)
    g.add_argument("--port",type=int,required=True)
    g.add_argument("--seed",type=int,required=True)
    g.add_argument("--case",action="append")
    g.add_argument("--out",type=Path,required=True)
    b=s.add_parser("select")
    b.add_argument("--out",type=Path,required=True)
    b.add_argument("--runs",type=Path,action="append",required=True)
    a=p.parse_args()
    if a.command=="grid":
        optimizer.save(a.out,make(a.pair,a.budget,a.port,a.seed,a.case))
    else:
        data=select(optimizer.read_training(a.runs))
        optimizer.save(a.out,data)
        print(json.dumps({"tuned_combinations":sum(len(v) for by_budget in data.values()
                                                  for v in by_budget.values())}))


if __name__=="__main__":
    main()
