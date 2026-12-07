"""Test phase-specific backlog information at matched, historical prefix cuts."""

import argparse
from collections import defaultdict
from math import log1p
from pathlib import Path

import numpy as np

from ..pdv_capacity_aware_placement.optimizer import save, sha
from .joint import read
from .signals import rates


def vector(history, deadline, mode="generic"):
    """Do not use drained completion, served future work, or a hidden clock."""
    b=history[-1]
    m=max(1,b["matured"])
    out=max(1,b["offered"])
    intervals=[rates(a,c) for a,c in zip(history[-3:],history[-2:])] if len(history)>=3 else (
        [rates(history[-2],b)] if len(history)>=2 else [])
    interval=intervals[-1] if intervals else None
    prior=intervals[-2] if len(intervals)>1 else interval
    def relative(k,t):
        return t.get(k+"_per_s",0.)/max(.05,t["offered_per_s"]) if t else 0.
    x=[log1p(b["cut_s"]/deadline),log1p(b["rung"]/32),b["matured"]/out,
       b["on_time_matured"]/m,b["outstanding"]/out,b["valid_settled"]/out,
       (b["completed_p95_s"] or 0.)/deadline,relative("outstanding",interval),
       relative("outstanding",prior),relative("valid_settled",interval)]
    if mode in ("phase","burst"):
        x.extend([b["v_outstanding"]/out,b["d_outstanding"]/out,b["v_active_candidates"]/out,
               b["blocking_v_outstanding"]/out,relative("v_outstanding",interval),
               relative("v_outstanding",prior),relative("d_outstanding",interval),
               relative("d_outstanding",prior),relative("v_submitted",interval)])
    if mode=="burst":
        x.extend([b.get("recent_v_peak_to_mean",0.),b.get("recent_v_p95_candidates",0.)])
    return x


def fit(rows, *, penalty=8.):
    if not rows or len({r["label"] for r in rows})<2:
        return None
    x=np.asarray([r["x"] for r in rows])
    z=x.mean(axis=0)
    s=np.maximum(x.std(axis=0),1e-6)
    x=np.c_[np.ones(len(x)), np.clip((x-z)/s,-6,6)]
    y=np.asarray([r["label"] for r in rows],dtype=float)
    beta=np.zeros(x.shape[1])
    penalty=np.diag([.01]+[penalty]*(x.shape[1]-1))
    for _ in range(25):
        mu=1/(1+np.exp(-np.clip(x@beta,-25,25)))
        w=mu*(1-mu)
        step=np.linalg.solve((x*w[:,None]).T@x+penalty,x.T@(y-mu)-penalty@beta)
        beta+=step
        if np.linalg.norm(step)<1e-7:
            break
    return dict(mean=z.tolist(),std=s.tolist(),beta=beta.tolist(),n=len(rows),bad=int(y.sum()))


def score(model, x):
    z=np.clip((np.asarray(x)-model["mean"])/model["std"],-6,6)
    return float(1/(1+np.exp(-np.clip(np.r_[1.,z]@model["beta"],-25,25))))


def historical(facts, *, mode, rung, target="instability"):
    # Group entire campaign recipe + arrival cohorts, not per-request rows
    # or per-GPU arms. Keep short cohorts in a separate SLO experiment.
    for r in facts:
        m=r["meta"]
        warm=m["warm"]
        service=m["sustained"]
        if not warm["qualified"] or not warm["shape_jit_qualified"] or m.get("run_purpose")=="SHAPE_PREPARATION":
            continue
        snapshots=[s for s in r["prefixes"] if s["rung"]<=rung]
        if not snapshots or snapshots[-1]["rung"]!=rung:
            continue
        deadline={"m1":30,"m2":180,"m3":60,"m4":180,"m5":60}[m["pair"]]
        if target=="instability":
            if service["label"] not in ("STABLE_OBSERVED","UNSTABLE_OBSERVED"):
                continue
            y=service["label"]=="UNSTABLE_OBSERVED"
        else:
            if m["count"]<512:
                continue
            y=sum(x["verified_by"][str(deadline)] for x in service["interior_windows"])<.9*sum(
                x["arrived"] for x in service["interior_windows"])
        key=(m["pair"],m["manifest_sha256"])
        yield dict(x=vector(snapshots,deadline,mode),label=int(y),group=":".join(key),path=m["path"],
                   layout=m["layout"],historical_burst=r["burst"].get("0.5"))


def accuracy(rows):
    if not rows:
        return {}
    truth=np.asarray([r["label"] for r in rows],dtype=float)
    p=np.asarray([r["p"] for r in rows])
    ac=(p>=.5)==truth
    pos=p[truth==1]
    neg=p[truth==0]
    auc=np.mean((pos[:,None]>neg)+.5*(pos[:,None]==neg)) if len(pos) and len(neg) else None
    return dict(n=len(rows),groups=len({r["group"] for r in rows}),positive=len(pos),
                acc=float(ac.mean()),brier=float(np.mean((p-truth)**2)),auc=float(auc) if auc is not None else None,
                false_feasible=int(sum((p<.5)&(truth==1))),false_infeasible=int(sum((p>=.5)&(truth==0))))


def blocked(rows):
    groups=defaultdict(list)
    for x in rows:
        groups[x["group"]].append(x)
    report=[]
    for key,test in groups.items():
        model=fit([x for shared,xs in groups.items() if shared!=key for x in xs])
        if model:
            report.extend(dict(x,p=score(model,x["x"])) for x in test)
    return dict(summary=accuracy(report),rows=report,all_history_fit=fit(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--facts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    entries=list(read(a.facts))
    out={}
    for rung in (32,64,128,256):
        for target in ("instability","deadline"):
            for fields in ("generic","phase","burst"):
                key=f"{rung}_{target}_{fields}"
                out[key]=blocked(list(historical(entries,mode=fields,rung=rung,target=target)))
    save(a.out,dict(scope="OFFLINE_PREFIX_PROJECTION",facts_sha256=sha(a.facts),results=out,
        caveat="Blocked by model pair and manifest; correlated workloads and repeated starts remain. "
               "Observed origin and complete trace define labels, never features. This test is not a live selector."))
    for k,v in out.items():
        print(k,v["summary"])


if __name__=="__main__":
    main()
