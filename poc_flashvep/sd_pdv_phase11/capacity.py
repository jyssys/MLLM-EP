"""Fit class and K profiles from past Native online serving only."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from ..sd_pdv_phase7.candidate_registry import native_layout
from ..sd_pdv_phase7.common import digest, read, stable_rank, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.latency_predictor import SLO
from ..sd_pdv_phase7.service_demand_model import DemandFit
from ..sd_pdv_phase10.records import KS, cohort
from .routing import request_class


def q(values, pct):
    return float(np.quantile(values, pct)) if len(values) else None


def class_metrics(samples, rates, pref, target):
    rows = np.asarray(samples,dtype=float)
    if not len(rows):
        return {}
    # [input length, cap, output, TTFT, TPOT, E2E, positive gap p95,
    # reported rounds, drafted count, accepted count]
    count=int(len(rows))
    out=rows[:,2]
    tpot=rows[:,4]
    spec=rows[rows[:,7]>0]
    next_round=(spec[:,5]-spec[:,3])/spec[:,7] if len(spec) else []
    progress=(spec[:,2]-1)/spec[:,7] if len(spec) else []
    service=target.pass_vector(rows[:,3:7],rows[:,1],np.ones(count,dtype=bool))
    return dict(n=count,n_spec=len(spec),input_p50=q(rows[:,0],.5),
        output_p50=q(out,.50),output_mean=float(out.mean()),
        capacity_tok_s=q(rates,.85),capacity_proxy_runs=len(rates),p_gpu_ms=q(pref,.50),
        tpot_p50_ms=q(tpot,.5),tpot_p95_ms=q(tpot,.95),
        tpot_tail_factor=q(tpot,.95)/max(.05,q(tpot,.5)),
        ttft_p95_ms=q(rows[:,3],.95),e2e_p95_ms=q(rows[:,5],.95),gap_p95_ms=q(rows[:,6],.95),
        joint_past_pass=float(service.mean()),joint_past_pass_count=int(service.sum()),
        round_ms=q(next_round,.5),round_p95_ms=q(next_round,.95),
        progress=q(progress,.5),
        acceptance=float(spec[:,9].sum()/spec[:,8].sum()) if len(spec) and spec[:,8].sum() else None)


def collect_profile(method, runs, demand, include_progress=True):
    points=defaultdict(list)
    by_domain=defaultdict(list)
    rates=defaultdict(list)
    pref=defaultdict(list)
    for r in runs:
        if r["method"]!=method or r["k"] not in KS[method]:
            continue
        layout=native_layout(r["layout"],r["budget"])
        if not layout.p or max(layout.p_tp,layout.dv_tp)!=1:
            continue
        if r["summary"]["completed"] < .95*r["summary"]["offered"]:
            continue
        if not r["summary"]["output_tok_s"]:
            continue
        s=r["features"]
        sub=r["rows"]
        # Take at most 128 uniformly spaced observations from one start.
        # This prevents a baseline with repeated evaluation documents from
        # dominating both candidate policies' training budgets.
        sample=[sub[i] for i in np.linspace(0,len(sub)-1,min(128,len(sub)),dtype=int)]
        focus=[dict(input_tokens=x[0],cap=x[1],natural=x[2],domain=x[3]) for x in sample]
        pm=demand.workload(method,r["k"],layout,s,focus,"M1")["p_gpu_ms"]
        covered=set()
        for x in sample:
            if not x[6] or x[5]<2 or any(z is None for z in x[7]):
                continue
            cls=request_class(x[0],x[1],x[2])
            stat=(x[8] or [0,0,0])[:3] if include_progress else [0,0,0]
            srow=[x[0],x[1],x[5],*x[7],*stat]
            for dest in ("all",cls):
                points[r["k"],dest].append(srow)
                by_domain[r["k"],dest,x[3]].append(srow)
                covered.add(dest)
        for dest in covered:
            rates[r["k"],dest].append(r["summary"]["output_tok_s"]/layout.dv)
            pref[r["k"],dest].append(pm)
    profiles={}
    flat=[]
    for k in KS[method]:
        general=class_metrics(points[k,"all"],rates[k,"all"],pref[k,"all"],SLO(
            ttft_ms=2000,tpot_ms=10,burst_ms=100))
        if not general:
            continue
        by_class={}
        for (j,cls),z in sorted(points.items()):
            if k!=j or len(z)<16:
                continue
            slo=SLO(ttft_ms=5000 if cls in {"prefill","mixed"} else 2000,tpot_ms=10,burst_ms=100)
            s=class_metrics(z,rates[k,cls],pref[k,cls],slo)
            if s["round_ms"] is None:
                s["round_ms"]=s["tpot_p50_ms"]
            if s["progress"] is None:
                s["progress"]=1.
            s["domains"]={}
            for (j,c,domain),dr in sorted(by_domain.items()):
                if k==j and cls==c and len(dr)>=36:
                    t=class_metrics(dr,rates[k,cls],pref[k,cls],slo)
                    if t["round_ms"] is not None and t["progress"] is not None:
                        s["domains"][domain]=t
            by_class[cls]=s
            flat.append(dict(method=method,k=k,request_class=cls)|{i:j for i,j in s.items() if i!="domains"})
        if "all" in by_class:
            profiles[str(k)]=by_class
    return profiles,flat


def training(history, raw=None):
    arms={tag:read(history/f"history_{tag}.json") for tag in "ABC"}
    newly=[]
    if raw:
        for file in sorted((raw/"runs").glob("dev_*/*/0*_0.json")):
            try:
                r=cohort(file)
                data=read(file)
                dv=data.get("dv_workers",[])
                k={d["k"] for d in dv}
                if len(k)>1:
                    continue
                if k:
                    r["producer_k"]=r["k"]
                    r["k"]=k.pop()
                newly.append(r)
            except (ValueError, KeyError, TypeError, FileNotFoundError):
                continue
    arms["A"]+=newly
    return arms


def fit(out, history, prior, raw=None, separate=False):
    start=perf_counter()
    groups=training(history,raw)
    references=read(prior/"physical_training_anchors.json")
    boundaries=read(prior/"kv_training_anchors.json")
    variants={"all":[r for g in groups.values() for r in g]}
    if separate:
        size=min(map(len,groups.values()))
        for label, records in groups.items():
            variants[label]=records
            variants[label+"_equal"]=sorted(records,key=lambda r:stable_rank(8181,r["path"]))[:size]
    reports=[]
    out.mkdir()
    for name,runs in variants.items():
        demand=DemandFit(runs,references,boundaries)
        for method in KS:
            profiles,rows=collect_profile(method,runs,demand)
            path=out/(method+(f"_{name}" if name!="all" else "")+".json")
            write(path,dict(method=method,by_k=profiles,histories=name,count=len(runs),
                capacity_definition="85th percentile of historical online tok/s per DV worker. "
                                    "Not a measured saturation limit.",
                round_definition="Exposure from first to last token divided by reported steps. "
                                 "Not physical GPU time."))
            reports.extend(r|dict(history=name,source=str(path)) for r in rows)
    csv_write(out/"historical_capacity_model.csv",reports)
    write(out/"fit_receipt.json",dict(
        fit_wall_s=perf_counter()-start,history_counts={s:len(v) for s,v in groups.items()},
        corpus_sha256={str(f):digest(f) for f in sorted(history.glob("history_?.json"))},
        development_sources=sorted([r["path"] for r in groups["A"] if raw and r["path"].startswith(str(raw))]),
        fit_source_sha256=digest(Path(__file__)),no_heldout=True))
    print("Historical fit", {s:len(v) for s,v in groups.items()},len(reports),"strata",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("out","history","prior"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--raw",type=Path)
    p.add_argument("--separate",action="store_true")
    a=p.parse_args()
    fit(a.out,a.history,a.prior,a.raw,a.separate)


if __name__=="__main__":
    main()
