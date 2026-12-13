"""Compare observed class behavior without treating routed traffic as randomized."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..sd_pdv_phase7.common import read
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.summary import document_ci
from .evaluation import primary, quantify, speculate
from .routing import request_class


def by_class(data):
    rows=data["rows"]
    metrics=quantify(rows,primary(data["workload"]))
    return [(r,y,request_class(r["input_tokens"],r["expected_output_tokens"],r["natural"]))
            for r,y in zip(rows,metrics,strict=True)]


def cohort_summary(profile):
    vals=[y["values"][1] for _,y,_ in profile if y["values"][1] is not None]
    return dict(offered=len(profile),normal=sum(y["normal"] for _,y,_ in profile),
        passing=sum(y["passed"] for _,y,_ in profile),tpot_ms_p50=percentile(vals,.5),
        tpot_ms_p95=percentile(vals,.95),unique_documents=len({y["document"] for _,y,_ in profile}))|(
        speculate([r for r,_,_ in profile]))


def analyze(serving,out):
    rows=[]
    for name in ("development_online","heldout_online_serving"):
        with (serving/(name+".csv")).open(encoding="utf-8") as f:
            rows.extend(r for r in csv.DictReader(f) if r.get("evidence") in
                        {"DEVELOPMENT_SCREEN","SCREENING_HELDOUT","SUSTAINED_HELDOUT"})
    profiles=[]
    by_arm=defaultdict(list)
    for row in rows:
        path=Path(row["path"])
        data=read(path)
        by_work=defaultdict(list)
        arm={}
        for r,y,c in by_class(data):
            v=r.get("routing") or {}
            metric=r.get("speculative_decoding") or {}
            # A request may terminate before the first speculative step.
            # A missing observed K is distinct from verified zero speculation.
            k=v.get("dv_k", metric.get("num_spec_tokens"))
            by_work[c,k,v.get("dv_gpu")].append((r,y,c))
            arm[r["id"]]=(r,y,c)
        info={k:row[k] for k in ("run","method","layout","budget","qps","workload","evidence")}
        for (c,k,g),p in by_work.items():
            profiles.append(info|dict(system=row.get("system"),policy=row.get("policy"),
                request_class=c,dv_k=k,dv_gpu=g,
                scope="Observed routing association; no causal K estimate.")|cohort_summary(p))
        if (row["evidence"]=="DEVELOPMENT_SCREEN" and row["heterogeneous"]=="False"
                and "dv" in row["layout"] and row["policy"]=="rr"):
            key=tuple(row[k] for k in ("method","qps","layout","workload","gpus",
                                       "offered","arrival_seed","arrival","prompt_order_sha256",
                                       "producer_k"))
            by_arm[key].append((row,arm))
    compare=[]
    for arms in by_arm.values():
        for (a,x),(b,y) in combinations(arms,2):
            if a["workers_k"]==b["workers_k"] or x.keys()!=y.keys():
                continue
            pairs=defaultdict(list)
            z1=min(r["scheduled"] for r,_,_ in x.values())
            z2=min(r["scheduled"] for r,_,_ in y.values())
            if any(abs((x[i][0]["scheduled"]-z1)-(y[i][0]["scheduled"]-z2))>2e-6
                    for i in x):
                continue
            for i,(r,t,c) in x.items():
                u,v,d=y[i]
                if (c==d and r["prompt_sha256"]==u["prompt_sha256"] and
                        r["expected_output_tokens"]==u["expected_output_tokens"] and
                        r["natural"]==u["natural"] and
                        t["values"][1] is not None and v["values"][1] is not None):
                    pairs[c].append(dict(document=t["document"],
                        delta=v["values"][1]-t["values"][1],exact=r["output_ids"]==u["output_ids"]))
            for c,pair in sorted(pairs.items()):
                exact=[r for r in pair if r["exact"]]
                compare.append({k:a[k] for k in ("method","layout","budget","qps","workload","producer_k")}|
                    dict(request_class=c,run_a=a["run"],run_b=b["run"],dv_a=a["workers_k"],
                         dv_b=b["workers_k"],pairs=len(pair),exact_output_pairs=len(exact),
                         unique_documents=len({r["document"] for r in pair}),
                         mean_tpot_delta_b_minus_a_ms=mean(r["delta"] for r in pair),
                         mean_tpot_delta_ci95_ms=document_ci(pair,lambda r:r["delta"]),
                         exact_output_mean_delta_ms=mean(r["delta"] for r in exact) if exact else None,
                         exact_output_delta_ci95_ms=document_ci(exact,lambda r:r["delta"]),
                         evidence="MATCHED_CLASS_DEVELOPMENT_SCREEN"))
    out.mkdir()
    csv_write(out/"class_worker_results.csv",profiles or [{"evidence":"UNMEASURED"}])
    csv_write(out/"class_k_comparison.csv",compare or [{"evidence":"UNMEASURED"}])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("serving","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    analyze(a.serving,a.out)


if __name__=="__main__":
    main()
