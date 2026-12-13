"""Compare aggregate capacity priors on development only."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from .selection import development_rows


def limits(fit, classes, layout, ks, p_k):
    m=re.fullmatch(r"(\d+)p_(\d+)dv",layout)
    if not m:
        return None
    p,d=map(int,m.groups())
    if d!=len(ks):
        return None
    k_table=fit["by_k"]
    total=sum(classes.values())
    prefill=0.
    dv_worker_seconds=0.
    as_forced={}
    for c,v in classes.items():
        est=k_table.get(str(p_k),{})
        here=est.get(c,est.get("all",{}))
        if not here.get("p_gpu_ms"):
            return None
        prefill+=v/total*here["p_gpu_ms"]
        options=[]
        for k in ks:
            model=k_table.get(str(k),{})
            item=model.get(c,model.get("all",{}))
            if not item.get("capacity_tok_s") or not item.get("output_mean"):
                return None
            options.append(item["capacity_tok_s"]/item["output_mean"])
        # This assumes perfect class splitting within a DV pool, and no
        # batching interaction between classes. Do not treat it as capacity.
        as_forced[c]=sum(options)
        dv_worker_seconds+=v/total/sum(options)
    return dict(prefill_proxy_qps=p*1000/prefill,dv_proxy_qps=1/dv_worker_seconds,
                aggregate_proxy_qps=min(p*1000/prefill,1/dv_worker_seconds),
                per_class_dv_capacity_proxy=as_forced)


def analysis(raw,inputs,fitdir,out):
    manifest=read(inputs/"manifest.json")
    arms=list(development_rows(raw,manifest))
    records=[]
    cells=defaultdict(list)
    for r in arms:
        if (r["evidence"]=="DEVELOPMENT_SCREEN" and not r["heterogeneous"]
                and re.fullmatch(r"\d+p_\d+dv",r["layout"])):
            cells[r["method"],r["budget"],r["workload"],r["qps"]].append(r)
    models=sorted(fitdir.glob("*.json"))
    for (method,budget,w,qps),targets in sorted(cells.items()):
        best=max(targets,key=lambda r:(r["primary_feasible"],r["goodput"],-r["tpot_ms_p95"]))
        for model in (m for m in models if m.stem.startswith(method)):
            fit=read(model)
            mixing=manifest["banks"]["screen:"+w]["class_mix"]
            preds=[]
            for r in targets:
                capped=limits(fit,mixing,r["layout"],r["workers_k"],r["producer_k"])
                if capped:
                    preds.append((capped,r))
            p=max(preds,key=lambda row:row[0]["aggregate_proxy_qps"],default=None)
            info=dict(method=method,budget=budget,workload=w,qps=qps,history=fit["histories"],
                      cohort_budget=fit["count"],modeled_candidates=len(preds),
                      available_candidates=len(targets),measured_development_best=best["run"],
                      evidence="PREDICTED_DEVELOPMENT_ONLY",source=str(model),
                      scope="Capacity proxy; no future per-request output or acceptance. "
                            "Development prompts can overlap history. Not a held-out comparison.")
            if p:
                cap,r=p
                info|=cap|dict(model_choice=r["run"],model_choice_layout=r["layout"],
                  model_choice_ks=r["workers_k"],actual_development_goodput=r["goodput"],
                  actual_development_feasible=r["primary_feasible"],
                  development_regret=1-r["goodput"]/best["goodput"] if best["goodput"] else None)
            records.append(info)
    out.mkdir()
    csv_write(out/"history_comparison.csv",records or [{"evidence":"UNMEASURED"}])
    write(out/"history_comparison_receipt.json",dict(
        source_sha256={str(p):digest(p) for p in models},
        evaluated_cells=len(cells),rows=len(records),heldout_used=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("raw","inputs","fit","out"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    analysis(a.raw,a.inputs,a.fit,a.out)


if __name__=="__main__":
    main()
