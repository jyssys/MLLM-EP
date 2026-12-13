"""Characterize Agg and P/DV without using architecture in the main search."""

import argparse
from collections import Counter,defaultdict
from itertools import product
from math import log2
from pathlib import Path
from statistics import median

from ..sd_pdv_phase7.candidate_registry import native_layout
from ..sd_pdv_phase7.common import read,write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.latency_predictor import SLO, measured
from .headroom import verify_match
from .records import FIXED_K, PRIMARY, iter_current, pair_key, pass_label


SERVICE = {"ttft":SLO(ttft_ms=500,tpot_ms=33,burst_ms=150),
           "balanced":SLO(ttft_ms=2000,tpot_ms=20,burst_ms=100),
           "streaming":SLO(ttft_ms=5000,tpot_ms=10,burst_ms=100)}


def eligible_arm(r):
    if r["method"] not in FIXED_K or r["k"]!=FIXED_K[r["method"]] or r["budget"]<3:
        return False
    l=native_layout(r["layout"],r["budget"])
    return max(l.target_tp,l.p_tp)==1 and r["features"]["n"]>=64


def p95(rows, metric):
    return median([r["summary"][metric]["p95"] for r in rows])


def queue_checked(rows):
    measured=[(r.get("elapsed_queue") or {}).get("queue_screen_pass") for r in rows]
    return all(measured) if all(x is not None for x in measured) else None


def score(rows, gate):
    values=[measured(r,gate) for r in rows]
    return dict(attainment=median([v["attainment"] for v in values]),
                feasible=all(v["attainment"]>=gate.minimum for v in values),
                goodput=median([v["goodput"] for v in values]))


def winner(agg, pd):
    if agg["feasible"]!=pd["feasible"]:
        return "Agg" if agg["feasible"] else "P/DV"
    if not agg["feasible"]:
        return "Neither"
    if .95*max(agg["goodput"],pd["goodput"])<=min(agg["goodput"],pd["goodput"]):
        return "Tie"
    return "Agg" if agg["goodput"]>pd["goodput"] else "P/DV"


def frontier(rows):
    """Evaluate dominance within a measured pair, never across offered loads."""
    for r in rows:
        labels={a:(r[f"{a}_ttft_p95_ms"],r[f"{a}_tpot_p95_ms"],r[f"{a}_e2e_p95_ms"])
                for a in ("agg","pd")}
        for a,b in (("agg","pd"),("pd","agg")):
            x,y=labels[a],labels[b]
            def nondominated(i):
                return not (y[0]<=x[0] and y[i]<=x[i] and (y[0]<x[0] or y[i]<x[i]))
            yield {k:r[k] for k in ("method","k","budget","gpus","scenario","width",
                                      "workload","qps","evidence")} | dict(
                layout="agg" if a=="agg" else r["pd_layout"],
                batch_tokens=8192, ttft_p95_ms=x[0], tpot_p95_ms=x[1], e2e_p95_ms=x[2],
                ttft_tpot_nondominated=nondominated(1),
                ttft_e2e_nondominated=nondominated(2),
                scope="MEASURED_MATCHED_PAIR_ONLY")


def tuned(available, history, match):
    f = match["features"]
    runs=defaultdict(list)
    for r in history:
        if (r["layout"] not in available or r["method"]!=match["method"] or
                r["k"]!=match["k"] or r["budget"]!=match["budget"] or r["scenario"]==match["scenario"]):
            continue
        x=r["features"]
        dist=abs(log2(x["qps"]/f["qps"]))+.7*abs(log2(x["input_mean"]/f["input_mean"]))
        dist+=.7*abs(x["natural"]-f["natural"])+ .45*(r["workload"]!=match["workload"])
        runs[r["layout"]].append((dist,r))
    ranked=[]
    for layout, options in runs.items():
        close=[x[1] for x in sorted(options,key=lambda item:(item[0],item[1]["path"]))[:4]]
        estim=score(close,PRIMARY)
        ranked.append((estim["feasible"],estim["goodput"],-p95(close,"tpot_ms"),layout))
    return max(ranked)[-1] if ranked else None


def comparisons(rows, historical, fresh):
    groups=defaultdict(list)
    for r in rows:
        if eligible_arm(r):
            groups[(r["method"],*pair_key(r))].append(r)
    outcomes=[]
    grid=[]
    for (method, scenario, gpus), rs in groups.items():
        g=defaultdict(list)
        for r in rs:
            g[r["layout"]].append(r)
        if not g.get("agg"):
            continue
        sample=rs[0]
        b=sample["budget"]
        default=f"{b//2}p_{b-b//2}dv"
        options={"FIXED_BALANCED":default}
        if all(r["path"].startswith(str(fresh)+"/") for r in rs):
            choice=tuned(set(g)-{"agg"},historical,sample)
            if choice:
                options["TUNED_ON_OLDER_DEVELOPMENT"]=choice
        for typ,name in options.items():
            if not g.get(name):
                continue
            a,d=g["agg"],g[name]
            verify_match(a+d)
            ttft=p95(d,"ttft_ms")/p95(a,"ttft_ms")
            tpot=p95(d,"tpot_ms")/p95(a,"tpot_ms")
            aq,dq=queue_checked(a),queue_checked(d)
            base=dict(method=method,k=sample["k"],budget=b,gpus=list(gpus),scenario=scenario,
                width=typ,pd_layout=name,workload=sample["workload"],qps=sample["features"]["qps"],
                natural=sample["features"]["natural"],input_mean=sample["features"]["input_mean"],
                output_cap_mean=sample["features"]["cap_mean"],
                agg_queue_screen=aq,pd_queue_screen=dq,common_queue_screen=(aq and dq)
                if aq is not None and dq is not None else None,
                evidence="NEW_ONLINE" if all(r["path"].startswith(str(fresh)+"/") for r in a+d) else "REUSED_ONLINE",
                agg_paths=[r["path"] for r in a],pd_paths=[r["path"] for r in d])
            outcome=base | dict(ttft_ratio=ttft,tpot_ratio=tpot,quadrant=pass_label(ttft,tpot,0.),
                practical_quadrant=pass_label(ttft,tpot),agg_ttft_p95_ms=p95(a,"ttft_ms"),
                pd_ttft_p95_ms=p95(d,"ttft_ms"),agg_tpot_p95_ms=p95(a,"tpot_ms"),
                pd_tpot_p95_ms=p95(d,"tpot_ms"),agg_e2e_p95_ms=p95(a,"e2e_ms"),pd_e2e_p95_ms=p95(d,"e2e_ms"))
            for service, contract in SERVICE.items():
                x,y=score(a,contract),score(d,contract)
                outcome |= {f"{service}_winner":winner(x,y),f"{service}_agg_pass":x["feasible"],
                            f"{service}_pd_pass":y["feasible"],f"{service}_agg_goodput":x["goodput"],
                            f"{service}_pd_goodput":y["goodput"]}
            outcomes.append(outcome)
            short={k:v for k,v in base.items() if not k.endswith("_paths")}
            for t,h,gap in product((500,1000,2000,5000),(5,10,20,33),(50,100,150)):
                gate=SLO(ttft_ms=t,tpot_ms=h,burst_ms=gap)
                x,y=score(a,gate),score(d,gate)
                grid.append(short | dict(ttft_slo_ms=t,tpot_slo_ms=h,burst_slo_ms=gap,
                    winner=winner(x,y),agg_eligible=x["feasible"],pd_eligible=y["feasible"],
                    agg_attainment=x["attainment"],pd_attainment=y["attainment"],
                    agg_goodput=x["goodput"],pd_goodput=y["goodput"],scope="OFFLINE_SLO_SENSITIVITY"))
    return outcomes,grid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--reuse",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    history=[r for key in "ABC" for r in read(a.history/f"history_{key}.json")]
    rejects={}
    rows=list(iter_current(a.raw,"dev_",rejects))
    for path in a.reuse:
        rows+=list(iter_current(path,("b_eval_","test_"),rejects))
    summary,grid=comparisons(rows,history,a.raw)
    a.out.mkdir()
    csv_write(a.out/"architecture_tradeoff.csv",summary)
    csv_write(a.out/"architecture_slo_sensitivity.csv",grid)
    csv_write(a.out/"architecture_pareto.csv",list(frontier(summary)))
    counts={}
    slices=defaultdict(Counter)
    for row in summary:
        key=row["width"]
        counts.setdefault(key,Counter())[row["practical_quadrant"]]+=1
        dimensions=dict(ALL="all",METHOD=row["method"],GPU_BUDGET=row["budget"],
                        WORKLOAD=row["workload"],QUEUE_SCREEN={
                            True:"BOTH_PASS_SHORT_SCREEN",False:"AT_LEAST_ONE_FAIL",
                            None:"UNKNOWN"}[row["common_queue_screen"]])
        for dimension,value in dimensions.items():
            slices[key,dimension,value][row["practical_quadrant"]]+=1
    csv_write(a.out/"architecture_tradeoff_counts.csv",[
        dict(allocation=key,dimension=dimension,category=value,practical_quadrant=label,
             scenarios=n,total_in_category=sum(rows.values()))
        for (key,dimension,value),rows in slices.items() for label,n in sorted(rows.items())])
    write(a.out/"architecture_receipt.json",
          dict(outcomes=summary,counts=counts,excluded=rejects))
    print("Matched architecture scenarios:",len(summary),counts,flush=True)


if __name__ == "__main__":
    main()
