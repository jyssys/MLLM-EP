"""Matched stage ratios and fixed-load GPU-budget contrasts."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

from ..sd_pdv_phase2.review import write_csv


RATIOS=(("1p_2dv","2p_1dv"),("1pv_2d","2pv_1d"),
        ("1pd_2v_replicas","2pd_1v"))
MATCH=("method","k","workload","qps","prompt_order_sha256","arrival_schedule_sha256",
       "per_engine_kv_gib","apc","batch_invariant")


def comparable(r):
    return (r["correctness_only"]=="False" and
            r.get("observer_run",r["profile_offset"])=="False" and
            not r.get("runtime_gate") and r["method"]!="ar" and
            int(r["offered"])>=64 and r["ttft_ms"])


def ratios(rows):
    out=[]
    arms=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if comparable(r) and r["gpu_budget"]=="3":
            arms[(r["gpus"],*(r[k] for k in MATCH))][r["layout"]].append(r)
    for key,cell in arms.items():
        gpu,method,k,w,qps,*_=key
        for left,right in RATIOS:
            for a in cell.get(left,()):
                for b in cell.get(right,()):
                    ga,gb=float(a["goodput"]),float(b["goodput"])
                    goodput_gain=gb/ga-1 if ga else None
                    both=float(a["slo_attainment"])>=.90 and float(b["slo_attainment"])>=.90
                    status=(("NEAR_TIE" if abs(ga-gb)<=.05*max(ga,gb) else
                             "DIRECTIONAL_SCREENING") if both else "SLO_TRADEOFF")
                    out.append(dict(method=method,k=k,workload=w,qps=qps,gpus=gpu,
                                    family=a["family"],left_arm=left,right_arm=right,
                                    left_source=a["source"],right_source=b["source"],
                                    left_goodput=ga,right_goodput=gb,right_relative_delta=goodput_gain,
                                    left_slo_count=a["slo_count"],right_slo_count=b["slo_count"],
                                    offered=a["offered"],leader=right if gb>ga else
                                    (left if ga>gb else None),classification=status))
    return out


def budgets(rows):
    by_budget=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if comparable(r) and not r["requested_total_kv_gib"]:
            by_budget[tuple(r[k] for k in MATCH)][int(r["gpu_budget"])].append(r)
    out=[]
    for key,cells in by_budget.items():
        if len(cells)<2:
            continue
        method,k,w,qps,prompt,arrival,*_=key
        for n,arms in sorted(cells.items()):
            eligible=[r for r in arms if float(r["slo_attainment"])>=.90]
            leader=max(eligible,key=lambda r:(float(r["goodput"]),-float(r["e2e_ms"])),
                       default=None)
            out.append(dict(method=method,k=k,workload=w,qps=qps,prompt_hash=prompt,
                            trace_hash=arrival,gpu_budget=n,observed_layouts=len(set(
                                r["layout"] for r in arms)),leader=leader["layout"] if leader else None,
                            leader_goodput=leader["goodput"] if leader else None,
                            leader_source=leader["source"] if leader else None,
                            leader_gpus=leader["gpus"] if leader else None))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.online.open(newline="") as stream:
        data=list(csv.DictReader(stream))
    a.out.mkdir(parents=True,exist_ok=True)
    write_csv(a.out/"worker_ratio_contrasts.csv",ratios(data))
    write_csv(a.out/"fixed_load_budget_contrasts.csv",budgets(data))


if __name__=="__main__":
    main()
