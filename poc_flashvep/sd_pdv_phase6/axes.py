"""Summarize measured SD changes and matched fixed-load GPU-budget slices."""

import argparse
from collections import defaultdict
from pathlib import Path

from .account import read
from .evidence import csv_out, dump


def compare(cells):
    sd=defaultdict(list)
    scaling=defaultdict(list)
    for c in cells:
        trace=(c["workload"],c["qps"],c["prompt_sha256"],c["arrival_sha256"],c["duration_class"],c["apc"])
        sd[trace+(c["gpus"],)].append(c)
        scaling[trace+(c["method"],c["k"])].append(c)
    axes=[]
    for key,group in sorted(sd.items()):
        if len({(x["method"],x["k"]) for x in group})<2:
            continue
        for c in sorted(group,key=lambda x:(x["method"],x["k"])):
            ratios=sorted((d for d in c["deployments"] if d["family"]=="P/DV" and d["every_start_slo"]),
                          key=lambda d:(-d["goodput"],d["layout"]))
            first=ratios[0] if ratios else None
            second=ratios[1] if len(ratios)>=2 else None
            advantage=(first["goodput"]/second["goodput"]-1) if first and second and second["goodput"] else None
            winner=c["eligible_order"][0] if c["eligible_order"] else None
            axes.append(dict(
                workload=key[0],qps=key[1],prompt_sha256=key[2],arrival_sha256=key[3],
                duration_class=key[4],gpus=key[6],gpu_budget=c["gpu_budget"],method=c["method"],k=c["k"],
                local_slo_winner=winner,region=c["observed_region"],
                native_pdv_best=first["layout"] if first else None,
                native_pdv_second=second["layout"] if second else None,
                native_pdv_ratio_gap=advantage,
                native_pdv_ratio_scope=("NEAR_TIE" if second and second["goodput"]>=.95*first["goodput"]
                                        else "OBSERVED_RANK" if second else "NO_ELIGIBLE_PAIR"),
                best_ratio_starts=first["starts"] if first else None,
                second_ratio_starts=second["starts"] if second else None,
                best_ratio_goodput=first["goodput"] if first else None,
                second_ratio_goodput=second["goodput"] if second else None))
    fixed=[]
    for key,group in sorted(scaling.items()):
        if len({x["gpu_budget"] for x in group})<2:
            continue
        for c in sorted(group,key=lambda x:(x["gpu_budget"],x["gpus"])):
            for deploy in c["deployments"]:
                fixed.append(dict(
                    workload=key[0],qps=key[1],prompt_sha256=key[2],arrival_sha256=key[3],
                    duration_class=key[4],gpu_budget=c["gpu_budget"],gpus=c["gpus"],method=c["method"],k=c["k"],
                    layout=deploy["layout"],slo_eligible=deploy["every_start_slo"],
                    starts=deploy["starts"],ttft_p95=deploy["ttft_ms_p95"],tpot_p95=deploy["tpot_ms_p95"],
                    e2e_p95=deploy["e2e_ms_p95"],goodput=deploy["goodput"],
                    goodput_per_gpu=deploy["goodput"]/c["gpu_budget"],region=c["observed_region"]))
    return axes,fixed


def simultaneous(cells):
    for c in cells:
        feasible=[r for r in c["deployments"] if r["every_start_slo"]]
        agg=[r for r in feasible if r["family"]=="Agg"]
        native=[r for r in feasible if r["family"]=="P/DV"]
        if not agg or not native:
            continue
        strong=max(agg,key=lambda a:a["goodput"])
        for row in native:
            ft=1-row["ttft_ms_p95"]/strong["ttft_ms_p95"]
            pt=1-row["tpot_ms_p95"]/strong["tpot_ms_p95"]
            if ft>0 and pt>0:
                yield dict(workload=c["workload"],qps=c["qps"],gpu_budget=c["gpu_budget"],
                           method=c["method"],k=c["k"],arrival_sha256=c["arrival_sha256"],
                           prompt_sha256=c["prompt_sha256"],gpus=c["gpus"],duration_class=c["duration_class"],
                           agg=strong["layout"],pdv=row["layout"],ttft_improvement_fraction=ft,
                           tpot_improvement_fraction=pt,at_least_five_percent_in_both=ft>=.05 and pt>=.05,
                           dominates_all_eligible_agg=all(row["ttft_ms_p95"]<z["ttft_ms_p95"] and
                               row["tpot_ms_p95"]<z["tpot_ms_p95"] for z in agg),
                           agg_goodput=strong["goodput"],pdv_goodput=row["goodput"],
                           candidate_starts=row["starts"],reference_starts=strong["starts"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--regions",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True)
    cells=read(a.regions)
    axes,fixed=compare(cells)
    joint=list(simultaneous(cells))
    csv_out(a.out/"sd_configuration_matched_axes.csv",axes)
    csv_out(a.out/"fixed_load_matched_budgets.csv",fixed)
    csv_out(a.out/"ttft_tpot_simultaneous_candidates.csv",joint)
    dump(a.out/"axis_counts.json",dict(sd_configuration_rows=len(axes),fixed_load_rows=len(fixed),
                                      simultaneous_latency_candidates=len(joint),
                                      evidence="Matched observations; no fitted selector."))


if __name__=="__main__":
    main()
