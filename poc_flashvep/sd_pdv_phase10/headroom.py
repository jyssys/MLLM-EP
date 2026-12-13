"""Measure offline headroom only within matched online candidate sets."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from ..sd_pdv_phase7.candidate_registry import native_layout
from ..sd_pdv_phase7.common import read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.latency_predictor import SLO
from .correctness import gates
from .records import ALTERNATE, FIXED_K, KS, PRIMARY, aggregate_result, iter_current, pair_key


def best(rows):
    return max((r for r in rows if r["eligible"]), default=None,
               key=lambda r:(r["goodput"],-r["tp95"],-r["k"],r["layout"]))


def best_key(r):
    return (r["k"], r["layout"]) if r else None


def verify_match(rows):
    if not rows:
        return
    source=rows[0]
    ref=[(a[0],a[1],a[2],a[9]) for a in source["rows"]]
    time=[a[4] for a in source["rows"]]
    for row in rows[1:]:
        if (ref!=[(a[0],a[1],a[2],a[9]) for a in row["rows"]] or any(
                abs(a-b)>2e-6 for a,b in zip(time,[z[4] for z in row["rows"]],strict=True))):
            raise ValueError(f"The candidate trace differs: {row['path']}")


def compare(rows, slo, gates=None):
    grouped=defaultdict(list)
    for r in rows:
        if r["method"] not in KS or r["budget"] < 3:
            continue
        layout=native_layout(r["layout"],r["budget"])
        if not layout.p or max(layout.p_tp,layout.dv_tp)!=1:
            continue
        grouped[(r["method"],*pair_key(r))].append(r)
    summaries=[]
    candidates=[]
    for (m,scenario,gpus), all_rows in grouped.items():
        verify_match(all_rows)
        runs=defaultdict(list)
        for r in all_rows:
            if gates is not None and not gates.get((m,r["k"],r["budget"],r["layout"]),False):
                continue
            runs[(r["k"],r["layout"])].append(aggregate_result(r,slo))
        budgets=all_rows[0]["budget"]
        rows=[]
        for (k,layout), group in sorted(runs.items()):
            row=group[0] | dict(goodput=median([r["goodput"] for r in group]),
                attainment=median([r["attainment"] for r in group]),
                tp95=median([r["tp95"] for r in group]),
                minimum_attainment=min(r["attainment"] for r in group),
                eligible=all(r["attainment"] >= slo.minimum for r in group),
                starts=len(group), measured_paths=[r["path"] for r in group],
                scope="QUALIFIED_CANDIDATE" if gates is not None else "DEVELOPMENT_SCREEN")
            rows.append(row)
            candidates.append(row)
        k0=FIXED_K[m]
        balanced=f"{budgets//2}p_{budgets-budgets//2}dv"
        fixed_k={k:best([r for r in rows if k==r["k"]]) for k in KS[m]}
        fixed_layout={l:best([r for r in rows if l==r["layout"]]) for _,l in runs}
        select_k=fixed_layout.get(balanced)
        select_layout=fixed_k[k0]
        sequential_k=fixed_k.get(select_k["k"]) if select_k else None
        sequential_layout=fixed_layout.get(select_layout["layout"]) if select_layout else None
        joint=best(rows)
        def gain(arm):
            return (joint["goodput"]/arm["goodput"]-1 if joint and arm and arm["goodput"] else None)
        summaries.append(dict(method=m,cohort=scenario,gpus=list(gpus),budget=budgets,
            workload=all_rows[0]["workload"],qps=all_rows[0]["features"]["qps"],
            requested_candidates=(budgets-1)*len(KS[m]),measured_candidates=len(rows),
            eligible_candidates=sum(r["eligible"] for r in rows),full_factorial=len(rows)==(budgets-1)*len(KS[m]),
            joint=best_key(joint),joint_goodput=joint["goodput"] if joint else None,
            fixed_k={str(k):best_key(r) for k,r in fixed_k.items()},
            fixed_k_goodput={str(k):r["goodput"] if r else None for k,r in fixed_k.items()},
            fixed_allocation={l:best_key(r) for l,r in fixed_layout.items()},
            fixed_allocation_goodput={l:r["goodput"] if r else None for l,r in fixed_layout.items()},
            allocated_at_fixed_k=best_key(select_layout), optimized_k_at_balanced=best_key(select_k),
            k_first=best_key(sequential_k),allocation_first=best_key(sequential_layout),
            gain_vs_fixed_k=gain(select_layout),gain_vs_balanced_allocation=gain(select_k),
            gain_vs_k_first=gain(sequential_k),gain_vs_allocation_first=gain(sequential_layout),
            rescued_fixed_k=bool(joint and not select_layout),
            distinct_best_ratios_across_k=len({r["layout"] for r in fixed_k.values() if r is not None})>1,
            scope="OFFLINE_MATCHED_CANDIDATE_ORACLE",
            qualification="FULL_TOKEN_GATE" if gates is not None else "DEVELOPMENT_SCREEN_ONLY"))
    return summaries,candidates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--correctness",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    receipts = [x for path in a.correctness for x in read(path)
                if all(k in x for k in ("method","k","budget","layout"))]
    registry = gates(read(a.prior),receipts)
    rejects = {}
    raw = list(iter_current(a.raw,"dev_",rejects))
    outputs = []
    entries = []
    for name, slo in (("STREAMING_10MS",PRIMARY),("STREAMING_20MS",ALTERNATE),("REFERENCE",SLO())):
        oracle, candidates = compare(raw,slo,registry)
        outputs.extend([r|{"slo":name} for r in oracle])
        entries.extend([r|{"slo":name} for r in candidates])
    a.out.mkdir()
    csv_write(a.out/"oracle_headroom.csv",outputs or [{"evidence":"NOT_RUN"}])
    csv_write(a.out/"joint_k_allocation_results.csv",entries or [{"evidence":"NOT_RUN"}])
    csv_write(a.out/"worker_allocation_candidates.csv",[
        dict(method=m,k=k,budget=n,layout=f"{x}p_{n-x}dv",prefill=x,generation=n-x,
             target_tp=1,global_budget=8192,
             status="QUALIFIED_GREEDY" if registry.get((m,k,n,f"{x}p_{n-x}dv")) else
                    "HOLD_CORRECTNESS" if (m,k,n,f"{x}p_{n-x}dv") in registry else "NOT_GATED")
        for m, values in KS.items() for k in values for n in (3,4,5,6,8) for x in range(1,n)])
    write(a.out/"headroom.json",dict(oracle=outputs,candidates=entries,exclusions=rejects,
        scope="Offline development oracle among actual, correctness-qualified arms."))
    print("Oracle scenarios:",len(outputs),"candidate observations:",len(entries),flush=True)


if __name__=="__main__":
    main()
