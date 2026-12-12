"""Measure how a fixed-placement budget intervention changes a serving gap."""

import argparse
from pathlib import Path
from statistics import mean

from ..sd_pdv_phase7.common import read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.online_pair import join
from ..sd_pdv_phase8.summary import document_ci


TARGETS = ("ttft_ms","tpot_ms","e2e_ms","generation_ms","burst_p95_ms")


def evaluate(raw, local, control, treatment):
    paths=[raw/r["source"] for r in (local,control,treatment)]
    for k in ("same_gpu_set","budget","method","k","workload","qps"):
        if not local[k]==control[k]==treatment[k]:
            raise ValueError(f"Unmatched deployment comparison: {k}.")
    if local["layout"]==control["layout"] or control["layout"]!=treatment["layout"]:
        raise ValueError("Change the runtime control within the remote placement only.")
    baseline, remote, modified=map(read,paths)
    before=join(baseline,remote)
    after=join(baseline,modified)
    individual=[]
    for a,b in zip(before,after,strict=True):
        if a["document"]!=b["document"] or a["ordinal"]!=b["ordinal"]:
            raise ValueError("The three arms do not share request ordinals.")
        row=dict(document=a["document"],ordinal=a["ordinal"],
                 complete_in_all=a["both_complete"] and b["both_complete"],
                 output_equal_in_all=a["full_outputs_equal"] and b["full_outputs_equal"])
        for metric in TARGETS:
            original=a["delta_"+metric]
            changed=b["delta_"+metric]
            row["original_gap_"+metric]=original
            row["remaining_gap_"+metric]=changed
            row["gap_reduction_"+metric]=(original-changed if original is not None and
                                                                 changed is not None else None)
        individual.append(row)
    summaries=[]
    for scope,subset in (("ALL_MATCHED",[r for r in individual if r["complete_in_all"]]),
                         ("EQUAL_FULL_OUTPUT",[r for r in individual if r["output_equal_in_all"]])):
        for metric in TARGETS:
            old,remain,change=(k+metric for k in ("original_gap_","remaining_gap_","gap_reduction_"))
            measured=[r for r in subset if r[change] is not None]
            if not measured:
                continue
            reference_mean=mean(r[old] for r in measured)
            reduction=mean(r[change] for r in measured)
            summaries.append(dict(reference=local["arm"],remote_control=control["arm"],
                 tested_intervention=treatment["arm"],scope=scope,metric=metric,matched=len(measured),
                 documents=len({r["document"] for r in measured}), original_gap_mean=reference_mean,
                 difference_after_intervention_mean=mean(r[remain] for r in measured),
                 observed_gap_reduction_mean=reduction,mean_reduction_ci95=document_ci(measured,lambda x:x[change]),
                 reduction_divided_by_original_gap=(reduction/reference_mean if reference_mean>0 else None),
                 accounting="Paired request means. Not a physical or communication attribution."))
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--execution",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    valid={x["arm"]:x for x in read(a.execution) if x["evidence"]=="LOCKED_HELDOUT_ONLINE"}
    local,control="test_graph_pd","test_graph_pv8192"
    quantities=[]
    if local in valid and control in valid:
        for outcome in ("test_graph_pv4096","test_graph_prefill","test_graph_aggregate",
                        "test_graph_sass","test_graph_sass_matched"):
            if outcome in valid:
                quantities.extend(evaluate(a.raw,valid[local],valid[control],valid[outcome]))
    a.out.mkdir(parents=True,exist_ok=True)
    csv_write(a.out/"intervention_latency_gaps.csv",quantities or [dict(evidence="UNMEASURED")])
    write(a.out/"intervention_latency_gaps.json",quantities)


if __name__=="__main__":
    main()
