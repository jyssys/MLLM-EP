"""Summarize held-out model statistics and keep undefined regret absent."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median


def present(rows,field):
    return [r[field] for r in rows if r.get(field) is not None]


def analyze(data):
    by=defaultdict(list)
    cell_count=defaultdict(list)
    for cell in data["groups"]:
        for r in cell["models"]:
            by[r["model"]].append(r)
            cell_count[r["model"]].append(len(cell["candidates"]))
    summary={}
    for name,rows in by.items():
        regret=present(rows,"held_regret")
        latent=present(rows,"final_mape")
        rank=present(rows,"rank_correlation")
        recall=present(rows,"best_in_top3")
        conf=[r["feasibility_confusion"] for r in rows if "feasibility_confusion" in r]
        summary[name]=dict(held_cells=len(rows),candidate_counts=cell_count[name],
                           median_final_p95_ape=median(latent) if latent else None,
                           median_goodput_absolute_error=median(y) if (y:=present(rows,"goodput_mae")) else None,
                           median_spearman=median(rank) if rank else None,
                           restricted_top3_recall=mean(recall) if recall else None,
                           cells_with_empirical_feasible_layout=len(regret),
                           median_placement_regret=median(regret) if regret else None,
                           worst_placement_regret=max(regret) if regret else None,
                           mean_qualified_gp_among_feasible_cells=mean(
                               r["qualifying_gp"] for r in rows if r["held_regret"] is not None) if regret else None,
                           median_decision_ms=median(d) if (d:=present(rows,"decision_ms")) else None,
                           selected_and_eligible=sum(r["qualifying_gp"]>0 for r in rows),
                           abstained=sum(r["deployment_choice"] is None for r in rows),
                           feasibility_counts={k:sum(c[k] for c in conf) for k in conf[0]} if conf else None)
    return dict(evidence=data["evidence"],collection_profile=data["calibration_measurement"],models=summary,
                measured_cells=len(data["groups"]),
                cells_without_eligible_placement=sum(x["empirical_best"] is None for x in data["groups"]),
                limitation="Per-cell prediction error uses all observed candidates. Regret excludes infeasible cells.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--optimizer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=json.loads(a.optimizer.read_text())
    report=analyze(data)
    invariant={"invariant_performance","replication_4gpu_invariant"}
    report["mode_slices"]={}
    for label,is_invariant in (("default_mode",False),("batch_invariance_control",True)):
        groups=[g for g in data["groups"] if (g["evaluation_family"] in invariant)==is_invariant]
        report["mode_slices"][label]=analyze(dict(data,groups=groups))
    with a.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
