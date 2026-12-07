"""Select a model on development runs and preserve the pre-final provenance."""

import argparse
import json
from pathlib import Path
from time import time

from . import capacity, cost, evaluate, optimizer, tuning


def groups(rows):
    train=[]
    dev=[]
    separate=[]
    for r in rows:
        label=set(r["experiment"].split("_"))
        if {"final","heldout"}&label or "cap_extended_" in r["dataset"] or r["dataset"]=="cap_math500_new":
            raise ValueError("A final trace cannot enter development selection.")
        if (label&{"tune","resident","observer","replay","contest","genroute","science","cacheprobe"}
                or {"warm","shape"}<=label or r["counter_period"]):
            separate.append(r)
        elif "dev" in label:
            dev.append(r)
        else:
            train.append(r)
    if not train or not dev:
        raise ValueError("Run independent calibration and development workloads.")
    if {r["trace_key"] for r in train}&{r["trace_key"] for r in dev}:
        raise ValueError("Exact traces overlap development and training. Freeze a separate cohort.")
    return train,dev,separate


def score(summary):
    # Choose for phase eligibility and tail regret. Median regret alone
    # would hide a few 100% failures in these small grids.
    present=[(int(k[1:]),v) for k,v in summary.items()
             if k.startswith("A") and k[1:].isdigit() and v["eligible_cells"]>0]
    if not present:
        raise ValueError("No eligible measured development result.")
    key=lambda x:(x[1]["unmeasured_choices"],x[1]["missed"],x[1]["p95_regret"],
                  x[1]["p90_regret"],x[1]["median_regret"],x[0])
    winner=min(present,key=key)
    # Within two percentage points at p95, retain the simpler ablation.
    plateau=[x for x in present if x[1]["unmeasured_choices"]==winner[1]["unmeasured_choices"]
             and x[1]["missed"]==winner[1]["missed"]
             and x[1]["p95_regret"]<=winner[1]["p95_regret"]+.02
             and x[1]["median_regret"]<=winner[1]["median_regret"]+.01]
    return min(plateau,key=lambda x:x[0])[0]


def anchors(summary,probes):
    counts={}
    for pair,data in sorted(summary.items()):
        counts[pair]=dict(search_shapes=[row["shape"] for row in data],
                       native_probe_paths=probes.get(pair,{}).get("paths",[]))
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,action="append",required=True)
    p.add_argument("--probe",type=Path,action="append",required=True)
    p.add_argument("--think-probe",action="append",default=[])
    p.add_argument("--score-profile",action="append",default=[])
    p.add_argument("--tp-profile",action="append",default=[])
    p.add_argument("--environment",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--levels",type=int,nargs="+",choices=cost.LEVELS,default=list(cost.LEVELS))
    p.add_argument("--reuse-level",type=Path,
                   help="Use a previously fixed ablation for new calibrated model pairs/budgets.")
    a=p.parse_args()
    data=optimizer.read_training(a.runs)
    train,dev,aux=groups(data)
    profiles=capacity.add_think_profiles(capacity.read_probes(a.probe),a.think_probe)
    capacity.add_score_profiles(profiles,a.score_profile,a.tp_profile)
    memory=json.loads(a.environment.read_text())
    tuned=tuning.select(aux)
    first=optimizer.fit_bundle(train,profiles,memory,levels=a.levels,runtime_choices=tuned)
    ordering=evaluate.evaluate(first,dev,levels=a.levels,top_k=3,scope="DEVELOPMENT")
    choice_source=None
    if a.reuse_level:
        receipt=json.loads(a.reuse_level.read_text())
        if receipt.get("evidence")!="CALIBRATION_AND_MODEL_DEVELOPMENT_NOT_FINAL":
            raise ValueError("Use a pre-held-out method choice.")
        chosen=receipt["level"]
        if chosen not in a.levels:
            raise ValueError("The previously selected ablation must still be fitted.")
        choice_source=optimizer.sha(a.reuse_level)
    else:
        chosen=score(ordering["summary"])
    # Refit the already selected independent model family on development
    # plus calibration. Report the previous split and fit separately.
    refit=optimizer.fit_bundle([*train,*dev],profiles,memory,levels=a.levels,runtime_choices=tuned)
    files=[*a.runs,*a.probe,a.environment,*(Path(x.split(":",1)[1]) for x in [*a.think_probe,*a.score_profile]),
           *(Path(x.split(":",2)[2]) for x in a.tp_profile),*([a.reuse_level] if a.reuse_level else [])]
    ids={str(f):optimizer.sha(f) for f in files}
    first["input_fingerprints"]=refit["input_fingerprints"]=ids
    optimizer.save(a.out/"development_bundle.json",first)
    optimizer.save(a.out/"development_evaluation.json",ordering)
    optimizer.save(a.out/"tuning.json",tuned)
    optimizer.save(a.out/"deployment_bundle.json",refit)
    optimizer.save(a.out/"solver_receipt.json",dict(
        evidence="CALIBRATION_AND_MODEL_DEVELOPMENT_NOT_FINAL",
        level=chosen,measured_development_cells=len(ordering["cells"]),
        fitted_epoch=time(),selection_metric="fewest misses, p95/p90 then median regret; simpler within measured plateau",
        preselected_family_receipt_sha256=choice_source,
        initial_training_paths=[x["path"] for x in train],development_paths=[x["path"] for x in dev],
        aux_paths=[x["path"] for x in aux],
        code_sha256={n:optimizer.sha(Path(__file__).with_name(n)) for n in (
            "capacity.py","cost.py","demand.py","baselines.py","optimizer.py","placement.py","workflow.py","tuning.py")},
        deployment_bundle_sha=optimizer.sha(a.out/"deployment_bundle.json"),
        fit_wall_s=refit["fit_wall_s"],inputs=ids,anchors=anchors(refit["cost"]["demand"],profiles),
        development_summary=ordering["summary"]))
    print(json.dumps({"level":chosen,"dev_cells":len(ordering["cells"]),"train":len(train),"dev":len(dev)}))


if __name__=="__main__":
    main()
