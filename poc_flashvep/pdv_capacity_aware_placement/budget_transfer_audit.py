"""Check a frozen GPU-budget transfer forecast against a later calibration run."""

import argparse
import json
from pathlib import Path

from . import baselines, demand
from .evaluate import execution_ratio, forecast_comparison, normalize, quality_delta
from .optimizer import save, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("forecast","runs","root","out"):
        p.add_argument("--"+field,type=Path,required=True)
    a=p.parse_args()
    rec=json.loads(a.forecast.read_text())
    plan=rec["plan"]
    study=rec["target_native_scope"]
    work=demand.Workload(**plan["workload"])
    if rec["sources_max_physical_gpu_budget"]>=work.budget:
        raise ValueError("The fitted model already used this or a larger GPU budget.")
    lease=a.root/"leases"/(study+".json")
    launch=json.loads(lease.read_text())
    suite=Path(launch["command"][launch["command"].index("--suite")+1])
    if sha(suite)!=rec["planned_suite_sha256"] or not launch["started_epoch"] or (
            launch["started_epoch"]<=rec["sealed_epoch"]):
        raise ValueError("The reserved suite or launch chronology does not match the forecast.")
    rows={}
    for r in json.loads(a.runs.read_text())["runs"]:
        if r["experiment"]!=study:
            continue
        key,_=normalize(r)
        seen=demand.from_run(r,work.deadline)
        if (key in rows or key not in plan["compatible"] or seen.shape!=work.shape or seen.pair!=work.pair
            or seen.qps!=work.qps or seen.offered!=work.offered or seen.budget!=work.budget
            or r["gpus"]!=launch["gpus"] or seen.arrival!=work.arrival or r["seed"]!=rec["target_seed"]
            or r["dataset"]!=rec["target_manifest"] or r["manifest_sha256"]!=rec["target_manifest_sha256"]
            or not r["measurement_epoch"] or r["measurement_epoch"]<=rec["sealed_epoch"]):
            raise ValueError(f"Native calibration row does not match the frozen forecast: {r['path']}")
        rows[key]=r
    if not rows or len({r["trace_key"] for r in rows.values()})!=1:
        raise ValueError("Use one later Native calibration trace.")
    baseline=next((r for r in rows.values() if set(r["layout"])=={"pdv"}),None)
    ref=baseline["accuracy"] if baseline is not None else None
    truth={key:baselines.truth(r,work,ref) for key,r in rows.items()}
    best=min((k for k,t in truth.items() if t["eligible"] and t["goodput"]>0),
             key=lambda k:(-truth[k]["goodput"],truth[k]["p95_ms"],k),default=None)
    methods={}
    for level,detail in plan["methods"].items():
        key=detail["choice"]
        checks={}
        for pred in detail["predictions"]:
            layout=pred.get("key",pred.get("placement_key"))
            if layout in rows and pred.get("estimate_available"):
                checks[layout]=forecast_comparison(rows[layout],pred,truth[layout])
        got=truth.get(key,{})
        g=got["goodput"] if got.get("eligible") else 0.
        regret=(1.-g/truth[best]["goodput"]) if best and (key is None or key in rows) else None
        methods["A"+level]=dict(choice=key,eligible=got.get("eligible"),regret=regret,
                                unmeasured=key is not None and key not in rows,forecast_checks=checks)
    quality={}
    if baseline is not None:
        for key,r in rows.items():
            if r is not baseline:
                quality[key]=dict(reference=baseline["path"],source=r["path"],
                    reference_sha256=baseline["sha256"],source_sha256=r["sha256"],
                    raw_correct=r["correct"],reference_raw_correct=baseline["correct"],
                    offered=r["count"],clustered_problem_bootstrap=quality_delta(r,baseline),
                    work_ratios=execution_ratio(r,baseline))
    save(a.out,dict(scope="PROSPECTIVE_GPU_BUDGET_TRANSFER_ON_CALIBRATION_WORKLOAD_NOT_FINAL",
        forecast_sha256=sha(a.forecast),measured_sha256=sha(a.runs),lease_sha256=sha(lease),
        work=plan["workload"],best=best,unmeasured=sorted(set(plan["compatible"])-set(rows)),
        truth=truth,methods=methods,paired_quality=quality))


if __name__=="__main__":
    main()
