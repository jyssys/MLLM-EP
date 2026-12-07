"""Run a leave-one-offered-rate-out diagnostic on previously measured calibration cohorts."""

import argparse
import json
from pathlib import Path

from . import capacity, demand, evaluate, optimizer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("environment","out"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--runs",type=Path,action="append",required=True)
    p.add_argument("--probe",type=Path,action="append",required=True)
    p.add_argument("--include-pressure",action="store_true")
    a=p.parse_args()
    rows=optimizer.read_training(a.runs)
    hardware=json.loads(a.environment.read_text())
    profiles=capacity.read_probes(a.probe)
    names={"m1_cal_sustained_2g","m3_cal_sustained_2g"}
    if a.include_pressure:
        names.update(("m1_cal_pressure_2g","m3_cal_pressure_2g"))
    subset=[r for r in rows if r["experiment"] in names
            and r["count"]==512 and r["algorithm"]=="beam" and r["verify_every"]==1]
    folds=[]
    for pair,q in sorted({(r["pair"],r["qps"]) for r in subset}):
        target=[r for r in subset if (r["pair"],r["qps"])==(pair,q)]
        if len(target)<2:
            continue
        shape=demand.from_run(target[0]).shape
        # Remove the offered rate at this shape even from the short cohorts.
        # These are still calibration problems, not reserved test problems.
        train=[r for r in rows if not (r["pair"]==pair and r["budget"]==2 and
                r["qps"]==q and demand.from_run(r).shape==shape)]
        levels=(6,12,13,14) if a.include_pressure else (6,12,13)
        bundle=optimizer.fit_bundle(train,profiles,hardware,levels=levels)
        results=evaluate.evaluate(bundle,target,levels=levels,top_k=3,scope="CALIBRATION_RATE_OFF_DIAGNOSTIC")
        folds.append(dict(pair=pair,removed_qps=q,train_qualified=len(bundle["calibrated"]),**results))
    inputs=[*a.runs,a.environment,*a.probe]
    optimizer.save(a.out,dict(scope="CALIBRATION_RATE_OFF_DIAGNOSTIC",
        inputs={str(x):optimizer.sha(x) for x in inputs},folds=folds,
        limit="No test QPS at its search shape enters its fit. Calibration cohorts can share source problems. No final hold-out claims."))
    print(f"{len(folds)} calibration folds.")


if __name__=="__main__":
    main()
