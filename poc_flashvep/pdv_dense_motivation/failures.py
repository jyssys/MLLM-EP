"""Catalog failed native starts, client errors, and unqualified profiling receipts."""

import argparse
import json
from pathlib import Path
import re


ERROR=re.compile(r"Traceback|AssertionError|RuntimeError|TimeoutError|ValueError|out of memory|CUDA error|Address already in use",
                 re.IGNORECASE)


def best_lines(path):
    if not path.exists():
        return []
    with path.open(errors="replace") as f:
        return [s.strip()[:360] for s in f if ERROR.search(s)][-8:]


def catalog(root, runs=()):
    records=[]
    for p in root.glob("*/progress.json"):
        value=json.loads(p.read_text())
        for case in value["cases"]:
            base=p.parent/case["name"]
            status=case.get("status","INTERRUPTED_DURING_COLLECTION")
            if status!="COLLECTED":
                evidence={str(x.relative_to(root)):best_lines(x)
                          for x in [base/"controller.log", *sorted((base/"server").glob("*.log"))]}
                records.append(dict(scope="FAILED_EXECUTION",
                                    stage="native_startup" if status=="FAILED_STARTUP" else "collection",
                                    configuration=case["layout"],path=str(base.relative_to(root)),
                                    reason=status,logs=evidence))
            for client in case["clients"]:
                if client["status"]:
                    path=base/(client["name"]+".log")
                    records.append(dict(scope="FAILED_EXECUTION",stage="client",status=client["status"],
                                        path=str(path.relative_to(root)),logs=best_lines(path)))
    for p in sorted(root.glob("leases/*.json")):
        r=json.loads(p.read_text())
        if r["status"]!="COLLECTED":
            transcript=root/"jobs"/p.stem/"transcript.log"
            records.append(dict(scope="NOT_MEASURED" if r.get("started_epoch") is None else "FAILED_EXECUTION",
                                stage="gpu_scope",path=str(p.relative_to(root)),status=r["status"],
                                reason=r.get("error"),logs=best_lines(transcript)))
    for p in root.glob("profile_*/profile_summary.json"):
        r=json.loads(p.read_text())
        if not r["qualified"]:
            records.append(dict(scope="DIAGNOSTIC",stage="observer_gate",path=str(p.relative_to(root)),
                                reason="Missing role kernels or exceeded the observer/drift limit.",
                                observer=r["observer"]))
    for p in root.glob("profile_*/gpm_summary.json"):
        r=json.loads(p.read_text())
        if not r["qualified"]:
            records.append(dict(scope="DIAGNOSTIC",stage="device_counter_observer_gate",
                                path=str(p.relative_to(root)),fixed_replay=r["fixed_replay"],
                                observer=r["observer"],errors=r["errors"],
                                graphics_coverage={k:v["graphics_active_pct"]["coverage"]
                                                   for k,v in r["devices"].items()}))
    for path in sorted([*root.glob("profile_v_*/scoring_profile.json"),*root.glob("physical_*/physical.json")]):
        result=json.loads(path.read_text())
        for g in result["groups"]:
            if not g["qualified"]:
                records.append(dict(scope="DIAGNOSTIC",stage="isolated_observer_gate",
                                    path=str(path.relative_to(root)),bucket=g["bucket"],batch=g["batch"],
                                    observer=g.get("relative_profile_deltas",g.get("change")),drift=g.get("clean_drift"),
                                    verified_prefix_regime=result.get("verified_prefix_regime")))
    for p in root.glob("physical_think_*/think_kernel_probe.json"):
        result=json.loads(p.read_text())
        for g in result["groups"]:
            if not g["qualified"]:
                records.append(dict(scope="DIAGNOSTIC",stage="isolated_think_observer_gate",
                                    path=str(p.relative_to(root)),phase=g["phase"],width=g["submitted_width"],
                                    observer=g["observer"],drift=g["clean_drift"]))
    for run in runs:
        if run["failed"]:
            records.append(dict(scope="MEASURED_COHORT_FAILURES",stage="request",path=run["path"],
                                offered=run["count"],completed=run["complete"],failed=run["failed"],
                                outcomes=run["outcomes"]["cohort_outcomes"], errors=run["workload"]["errors"]))
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--runs",type=Path)
    a=p.parse_args()
    rows=json.loads(a.runs.read_text())["runs"] if a.runs else []
    a.out.write_text(json.dumps(catalog(a.root,rows),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
