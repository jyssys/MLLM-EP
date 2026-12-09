"""Separate actual request cohorts, fixed-work replay, and experiment leases."""

import argparse
from collections import defaultdict
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import read
from .review import write_csv, write_json


def classify(data, argv):
    if "window" in data or "--profile" in argv and "cupti" in argv:
        return "observer_cohort"
    if "--round-trace" in argv or "--cap" in argv or "expected_cancellation" in data:
        return "correctness_probe"
    if not data.get("summary"):
        return "no_measured_cohort"
    if data.get("ingress"):
        return "legacy_open_loop"
    return "uncapped_open_loop"


def read_cohort(root, path, argv):
    data=read(path)
    stat=data.get("summary")
    if not stat and not ("warmups" in data or "status" in data):
        return None
    return dict(source=str(path.relative_to(root)), run=path.relative_to(root).parts[1],
                category=classify(data,argv), workload=data.get("workload"),
                layout=data.get("layout"), method=data.get("method"), qps=data.get("qps"),
                status=data.get("status"), offered=stat["offered"] if stat else 0,
                completed=stat["completed"] if stat else 0,
                observed_warmup=len(data.get("warmups") or ()), seed=data.get("arrival_seed"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    replay=[]
    observer_scopes=[]
    for run in sorted((args.root/"runs").iterdir()):
        if not run.is_dir():
            continue
        argv=read(run/"invocation.json").get("argv",[]) if (run/"invocation.json").is_file() else []
        profiled="--profile" in argv and argv[argv.index("--profile")+1] in ("cupti","nsys")
        for path in sorted(run.glob("*/plan.json")):
            obs=path.parent
            exports=len(list(obs.glob("gpu*.csv")))
            if profiled or exports:
                observer_scopes.append(dict(run=run.name,layout=obs.name,
                                            cohort_receipts=len(list(obs.glob("0*_*.json"))),
                                            exported_workers=exports))
        for path in sorted(run.glob("*/0*_*.json")):
            value=read_cohort(args.root,path,argv)
            if value:
                rows.append(value)
        for path in sorted(run.rglob("result.json")):
            value=read(path)
            if value.get("evidence")=="OFFLINE_REPLAY":
                replay.extend(dict(run=run.name, role=stage, method=value["method"],
                                   exact=arm["exact_replay"], p95_ratio=arm.get("p95_ratio"),
                                   clean_p95_drift=arm.get("clean_drift"),
                                   phase=name,n=n,**arm["cuda_event_ms"][name])
                              for stage,arm in value["summary"].items()
                              for name,n in arm["n"].items() if n)
            elif value.get("ingress") and value.get("summary"):
                rows.append(read_cohort(args.root,path,argv))
    sums=defaultdict(lambda:dict(arms=0,offered=0,completed=0,complete_arms=0))
    for row in rows:
        s=sums[row["category"]]
        s["arms"]+=1
        s["offered"]+=row["offered"]
        s["completed"]+=row["completed"]
        s["complete_arms"]+=bool(row["offered"] and row["offered"]==row["completed"])
    write_csv(args.out/"cohort_inventory.csv",rows)
    write_csv(args.out/"fixed_work_replay.csv",replay)
    write_csv(args.out/"observer_attempts.csv",observer_scopes)
    write_json(args.out/"counts.json",dict(request_cohorts=sums,
               completed_fixed_work_roles=len({(r["run"],r["role"]) for r in replay}),
               completed_fixed_work_runs=len({r["run"] for r in replay}),
               observer_scopes_entered=len(observer_scopes),
               observer_scopes_with_export=sum(bool(x["exported_workers"]) for x in observer_scopes)))


if __name__=="__main__":
    main()
