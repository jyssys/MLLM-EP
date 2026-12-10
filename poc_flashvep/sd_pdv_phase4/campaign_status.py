"""Audit registered Phase IV work and reservation cost without changing it."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import time


def read(path):
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,help="Save a new reservation snapshot instead of printing it")
    a=p.parse_args()
    root=a.root
    totals=Counter()
    work=[]
    for plan in sorted((root/"plans").glob("*.json")):
        if not (root/"jobs"/plan.stem).is_dir():
            continue
        receipt=root/"leases"/plan.name
        history=root/"jobs"/plan.stem/"transcript.log"
        info=read(plan)
        ended=receipt.is_file()
        trace=history.read_text(errors="replace").splitlines() if history.exists() else []
        ran=[x[4:] for x in trace if x.startswith("RUN ")]
        finish=[x.split()[1] for x in trace if x.startswith("EXIT ")]
        status=None
        state=("DONE" if ended else ("RESERVED" if any(
            x.startswith("RESERVED ") for x in trace) else "QUEUED"))
        if ended:
            data=read(receipt)
            status=data["status"]
            start=data.get("started_epoch")
            if not start:
                totals["leases_without_reservation"]+=1
            elif data.get("exit_status")!=0:
                totals["failed_or_partial_leases"]+=1
            elapsed=(data["experiment_ended_epoch"]-start if start and
                     data.get("experiment_ended_epoch") else 0)
            totals["reserved_gpu_seconds"]+=elapsed*len(data["gpus"])
        work.append(dict(plan=plan.stem,state=state,gpus=info["gpus"],registered=len(info["runs"]),
                         invoked=len(ran),terminated=len(finish),
                         receipt_status=status,
                         active=next((x for x in reversed(ran) if x not in finish),None)))
    totals["serving_arm_starts"]=sum(1 for _ in (root/"runs").glob("*/*/plan.json"))
    totals["offline_replay_receipts"]=sum(1 for f in (root/"runs").glob("*/result.json")
                                           if "_replay_" in f.parent.name)
    for f in (root/"runs").glob("*/*/0*_*.json"):
        data=read(f)
        summary=data.get("summary") or {}
        totals["cohort_receipts"]+=1
        totals["offered"]+=summary.get("offered",0)
        totals["completed"]+=summary.get("completed",0)
        totals["SLO_qualified"]+=summary.get("slo_count",0)
        totals["failed_or_incomplete"]+=summary.get("failed",0)
        if not summary:
            totals["cohort_without_measurement"]+=1
        if "window" in data:
            totals["observer_cohorts"]+=1
        if data.get("output_cap") or data.get("correctness_only"):
            totals["correctness_cohorts"]+=1
        elif summary and "window" not in data:
            totals["uncapped_unprofiled_cohorts"]+=1
            totals["uncapped_unprofiled_offered"]+=summary.get("offered",0)
            totals["uncapped_unprofiled_completed"]+=summary.get("completed",0)
    now=time()
    out=dict(as_of_epoch=now,campaign_elapsed_seconds=now-read(root/"environment.json")["start_epoch"],
             reserved_gpu_hours_closed_leases=totals["reserved_gpu_seconds"]/3600,
             campaign=totals,plans=work)
    contents=json.dumps(out,indent=2,ensure_ascii=False)
    if a.out:
        with a.out.open("x") as file:
            file.write(contents+"\n")
    else:
        print(contents)


if __name__=="__main__":
    main()
