"""Compute qualified observer overhead and real reservation accounting."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .optimizer import save, sha
from .demand import qualified


def compare(rows):
    expected=("clean1","sampled","clean2")
    groups={}
    for r in rows:
        if "observer" in r["experiment"].split("_") and r["arm"] in expected:
            groups.setdefault((r["experiment"],r["case"]),{})[r["arm"]]=r
    out=[]
    for case,trials in sorted(groups.items()):
        if any(k not in trials for k in expected):
            continue
        a,b,c=(trials[k] for k in expected)
        paired=len({r["trace_key"] for r in (a,b,c)})==1
        def m(r):
            return dict(final_p95_ms=r["final_ms"]["p95"],tpot_p95_ms=r["tpot_ms"]["p95"],
                        tbt_p99_ms=r["tbt_ms"]["p99"],completion_rate=r["complete_per_s"])
        values=list(map(m,(a,b,c)))
        delta,drift={},{}
        for k in values[0]:
            x,y,z=[v[k] for v in values]
            if x and y is not None and z:
                delta[k]=y/mean((x,z))-1.
                drift[k]=z/x-1.
        qualify=(paired and all(qualified(r) for r in (a,b,c)) and len(delta)==4 and
                 all(abs(v)<=.05 for v in (*delta.values(),*drift.values())))
        out.append(dict(case=case,paired_trace=paired,measurements=values,observer_delta=delta,
                        clean_drift=drift,passes_5pct=qualify,poll_period_s=b["counter_period"],
                        source=[r["path"] for r in (a,b,c)],scope="QUALIFIED_HOST_OBSERVER" if qualify else "DIAGNOSTIC",
                        sample_count=len(b["sampled_native"])))
    return out


def reservations(root):
    by_device=Counter()
    by_job=[]
    intervals=[]
    for p in sorted((root/"leases").glob("*.json")):
        r=json.loads(p.read_text())
        start=r["started_epoch"]
        finish=r.get("experiment_ended_epoch")
        gpu_s=(finish-start)*len(r["gpus"]) if start and finish else 0.
        data=dict(job=p.stem,receipt=str(p.relative_to(root)),sha256=sha(p),status=r["status"],
                  gpus=r["gpus"],reserved_gpu_s=gpu_s,start_epoch=start,end_epoch=finish,
                  command_status=r.get("exit_status"),error=r.get("error"))
        by_job.append(data)
        if gpu_s:
            intervals.append((start,finish,len(r["gpus"])))
            by_device.update({g:finish-start for g in r["gpus"]})
    total=sum(r["reserved_gpu_s"] for r in by_job)
    event={}
    for l,r,n in intervals:
        event[l]=event.get(l,0)+n
        event[r]=event.get(r,0)-n
    active=0
    overlaps=Counter()
    for at,end in zip(sorted(event),sorted(event)[1:]):
        active+=event[at]
        overlaps[active]+=end-at
    return dict(cards_hours={str(k):v/3600 for k,v in sorted(by_device.items())},
                total_reserved_gpu_hours=total/3600,by_job=by_job,
                observed_start_epoch=min((a for a,_,_ in intervals),default=None),
                observed_end_epoch=max((b for _,b,_ in intervals),default=None),
                concurrent_lease_seconds=dict(overlaps),
                limitation="Only measured GPU leases. This is not CUPTI kernel activity or burner time.")


def failures(root,data):
    ledger=[]
    leases={p.stem:p for p in (root/"leases").glob("*.json")}
    for name,p in sorted(leases.items()):
        entry=json.loads(p.read_text())
        if entry["status"]!="COLLECTED":
            ledger.append(dict(kind="GPU_SCOPE",experiment=name,status=entry["status"],
                error=entry.get("error"),exit_status=entry.get("exit_status"),gpus=entry["gpus"],
                started=entry.get("started_epoch"),path=str(p.relative_to(root))))
    for p in sorted((root/"jobs").glob("*/spawn.json")):
        if p.parent.name not in leases:
            ledger.append(dict(kind="GPU_SCOPE",experiment=p.parent.name,
                status="NO_CLOSED_GPU_RECEIPT_AT_COLLECTION",path=str(p.relative_to(root))))
    for p in sorted((root/"orchestration").glob("*/wait_closed.json")):
        entry=json.loads(p.read_text())
        if entry.get("status")!=0:
            ledger.append(dict(kind="ORCHESTRATION",experiment=p.parent.name,
                status=entry.get("status"),path=str(p.relative_to(root))))
    for p in sorted(root.glob("*/progress.json")):
        detail=json.loads(p.read_text())
        for case in detail.get("cases",[]):
            if case.get("status")!="COLLECTED":
                ledger.append(dict(experiment=p.parent.name,case=case.get("name"),status=case.get("status"),
                                   path=str(p.relative_to(root)),kind="NATIVE_CASE",server_exit=case.get("server_exit")))
            for x in case.get("clients",[]):
                if x.get("status")!=0:
                    ledger.append(dict(experiment=p.parent.name,case=case.get("name"),arm=x.get("name"),
                                       kind="CLIENT_EXIT",status=x.get("status"),path=str(p.relative_to(root))))
    for r in data["runs"]:
        if r["failed"] or not qualified(r):
            ledger.append(dict(kind="MEASURED_ARM",path=r["path"],failures=r["failed"],offered=r["count"],
                               warm=r["warm"]["qualified"],no_measurement_jit=r["warm"]["shape_jit_qualified"],
                               verification_outcomes=r["outcomes"]["cohort_outcomes"]))
    ledger.extend(dict(x,kind="PARSER") for x in data.get("errors",[]))
    return ledger


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=json.loads(a.runs.read_text())
    save(a.out,dict(observer=compare(data["runs"]),reservation=reservations(a.root),
                    failure_ledger=failures(a.root,data)))


if __name__=="__main__":
    main()
