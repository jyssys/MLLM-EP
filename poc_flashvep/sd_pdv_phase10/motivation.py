"""Compile QPS evidence from the qualified Phase VIII accounting pipeline."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from ..pd_prefill_acceleration_composability.benchmark import request_metrics
from ..sd_pdv_phase7.common import digest,read,write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.correctness import references,scan
from ..sd_pdv_phase8.serving import collect
from ..sd_pdv_phase8.summary import collect_evidence


AXES = {"CONTROLLED_2GPU": (.20,.40,.60,.70,.80,.85,1.0),
        "NATURAL_3GPU": (1.6,3.2,4.8,6.4,8.)}


def load_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def axis(row):
    w=row.get("workload")
    b=int(row["budget"])
    if w=="i8k_o512" and b==2:
        return "CONTROLLED_2GPU"
    if w=="w6" and b==3:
        return "NATURAL_3GPU"
    return None


def get_numeric(row, key):
    value=row.get(key)
    return float(value) if value is not None and value!="" else None


def valid(row):
    return row.get("evidence","").startswith("QUALIFIED_")


def default_budget(row,root):
    path=root/"runs"/row["run"]/"invocation.json"
    if not path.exists():
        return False
    args=read(path)["argv"]
    return ("--prefill-batch" not in args and "--apc" not in args and
            ("--batch" not in args or args[args.index("--batch")+1]=="8192"))


def provenance(row,root):
    path=root/"runs"/row["run"]/"invocation.json"
    source=read(path)
    args=source["argv"]
    def value(flag):
        return args[args.index(flag)+1] if flag in args else None
    return row|dict(invocation_sha256=digest(path),
        request_bank_sha256=(source.get("manifest_sha256") or {}).get(row["workload"]),
        requested_n=value("--n"),warmup_n=value("--warm"),seed=value("--seed"),
        runtime_batch_tokens=8192,requested_arrival=value("--arrival"))


def covered_request_check(path):
    """Check observer impact on covered ordinals without changing the primary gate."""
    data=read(path)
    covered=sorted({int(x["ordinal"]) for x in data["pairs"]})
    if len(covered)<12:
        return []
    stats=[]
    for arm in ("local","remote"):
        middle=Path(data[arm]["source"])
        start=middle.name.removesuffix("_1.json")
        files=[middle.with_name(f"{start}_{i}.json") for i in range(3)]
        rows=[read(f)["rows"] for f in files]
        if any(covered[-1]>=len(r) for r in rows):
            continue
        for key in ("ttft_ms","tpot_ms","e2e_ms"):
            values=[[] for _ in files]
            for i,x in enumerate(rows):
                for j in covered:
                    val=request_metrics(x[j]).get(key) if x[j]["status"]=="OK" else None
                    if val is not None:
                        values[i].append(val)
            if len({len(x) for x in values})!=1 or not values[0]:
                continue
            b,h,a=[float(np.quantile(v,.95)) for v in values]
            if b<=0 or a<=0:
                continue
            stats.append(dict(run=path.stem,arm=arm,metric=key,covered_requests=len(values[0]),
                 before_p95=b,profile_p95=h,after_p95=a,clean_drift=abs(a/b-1),
                 profile_relative_change=h/((b+a)/2)-1,
                 scope="DIAGNOSTIC_SELECTED_BY_PHYSICAL_COVERAGE_NOT_A_SECOND_PASS_GATE"))
    return stats


def streaming_observer(path):
    """Keep the burst diagnostic separate from the pinned physical gate."""
    data=read(path)
    for arm in ("local","remote"):
        middle=Path(data[arm]["source"])
        base=middle.name.removesuffix("_1.json")
        files=[middle.with_name(f"{base}_{i}.json") for i in range(3)]
        if not all(x.is_file() for x in files):
            continue
        rows=[(read(f).get("summary") or {}).get("request_burst_p95_ms") for f in files]
        if not all(r and r.get("p95") and r["p95"]>0 for r in rows):
            continue
        a,b,c=(r["p95"] for r in rows)
        baseline=(a+c)/2
        drift=abs(a-c)/baseline
        change=b/baseline-1
        yield dict(run=path.stem,arm=arm,source=str(middle),before_p95_ms=a,profile_p95_ms=b,
                   after_p95_ms=c,clean_drift=drift,profile_relative_change=change,
                   burst_guard_met=max(drift,abs(change))<=.05,
                   scope="ADDITIONAL_BURST_DIAGNOSTIC_NOT_A_PHASE_VIII_PHYSICAL_GATE")


def paired_axis(new, prior):
    points=[]
    for stage, collection in (("VIII",prior),("X",new)):
        for r in collection:
            name=axis(r)
            if not (name and r["method"]=="dflash" and int(r["k"])==15):
                continue
            points.append(r|dict(axis=name,source_phase=stage,mean_kv_ms=get_numeric(r,"kv_exposed_ms_mean"),
                      mean_recurrent_ms=get_numeric(r,"dv_remote_noncompute_boundary_ms_mean")))
    for name, qps in AXES.items():
        for q in qps:
            if not any(r["axis"]==name and float(r["qps"])==q and valid(r) for r in points):
                bad=any(r["axis"]==name and float(r["qps"])==q for r in points)
                points.append(dict(axis=name,qps=q,method="dflash",k=15,source_phase="PLANNED",
                                   evidence="HOLD_MEASUREMENT" if bad else "UNMEASURED"))
    return points


def trial_receipts(raw,new):
    """Retain aborted profiler attempts even if no paired physical JSON can be made."""
    stopped=raw/"a_high_capture_stop.json"
    known_stop=read(stopped) if stopped.is_file() else None
    measured_runs={r["run"]:r["evidence"] for r in new}
    attempts=[]
    for plan in sorted((raw/"plans").glob("a_*.json")):
        ledger=plan.with_suffix(".results.jsonl")
        done={r["name"]:r for ln in ledger.read_text().splitlines() if ln.strip()
              for r in [json.loads(ln)]} if ledger.is_file() else {}
        a=read(plan)
        for trial in a["runs"]:
            name=trial["name"]
            args=trial["args"]
            value=lambda flag:args[args.index(flag)+1] if flag in args else None
            workload,rate=value("--workloads").split(":")
            n=len(a["gpus"].split(","))
            r=dict(run=name,method=value("--method"),k=int(value("--k")),budget=n,
                   workload=workload,qps=float(rate),scope=plan.stem,plan_sha256=digest(plan),
                   observer=value("--observer"),source=str(raw/"runs"/name),
                   result=done.get(name,{}).get("exit_status"))
            r["evidence"]=measured_runs.get(name) or (
                "HOLD_MEASUREMENT" if name in done and done[name].get("exit_status") is not None
                else "UNMEASURED")
            if known_stop and name==known_stop["run"]:
                r.update(stop_receipt=str(stopped),failure=known_stop["reason"],
                         clean_completed=known_stop["clean_completed"])
            attempts.append(r)
    return attempts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","previous","accounted","out"):
        p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir()
    old=a.previous/"tables_final"
    files=(old/"communication_crossover.csv",old/"communication_requests.csv")
    old_points=[r for r in load_csv(files[0]) if axis(r) and default_budget(r,a.previous)
                and (axis(r)=="NATURAL_3GPU" or r["run"].startswith("sweep_load_"))]
    old_req=load_csv(files[1])
    old_runs={r["run"] for r in old_points if axis(r) and r["method"]=="dflash" and int(r["k"])==15}
    measurements=collect(a.raw)
    refs=defaultdict(list)
    for root in (a.previous,a.raw):
        for key,v in references(root).items():
            refs[key].extend((cap,tokens,str(root)+"/"+source) for cap,tokens,source in v)
    exact=list(scan(a.raw,refs))
    if a.accounted.is_dir():
        new,qual,requests,_,_,_,edges,_,_,_=collect_evidence(
            a.raw,measurements,a.accounted,exact,require_target_ar=True)
    else:
        new,qual,requests,edges=[],[],[],[]
    trials=trial_receipts(a.raw,new)
    missing=[r for r in trials if r["evidence"]=="HOLD_MEASUREMENT"
             and all(r["run"]!=x["run"] for x in new)]
    points=paired_axis([provenance(r,a.raw) for r in new if default_budget(r,a.raw)]+missing,
                       [provenance(r,a.previous) for r in old_points])
    csv_write(a.out/"qps_overhead_sweep.csv",points)
    csv_write(a.out/"physical_trial_status.csv",trials)
    recorded={r["run"] for r in trials}
    companion=[r|dict(evidence="CLEAN_BATCH_INVARIANT_COMPANION",
        scope="Conventional joint SLO. A short queue screen does not establish sustained capacity.")
        for r in measurements if r["run"] in recorded and r["part"] in (0,2)]
    csv_write(a.out/"qps_clean_serving_companion.csv",companion or [{"evidence":"UNMEASURED"}])
    csv_write(a.out/"communication_requests.csv",
              [r|dict(source_phase="VIII") for r in old_req if r["run"] in old_runs]
              +[r|dict(source_phase="X") for r in requests])
    csv_write(a.out/"physical_edge_pairs.csv",edges or [{"evidence":"UNMEASURED"}])
    window=[r for obs in sorted(a.accounted.glob("physical_*.json")) for r in covered_request_check(obs)]
    csv_write(a.out/"observer_covered_requests.csv",window or [{"evidence":"UNMEASURED"}])
    burst=[r for obs in sorted(a.accounted.glob("physical_*.json")) for r in streaming_observer(obs)]
    csv_write(a.out/"streaming_observer_diagnostic.csv",burst or [{"evidence":"UNMEASURED"}])
    write(a.out/"qps_qualification_receipts.json",dict(new=qual,new_accuracy=exact,trials=trials,
           old_release_sha256={str(f):digest(f) for f in files},
           accounting_receipt=digest(a.accounted/"analysis_receipt.json")
                              if (a.accounted/"analysis_receipt.json").exists() else None))
    write(a.out/"qps_axis.json",points)
    print("Qualified QPS comparison rows:",sum(valid(r) for r in points),flush=True)


if __name__=="__main__":
    main()
