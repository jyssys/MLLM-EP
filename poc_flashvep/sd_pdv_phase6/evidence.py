"""Build separate online, oracle, and audit tables from immutable receipts."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ..pd_prefill_acceleration_composability import benchmark as bench
from ..sd_pdv_motivation_discovery.analyze import counters
from ..sd_pdv_motivation_discovery.config import SLO
from ..sd_pdv_phase5.review import draft_batches, serving_row
from .account import read


def sha(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def dump(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, ensure_ascii=False,allow_nan=False)
        out.write("\n")


def csv_out(path, data):
    if not data:
        return
    fields=list(dict.fromkeys(k for row in data for k in row))
    with path.open("x",newline="") as out:
        wr=csv.DictWriter(out,fieldnames=fields,lineterminator="\n")
        wr.writeheader()
        wr.writerows(data)


def sensitivity(data):
    values=[]
    default=(SLO["ttft_ms"],SLO["tpot_ms"],SLO["burst_gap_ms"])
    for r in data["rows"]:
        if r["status"]!="OK":
            continue
        v=bench.request_metrics(r)
        if v["e2e_ms"] is None or v["e2e_ms"]>1000*SLO["e2e_fixed_s_slack"]+default[1]*r["expected_output_tokens"]:
            continue
        gap=bench.percentile(v["positive_delivery_gaps_ms"],.95)
        if None not in (v["ttft_ms"],v["tpot_ms"],gap):
            values.append((v["ttft_ms"],v["tpot_ms"],gap))
    offered=len(data["rows"])
    interval=data["summary"]["first_arrival_to_drain_s"]
    axes=((500,1000,2000,3000,5000),(10,20,33,50),(50,100,150,250))
    sets=[("joint_grid",*t) for t in product(*axes)]
    for i,axis in enumerate(axes):
        for value in axis:
            fixed=list(default)
            fixed[i]=value
            sets.append((("ttft_only","tpot_only","burst_only")[i],*fixed))
    expected=data["summary"]["slo_count"]
    reference=sum(a<=default[0] and b<=default[1] and c<=default[2] for a,b,c in values)
    if expected!=reference:
        raise ValueError("Default sensitivity does not reproduce the request-level SLO.")
    result=[]
    for policy,x,y,z in sets:
        good=sum(a<=x and b<=y and c<=z for a,b,c in values)
        for threshold in (.85,.90,.95):
            result.append(dict(evidence="OFFLINE_ORACLE",policy=policy,ttft_slo_ms=x,tpot_slo_ms=y,
                 burst_p95_slo_ms=z,minimum_attainment=threshold,
                 eligible=good/offered>=threshold,offered=offered,slo_count=good,
                 attainment=good/offered,slo_goodput=good/interval,e2e_policy="default_held_fixed"))
    return result


def qualification(row, allow):
    # Instrumented and batch-invariant rows never enter normal-serving ranks.
    if row["evidence"] not in ("NATIVE_ONLINE_MEASURED","CUSTOM_ONLINE_MEASURED"):
        return row["evidence"]
    if row["completed"]!=row["offered"]:
        return "INCOMPLETE_ONLINE"
    for item in allow:
        selector=item["selector"]
        if all(row.get(k)==v or isinstance(v,list) and row.get(k) in v for k,v in selector.items()):
            return item["status"]
    return "NO_REGISTERED_GATE"


def frontier(rows, keys):
    return [r for r in rows if not any(
        all(s[k]<=r[k] for k in keys) and any(s[k]<r[k] for k in keys) for s in rows)]


def cells(rows):
    groups=defaultdict(list)
    for row in rows:
        if row["online_gate"]!="QUALIFIED_ONLINE_SERVING":
            continue
        key=tuple(row[x] for x in ("method","k","gpu_budget","gpus","workload","qps",
                  "arrival_schedule_sha256","prompt_order_sha256","duration_class","apc"))
        groups[key].append(row)
    for key, group in groups.items():
        if len({g["layout"] for g in group})<2:
            continue
        metric=defaultdict(list)
        for row in group:
            metric[row["layout"]].append(row)
        # Allow repeated starts, but rank each deployment only once.
        # Median over distinct starts, never over individual requests.
        from statistics import median
        fields=("goodput","slo_attainment","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95","tok_s")
        views=[dict(layout=l,family=parts[0]["family"],starts=len(parts),
                    every_start_slo=all(p["eligibility_at_least_90"] for p in parts),
                    sources=[p["source"] for p in parts],
                    **{f:median(p[f] for p in parts) for f in fields}) for l,parts in metric.items()
               if all(all(p[f] is not None for f in fields) for p in parts)]
        eligible=sorted((v for v in views if v["every_start_slo"]),
                        key=lambda x:(-x["goodput"],x["layout"]))
        if not eligible:
            verdict="ALL_SLO_INFEASIBLE"
        elif len(eligible)>1 and eligible[1]["goodput"]>=eligible[0]["goodput"]*.95:
            verdict="NEAR_TIE"
        elif len(eligible)==1:
            verdict="OBSERVED_SOLE_ELIGIBLE"
        else:
            verdict="OBSERVED_WINNER"
        yield dict(method=key[0],k=key[1],gpu_budget=key[2],gpus=key[3],
                   workload=key[4],qps=key[5],arrival_sha256=key[6],prompt_sha256=key[7],
                   duration_class=key[8],apc=key[9],observed_region=verdict,
                   eligible_order=[r["layout"] for r in eligible],deployments=views,
                   ttft_tpot_frontier=[v["layout"] for v in frontier(views,("ttft_ms_p95","tpot_ms_p95"))],
                   ttft_e2e_frontier=[v["layout"] for v in frontier(views,("ttft_ms_p95","e2e_ms_p95"))])


def collect(root, whitelist, compute_sensitivity=False):
    rows, queue, oracle, failures, snapshots, actor=[],[],[],[],[],[]
    for plan_file in sorted((root/"runs").glob("*/*/plan.json")):
        folder=plan_file.parent
        run=folder.parent
        desc=run/"invocation.json"
        inv=read(desc) if desc.is_file() else {"argv":[]}
        instrumented="--profile" in inv["argv"]
        observer_path=run/"phase6_observer.json"
        observer=read(observer_path) if observer_path.is_file() else {}
        if observer:
            instrumented=observer["observer"]!="off"
        files=sorted(folder.glob("0*_*.json"))
        if not files:
            failures.append(dict(arm=str(folder),reason="NO_REQUEST_RECEIPTS"))
        plan=read(plan_file)
        for file in files:
            try:
                data=read(file)
                if "method" not in data or not data.get("summary") or not data.get("rows"):
                    failures.append(dict(arm=str(file),reason=data.get("status","INCOMPLETE")))
                    continue
                row,samples=serving_row(file,data,plan,inv)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                failures.append(dict(arm=str(file),error=type(exc).__name__,reason=str(exc)))
                continue
            part=int(file.stem.rsplit("_",1)[-1])
            row.update(part=part,receipt_sha256=sha(file),plan_sha256=sha(plan_file),
                       unique_prompts=len({r["prompt_sha256"] for r in data["rows"]}),
                       output_contract=max(r["expected_output_tokens"] for r in data["rows"]),
                       user_burst_request_p95_ms=bench.percentile([
                           q for r in data["rows"] if r["status"]=="OK" and (q:=bench.percentile(
                                   bench.request_metrics(r)["positive_delivery_gaps_ms"],.95)) is not None],.95))
            if data.get("expected_cancellation"):
                row["evidence"]="CORRECTNESS_ONLY"
            elif instrumented or data.get("host_observer"):
                row["evidence"]="OBSERVER_ACTIVE" if part==1 else "OBSERVER_CLEAN_CONTROL"
            if "metrics_before" in data:
                stats=counters(data)
                row.update(accepted_per_round=stats["accepted_per_round"],
                           accepted_prefix_hist=json.dumps(stats["prefix_hist"],separators=(",",":")))
            row["online_gate"]=qualification(row,whitelist)
            rows.append(row)
            queue.extend(dict(source=str(file),**x) for x in samples)
            batch=None
            if not data.get("expected_cancellation"):
                try:
                    batch=draft_batches(file,data)
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    failures.append(dict(arm=str(file),telemetry="DRAFT_ACTOR",reason=str(exc)))
            if batch:
                actor.append(dict(run=row["run"],method=row["method"],k=row["k"],layout=row["layout"],
                                  gpu_budget=row["gpu_budget"],workload=row["workload"],qps=row["qps"],
                                  part=part,evidence=row["online_gate"],**batch))
            if compute_sensitivity and row["online_gate"]=="QUALIFIED_ONLINE_SERVING":
                oracle.extend(dict(source=str(file),run=row["run"],gpus=row["gpus"],
                           layout=row["layout"],method=row["method"],k=row["k"],
                           workload=row["workload"],qps=row["qps"],**x) for x in sensitivity(data))
        snapshots.append(dict(run=run.name,arm=folder.name,plan_sha256=sha(plan_file),
                              invocation=str(desc),invocation_sha256=sha(desc) if desc.is_file() else None,
                              source_sha256=inv.get("source_sha256"),
                              observer_source_sha256=observer.get("source_sha256"),
                              observer_receipt_sha256=sha(observer_path) if observer else None))
    return rows,queue,oracle,failures,snapshots,actor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--qualifications",type=Path)
    p.add_argument("--slo-sensitivity",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True)
    rules=read(a.qualifications) if a.qualifications else []
    rows,queue,oracle,failures,snapshots,actor=collect(a.root,rules,a.slo_sensitivity)
    csv_out(a.out/"serving.csv",rows)
    csv_out(a.out/"queue.csv",queue)
    csv_out(a.out/"shared_draft_batches.csv",actor)
    csv_out(a.out/"slo_sensitivity.csv",oracle)
    dump(a.out/"failed_receipts.json",failures)
    dump(a.out/"run_provenance.json",snapshots)
    dump(a.out/"region_cells.json",list(cells(rows)))
    print(len(rows),"online receipts",len(failures),"incomplete or disqualified inputs")


if __name__=="__main__":
    main()
