"""Summarize measured serving loads without inferring capacity from completion."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..sd_pdv_phase3.reporting import reasons
from ..sd_pdv_phase7.common import origin, read, write
from ..sd_pdv_phase7.evaluation import csv_write


def load_stats(data):
    rows=data["rows"]
    a=np.sort(np.asarray([r["scheduled"] for r in rows]))
    d=np.sort(np.asarray([r["done"] for r in rows if r["status"]=="OK"]))
    elapsed=float(a[-1]-a[0]) if len(a)>1 else 0.
    result=dict(arrival_window_s=elapsed,queue_growth_req_s=None,
                achieved_steady_req_s=None,mean_outstanding=None)
    if elapsed<=0:
        return result
    lo,hi=(a[0]+x*elapsed for x in (.20,.85))
    x=np.linspace(lo,hi,81)
    q=np.searchsorted(a,x,side="right")-np.searchsorted(d,x,side="right")
    throughput=(np.searchsorted(d,hi)-np.searchsorted(d,lo))/(hi-lo)
    result.update(queue_growth_req_s=float(np.polyfit(x-lo,q,1)[0]),
                  achieved_steady_req_s=float(throughput),mean_outstanding=float(np.mean(q)),
                  p95_outstanding=float(np.quantile(q,.95)),steady_sample_range_s=[lo-a[0],hi-a[0]])
    return result


def utilization(memory, rows):
    if not memory:
        return None
    start,end=rows[0]["scheduled"],rows[-1]["scheduled"]
    by_device=defaultdict(list)
    for s in memory["rows"]:
        if start<=s["monotonic"]<=end:
            by_device[s["gpu"]].append(s)
    return {gpu:dict(samples=len(samples),
                     peak_memory_bytes=max(s["memory_used_bytes"] for s in samples),
                     mean_nvml_gpu_util_pct=float(np.mean([s["nvml_util_gpu"] for s in samples])))
            for gpu,samples in by_device.items()}


def worker_queues(data):
    by_role=defaultdict(list)
    interval=data["rows"][-1]["scheduled"]-data["rows"][0]["scheduled"]
    zero=data["rows"][0]["scheduled"]
    skipped=0
    for sample in data.get("queue",[]):
        if not sample or not all("lines" in s and "time" in s and "role" in s for s in sample):
            skipped+=1
            continue
        summed=defaultdict(list)
        for s in sample:
            waiting=[line for line in s["lines"] if line.startswith("vllm:num_requests_waiting{")]
            if waiting:
                summed[s["role"]].append((s["time"]-zero,sum(float(x.rsplit(" ",1)[1]) for x in waiting)))
        for role, values in summed.items():
            by_role[role].append((min(t for t,_ in values),sum(n for _,n in values)))
    out={}
    for role,values in by_role.items():
        steady=[(t,n) for t,n in values if .20*interval<=t<=.85*interval]
        out[role]=dict(samples=len(values),peak=max(n for _,n in values),
                       slope_req_s=float(np.polyfit(*np.asarray(steady).T,1)[0]) if len(steady)>=5 else None)
    return out,skipped


def summarize(path,raw):
    a=read(path)
    if not a.get("summary") or not a.get("rows"):
        return None
    root=path.parents[1]
    inv=read(root/"invocation.json")
    obsfile=root/"phase6_observer.json"
    observer=read(obsfile).get("observer","off") if obsfile.exists() else "off"
    phase=int(path.stem.split("_")[-1])
    spec=[r["speculative_decoding"] for r in a["rows"] if r.get("speculative_decoding")]
    offered=a["summary"]["offered"]
    completed=a["summary"]["completed"]
    slo=a["summary"]["slo_count"]
    drift=load_stats(a)
    # Screening identifies a repeatable candidate, not a saturation
    # theorem. Brief positive trends are not evidence of sustained overload.
    stable=(completed==offered and drift["queue_growth_req_s"] is not None
            and drift["queue_growth_req_s"]<=max(.12,.07*a["qps"])
            and .85*a["qps"]<=drift["achieved_steady_req_s"])
    eligible=slo/offered>=.90
    inputs=[r["input_tokens"] for r in a["rows"]]
    outputs=[len(r["output_ids"]) for r in a["rows"] if r["status"]=="OK"]
    n_round=sum(s.get("num_spec_steps",0) or 0 for s in spec)
    n_draft=sum(s.get("num_draft_tokens",0) or 0 for s in spec)
    n_accept=sum(s.get("num_accepted_draft_tokens",0) or 0 for s in spec)
    stats={f"{k}_{q}":a["summary"][k].get(q)
           for k in ("ttft_ms","tpot_ms","e2e_ms","request_burst_p95_ms","inter_emission_ms")
           for q in ("p50","p95","p99") if isinstance(a["summary"].get(k),dict)}
    gpu_file=path.parent/"device_memory.json"
    memory=read(gpu_file) if gpu_file.is_file() else None
    failures=[reasons(r) for r in a["rows"]]
    failure_counts=dict(Counter(k for group in failures for k in group))
    quarters=[dict(offered=len(ids),slo_pass=sum(not failures[i] for i in ids),
                   completed=sum(a["rows"][i]["status"]=="OK" for i in ids))
              for ids in np.array_split(np.arange(offered),4)] if offered>=128 else None
    by_worker,skips=worker_queues(a)
    return dict(run=root.name,layout=path.parent.name,workload=a["workload"],method=a["method"],k=a["k"],
                qps=a["qps"],part=phase,source=str(path.relative_to(raw)),
                observer=observer,batch_invariant="--batch-invariant" in inv["argv"],
                correctness_only=(inv.get("scope")=="CORRECTNESS_ONLY" or
                                  a.get("status")=="CORRECTNESS_ONLY"),
                budget=len(inv["gpus"]),same_gpu_set=inv["gpus"],offered=offered,completed=completed,
                completion=completed/offered,slo_count=slo,attainment=slo/offered,
                slo_85=slo/offered>=.85,slo_90=eligible,slo_95=slo/offered>=.95,
                output_tok_s=a["summary"].get("output_tok_s"),
                slo_goodput=slo/a["summary"]["first_arrival_to_drain_s"],
                arrival_to_drain_s=a["summary"]["first_arrival_to_drain_s"],
                serving_scope="SUSTAINED" if drift["arrival_window_s"]>=180 else "SCREEN",
                queue_screen_pass=stable,common_capacity_candidate=eligible and stable,
                input_p50=float(np.quantile(inputs,.5)),input_p95=float(np.quantile(inputs,.95)),
                output_p50=float(np.quantile(outputs,.5)) if outputs else None,
                output_p95=float(np.quantile(outputs,.95)) if outputs else None,
                unique_documents=len({origin(r) for r in a["rows"]}),
                nonexclusive_slo_failures=failure_counts,ordered_arrival_quartiles=quarters,
                slo_recompute_agrees=sum(not v for v in failures)==slo,
                observed_spec_rounds=n_round if spec else None,
                requests_with_spec_counters=len(spec),
                observed_draft_tokens=n_draft if spec else None,
                observed_accepted_tokens=n_accept if spec else None,
                acceptance=n_accept/n_draft if n_draft else None,
                rounds_per_output=n_round/sum(outputs) if sum(outputs) and spec else None,
                stage_waiting=by_worker,incomplete_queue_scrapes=skips,
                sampled_gpu_state=utilization(memory,a["rows"]),
                memory_receipt=str(gpu_file.relative_to(raw)) if memory else None)|drift|stats


def collect(raw,prefix=None):
    table=[]
    for folder in sorted((raw/"runs").iterdir()):
        if not folder.is_dir() or not (folder/"invocation.json").is_file():
            continue
        if prefix and not folder.name.startswith(prefix):
            continue
        for f in sorted(folder.glob("*/0*_*.json")):
            row=summarize(f,raw)
            if row:
                table.append(row)
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prefix")
    a=p.parse_args()
    if a.out.exists():
        p.error("Use a new serving summary path.")
    rows=collect(a.raw,a.prefix)
    write(a.out/"online_serving.json",rows)
    csv_write(a.out/"online_serving.csv",rows)
    print("Measured cohorts",len(rows),flush=True)


if __name__=="__main__":
    main()
