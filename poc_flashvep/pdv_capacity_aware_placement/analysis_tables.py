"""Write per-arm native work, service, and quality tables without collapsing units."""

import argparse
from bisect import bisect_left, bisect_right
import csv
import json
from pathlib import Path
from statistics import median

from .budget import collect_leases
from .demand import qualified
from .placement import from_measurement


def emit(path,rows):
    with path.open("x",newline="") as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        out=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def identity(r):
    p=from_measurement(r)
    return dict(source=r["path"],raw_sha256=r["sha256"],experiment=r["experiment"],
                measurement_scope=r["scope"],task=r["dataset"],pair=r["pair"],qps=r["qps"],
                realized_qps=r["realized_qps"],offered=r["count"],independent_problems=r["unique_problems"],
                budget=r["budget"],placement=p.key,search=r["algorithm"],width=r["width"],
                interval=r["verify_every"],finished=r["complete"],verified=r["verified"],
                valid_runtime=qualified(r))


def exposure(r):
    a=r["workload"]["critical_path_mean_ms"]
    span=sum(a.values())
    return dict(**identity(r),**{"exposed_"+k+"_mean_ms":v for k,v in a.items()},
                v_share_exposed=a.get("v",0.)/span if span else None,
                p_and_d_separately_visible="p" in a and "d" in a,
                qualifier="MEASURED_HOST_TRACE_NOT_GPU_TIME")


def metrics(row):
    data=identity(row)
    data.update(
        accuracy=row["accuracy"],correct=row["correct"],failed=row["failed"],
        critique_cap_affected_requests=row["verified_with_critique_cap"],
        final_p50_ms=row["final_ms"]["p50"],final_p95_ms=row["final_ms"]["p95"],
        final_p99_ms=row["final_ms"]["p99"],ttft_p95_ms=row["ttft_ms"]["p95"],
        tpot_p95_ms=row["tpot_ms"]["p95"],tbt_p99_ms=row["tbt_ms"]["p99"],
        decode_pass=row["interactive"]["decode_pass"],
        gpu_seconds_per_correct=row["duration_s"]*row["budget"]/row["correct"] if row["correct"] else None,
        gpu_seconds_per_completed=row["gpu_seconds_per_complete"],
        drain_s=row["sustained"]["drain_s"],regime=row["sustained"]["label"],
        interim_done_over_arrivals=row["sustained"]["valid_completions_over_arrivals"],
        max_unsettled=row["backlog"]["peak_unsettled"],
        native_preemptions=sum(x.get("native_preemptions",0) or 0 for x in row["native"].values()),
    )
    for role,count in row.get("attempted_api_recorded",{}).get("total",{}).items():
        data["attempted_"+role]=count
    for x in row["service_deadlines"]:
        d=x["deadline_s"]
        data[f"deadline_{d}_completed"]=x["verified_or_cot_complete"]
        data[f"deadline_{d}_completion_goodput"]=x["completion_goodput"]
        data[f"deadline_{d}_correct_goodput"]=x["correct_goodput"]
    return data


def demand(rows):
    for r in rows:
        vals=identity(r)
        for metric,x in r["per_verified_work"].items():
            yield dict(vals,metric=metric,conditioning="valid verified or valid CoT only",**x)


def comm_and_queue(rows):
    for r in rows:
        vals=identity(r)
        for role,x in r["native"].items():
            counts=r.get("nixl",{}).get(role,{})
            host=x.get("wall_histograms",{})
            yield dict(vals,role=role,native_queue_ms=host.get("queue",{}).get("mean_ms"),
                       native_preemptions=x.get("native_preemptions"),
                       native_prefix_hits=x.get("native_prefix_hits"),
                       native_prefix_queries=x.get("native_prefix_queries"),
                       native_scheduled_tokens=x.get("iteration_token_sum"),
                       nixl_transfers=counts.get("transfers"),nixl_bytes=counts.get("bytes_transferred"),
                       nixl_transfer_mean_ms=counts.get("transfer_wall",{}).get("mean_ms"),
                       nixl_post_mean_ms=counts.get("post_wall",{}).get("mean_ms"),
                       nixl_failed_transfers=counts.get("failed_transfers"),
                       qualifier="Native wall histograms include queueing. Transfer time can overlap.")


def engine_iterations(rows):
    for r in rows:
        for role,book in r.get("native_iterations",{}).items():
            for bucket in book["cumulative"]:
                yield dict(identity(r),role=role,iterations=book["iterations"],lanes=book["lanes"],
                    contributing_lanes=book["contributing_lanes"],
                    iteration_tokens_upper=bucket["upper"],cumulative_count=bucket["count"],
                    cumulative_fraction=bucket["fraction"],measure=book["scope"])


def interval_link_counters(samples,uuid,start,end):
    deltas=[]
    for a,b in zip(samples,samples[1:]):
        if a["time"]<start or b["time"]>end or b["time"]<=a["time"]:
            continue
        x,y=a["per_link"].get(uuid,{}),b["per_link"].get(uuid,{})
        if not x or set(x)!=set(y):
            continue
        tx=[y[k]["tx_kib"]-x[k]["tx_kib"] for k in x]
        rx=[y[k]["rx_kib"]-x[k]["rx_kib"] for k in x]
        if min(tx+rx)<0:
            continue
        deltas.append((b["time"]-a["time"],sum(tx),sum(rx)))
    return dict(nvlink_intervals=len(deltas),nvlink_observed_seconds=sum(x[0] for x in deltas) if deltas else None,
                nvlink_tx_kib=sum(x[1] for x in deltas) if deltas else None,
                nvlink_rx_kib=sum(x[2] for x in deltas) if deltas else None)


def resource_context(rows,root):
    data=[]
    for line in (root/"resource_watch.jsonl").read_text().splitlines():
        if line.rstrip().endswith("}"):
            data.append(json.loads(line))
    data.sort(key=lambda x:x["epoch"])
    epochs=[x["epoch"] for x in data]
    links=sorted((x["nvlink"] for x in data if x.get("nvlink")),key=lambda x:x["time"])
    inventory=collect_leases(root)["scopes"]
    for r in rows:
        start=r["measurement_epoch"]
        if start is None:
            continue
        end=start+r["duration_s"]
        here=data[bisect_left(epochs,start):bisect_right(epochs,end)]
        others=[(x["scope"],min(x["end_epoch"],end)-max(x["start_epoch"],start),x["gpus"])
                for x in inventory if x["scope"]!=r["experiment"] and x["reservation_s"] is not None
                and x["start_epoch"]<end and x["end_epoch"]>start]
        for gpu in r["gpus"]:
            device=[v for x in here for v in x["gpu"] if v[0]==str(gpu)]
            load=[x["load_average"][0] for x in here]
            mem=[x["host_memory_kib"]["MemAvailable"] for x in here if "MemAvailable" in x["host_memory_kib"]]
            if not device:
                continue
            uuid=device[0][1]
            yield dict(**identity(r),gpu=gpu,uuid=uuid,wall_samples=len(device),
                       sampled_gpu_util_median_percent=median(float(v[3]) for v in device),
                       gpu_memory_mib_median=median(float(v[2]) for v in device),
                       gpu_memory_mib_max=max(float(v[2]) for v in device),
                       host_1min_load_median=median(load),host_available_kib_min=min(mem,default=None),
                       overlapping_scopes=json.dumps(others),
                       **interval_link_counters(links,uuid,start,end),
                       boundary="nvidia-smi samples and full in-window link counter deltas. Not kernel-active time or per-role NVLink traffic.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resource-root",type=Path)
    a=p.parse_args()
    data=json.loads(a.runs.read_text())["runs"]
    a.out.mkdir(parents=True,exist_ok=False)
    items=dict(
        serving=[metrics(r) for r in data],
        workload=list(demand(data)),
        host_exposure=[exposure(r) for r in data],
        native_queue_and_nixl=list(comm_and_queue(data)),
        native_iteration_distribution=list(engine_iterations(data)),
    )
    if a.resource_root:
        items["shared_resources"]=list(resource_context(data,a.resource_root))
    for name,rows in items.items():
        emit(a.out/(name+".csv"),rows)


if __name__=="__main__":
    main()
