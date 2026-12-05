"""Associate sampled host activity and NVLink counters with measured windows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..pd_tts_salience_workload_reduction.serve import sha
from ..pdv_feedback_aware_placement.summarize import stats


def snapshots(path):
    with path.open() as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # A sample may be in flight when running an intermediate analysis.
                continue


def summarize(run, samples):
    begin=run.get("measurement_epoch")
    if not begin:
        return None
    end=begin+run["duration_s"]
    active=[r for r in samples if begin<=r["epoch"]<=end]
    if not active:
        return None
    physical={int(x[0]):x[1] for x in active[0]["gpu"]}
    mapped={physical[g] for g in run["gpus"]}
    vram=defaultdict(list)
    gpu_busy=defaultdict(list)
    mem_busy=defaultdict(list)
    peer_kinds=defaultdict(set)
    for s in active:
        for index,_,memory,util,mem_util,_ in s["gpu"]:
            if index.isdigit():
                if memory.isdigit():
                    vram[index].append(int(memory))
                if util.isdigit():
                    gpu_busy[index].append(int(util))
                if mem_util.isdigit():
                    mem_busy[index].append(int(mem_util))
        for gpu,pid,name,_ in s["compute_apps"]:
            if gpu not in mapped:
                peer_kinds[name].add(pid)
    intervals=[]
    nv=[r for r in active if r.get("nvlink")]
    for left,right in zip(nv,nv[1:]):
        elapsed=right["nvlink"]["time"]-left["nvlink"]["time"]
        if elapsed<=0:
            continue
        parts={}
        for gpu in sorted(physical):
            uid=physical[gpu]
            a=left["nvlink"]["per_link"].get(uid,{})
            b=right["nvlink"]["per_link"].get(uid,{})
            if not a or a.keys()!=b.keys():
                continue
            values={x:[b[link][x]-a[link][x] for link in a] for x in ("tx_kib","rx_kib")}
            if all(min(v)>=0 for v in values.values()):
                parts[str(gpu)]={key+"_per_s":sum(delta)/elapsed for key,delta in values.items()}
        intervals.append(dict(begin_epoch=left["epoch"],end_epoch=right["epoch"],
                              sample_duration_s=elapsed,physical_gpu=parts))
    return dict(path=run["path"],sampled_window=[begin,end],gpu_samples=len(active),
                peer_process_types={name:len(pids) for name,pids in peer_kinds.items()},
                host_load_1m=stats([r["load_average"][0] for r in active]),
                memory_used_mib={g:stats(x) for g,x in vram.items()},
                device_reported_utilization_pct={g:stats(x) for g,x in gpu_busy.items()},
                device_reported_memory_activity_pct={g:stats(x) for g,x in mem_busy.items()},
                nvlink_counter_intervals=intervals)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("runs","watch","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    samples=list(snapshots(a.watch))
    rows=json.loads(a.runs.read_text())["runs"]
    with a.out.open("x") as f:
        json.dump(dict(watch_sha256=sha(a.watch),watch_samples=len(samples),
                       scope="Approximate client measurement window. NVLink sums physical links and includes all processes.",
                       limits="Device-reported utilization is sampled, not kernel union. No samples do not mean no interference.",
                       runs=[result for r in rows if (result:=summarize(r,samples)) is not None]),f,indent=2)


if __name__=="__main__":
    main()
