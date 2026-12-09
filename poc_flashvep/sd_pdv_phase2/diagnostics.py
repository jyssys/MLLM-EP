"""Audit warm-up, queue depth, communication, and sampled resident memory."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import re
from time import monotonic,time

from ..sd_pdv_motivation_discovery.analyze import counters,flat_metrics,read
from .review import write_csv,write_json


JIT=re.compile(r"(\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*WARNING.*\[jit_monitor\.py:\d+\].*compilation")


def audit(path,base_clock):
    value=read(path)
    if not value.get("summary"):
        return None
    plans=read(path.parent/"plan.json")
    offset=value.get("epoch_minus_monotonic",base_clock)
    approx= "epoch_minus_monotonic" not in value
    begin=value["zero"]
    end=max(x["done"] for x in value["rows"])
    sample={}
    mempath=path.parent/"device_memory.json"
    if mempath.exists():
        for item in read(mempath)["rows"]:
            name=str(item["gpu"])
            view=sample.setdefault(name,{"largest_in_cohort":0,"largest_over_lifetime":0,"samples":0})
            view["largest_over_lifetime"]=max(view["largest_over_lifetime"],item["memory_used_bytes"])
            if begin<=item["monotonic"]<=end:
                view["largest_in_cohort"]=max(view["largest_in_cohort"],item["memory_used_bytes"])
                view["samples"]+=1
    year=datetime.fromtimestamp(plans["start_epoch"]).year
    events=[]
    for log in sorted(path.parent.glob("*.log")):
        with log.open() as stream:
            for line in stream:
                m=JIT.search(line)
                if not m:
                    continue
                t=datetime.strptime(f"{year}-{m[1]}","%Y-%m-%d %H:%M:%S").timestamp()-offset
                position=("inside" if begin<=t and t+1<=end else "boundary"
                          if t<=end and t+1>=begin else "outside")
                if position!="outside":
                    events.append(dict(server=log.name,source_second=m[1],position=position,
                                       cohort_relative_second=t-begin))
    queue=Counter()
    for snap in value.get("queue") or ():
        current=Counter()
        for (gpu,metric),v in flat_metrics(snap).items():
            kind=metric.split("{")[0].replace("vllm:","")
            if kind in ("num_requests_running","num_requests_waiting"):
                current[kind]+=v
                tag=f"{gpu}:{kind}"
                queue[tag]=max(queue[tag],v)
        for tag,v in current.items():
            queue[tag]=max(queue[tag],v)
    work=(counters(value) if "metrics_before" in value else {"counters":{}})["counters"]
    return dict(path=str(path),workload=value["workload"],method=value["method"],layout=value["layout"],
                status=value["status"],jit_events_in_or_near_cohort=events,
                approximate_clock_mapping=approx,memory=sample,peak_native_queues=dict(queue),
                connector_counters={k:v for k,v in work.items() if "nixl" in k or "kv_transfer" in k})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    offset=time()-monotonic()
    results=[result for f in sorted(a.runs.glob("*/*/0*_0.json")) if (result:=audit(f,offset))]
    write_json(a.out/"runtime_diagnostics.json",results)
    write_csv(a.out/"runtime_diagnostics.csv",[dict(
        path=r["path"], method=r["method"],layout=r["layout"],workload=r["workload"],
        jit_events=len(r["jit_events_in_or_near_cohort"]),
        max_device_gib=max([x["largest_in_cohort"] for x in r["memory"].values()],default=0)/2**30
        if r["memory"] else None,
        peak_running=r["peak_native_queues"].get("num_requests_running"),
        peak_waiting=r["peak_native_queues"].get("num_requests_waiting")) for r in results])


if __name__=="__main__":
    main()
