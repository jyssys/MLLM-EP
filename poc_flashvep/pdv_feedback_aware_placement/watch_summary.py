"""Summarize sampled GPU and host context within declared Native reservations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def stats(values):
    return dict(samples=len(values),p50=median(values) if values else None,
                maximum=max(values,default=None))


def summarize(records,reservations):
    windows=defaultdict(list)
    for r in reservations:
        for gpu in r["gpus"]:
            windows[gpu].append((r["start_epoch"],r["end_epoch"]))
    def interval(gpu,t):
        return next((item for item in windows[gpu] if item[0]<=t<=item[1]),None)
    samples=defaultdict(lambda:defaultdict(list))
    nbytes=defaultdict(lambda:defaultdict(list))
    prev={}
    load=[]
    for x in records:
        t=x["epoch"]
        if not isinstance(x["gpu"],list):
            continue
        if any(interval(gpu,t) for gpu in range(8)):
            load.append(x["load_average"][0])
        for gpu,uuid,mem,util,mem_util,watt in x["gpu"]:
            i=int(gpu)
            reservation=interval(i,t)
            if not reservation:
                continue
            for key,value in (("memory_used_mib",mem),("nvml_gpu_utilization_pct",util),
                              ("nvml_memory_utilization_pct",mem_util),("power_watts",watt)):
                try:
                    samples[i][key].append(float(value))
                except ValueError:
                    pass
            nv=x.get("nvlink")
            if not nv or uuid not in nv.get("per_link",{}):
                continue
            current={k:sum(v[k] for v in nv["per_link"][uuid].values()) for k in ("tx_kib","rx_kib")}
            if i in prev:
                earlier,ev,old=prev[i]
                if ev==reservation and t>earlier:
                    for k in current:
                        if current[k]>=old[k]:
                            nbytes[i][k+"_per_s"].append((current[k]-old[k])/(t-earlier))
            prev[i]=(t,reservation,current)
    return dict(first_sample_epoch=min((r["epoch"] for r in records),default=None),
                last_sample_epoch=max((r["epoch"] for r in records),default=None),
                host_load_average_1m_with_native_reservation=stats(load),
                per_device={i:{k:stats(v) for k,v in {**samples[i],**nbytes[i]}.items()} for i in range(8)},
                limitation="Point samples include startup and ready idle. NVLink device counters are not per-request transfers or GPU kernel busy.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--reservations",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=sorted((json.loads(line) for path in a.root.glob("resource_watch*.jsonl")
                 for line in path.read_text().splitlines() if line),key=lambda r:r["epoch"])
    rec=json.loads(a.reservations.read_text())["runs"]
    with a.out.open("x") as f:
        json.dump(summarize(rows,rec),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
