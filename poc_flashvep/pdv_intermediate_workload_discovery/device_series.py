"""Extract device active fractions and inter-role overlap from qualified CUPTI."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from ..pdv_capacity_aware_placement.optimizer import save, sha


DTYPE=np.dtype([("start","<u8"),("end","<u8"),("device","<u4"),
                 ("context","<u4"),("stream","<u4"),("graph","<u4")])


def merge(starts,ends):
    if not len(starts):
        return starts,ends
    order=np.argsort(starts,kind="stable")
    a,b=starts[order],ends[order]
    old=np.maximum.accumulate(b)
    a[1:]=np.maximum(a[1:],old[:-1])
    good=b>a
    return a[good],b[good]


def group_union(items):
    return merge(*[np.concatenate(xs) for xs in zip(*items,strict=True)])


def active(a,b,t):
    """Cumulative union measure at bins from actual nonoverlapping ranges."""
    if not len(a):
        return np.zeros_like(t)
    n=np.searchsorted(a,t,side="right")
    size=b-a
    prefix=np.concatenate((np.array([0],dtype=np.int64),np.cumsum(size,dtype=np.int64)))
    last=np.maximum(0,n-1)
    return np.where(n>0,prefix[last]+np.minimum(t-a[last],size[last]),0)


def analyze(receipt,period):
    info=json.loads(receipt.read_text())
    if (not info["evidence"].startswith("QUALIFIED_DEVICE_") or
            not info["observer_qualification"]["qualified"] or info["activity"]["observational_problems"]):
        raise ValueError("Do not render unqualified device counters as a measured timeline.")
    data=info["activity"]
    first,last=[round(1e9*data[k]) for k in ("start_s","end_s")]
    t=np.r_[np.arange(first,last,round(period*1e9),dtype=np.int64),last]
    gpu=defaultdict(list)
    role=defaultdict(list)
    role_per_device=defaultdict(list)
    for s in data["streams"]:
        p=receipt.parent/"capture"/s["path"]
        if sha(p)!=s["sha256"]:
            raise ValueError("Kernel record no longer matches the observer receipt.")
        raw=np.memmap(p,dtype=DTYPE,mode="r")
        shift=round(sum(s["clock_start_end_offset_ns"])/len(s["clock_start_end_offset_ns"]))
        a=np.maximum(first,raw["start"].astype(np.int64)+shift)
        b=np.minimum(last,raw["end"].astype(np.int64)+shift)
        good=b>a
        pair=merge(a[good],b[good])
        gpu[s["gpu"]].append(pair)
        role[s["role"]].append(pair)
        role_per_device[s["role"],s["gpu"]].append(pair)
    pairs={k:group_union(v) for k,v in role.items()}
    answer={}
    for g,v in gpu.items():
        a,b=group_union(v)
        total=float(np.sum(b-a)/1e9)
        if abs(total-data["gpu_seconds"][str(g)])>1e-6:
            raise ValueError("Activity reanalysis did not reproduce the device union.")
        answer[g]=dict(seconds=total,fractions=(np.diff(active(a,b,t))/np.diff(t)).round(6).tolist())
    overlap=[]
    def common(a,b):
        u,v=group_union((a,b))
        simultaneous=int(np.sum(a[1]-a[0])+np.sum(b[1]-b[0])-np.sum(v-u))/1e9
        return dict(wall_seconds=simultaneous,fraction=simultaneous/((last-first)/1e9))
    for (x,a),(y,b) in combinations(pairs.items(),2):
        overlap.append(dict(roles=[x,y],**common(a,b)))
    by_device=[]
    for g in gpu:
        same={r:group_union(v) for (r,d),v in role_per_device.items() if d==g}
        for (x,a),(y,b) in combinations(same.items(),2):
            by_device.append(dict(gpu=g,roles=[x,y],**common(a,b)))
    return dict(scope="MEASURED_DEVICE_AGGREGATE_TIMELINE",receipt_sha256=sha(receipt),
        source_observed_trace_sha256=info["arms"][1]["sha256"],
        bin_edges_s=((t-round(1e9*data.get("run_zero_s",data["start_s"])))/1e9).round(6).tolist(),
        per_gpu=answer,inter_role_wall_overlap=overlap,colocated_role_overlap=by_device,
        note="Device kernel unions, not per-request kernel attribution. A role's overlap measures common "
             "wall time with another role; distinct GPUs can actually execute simultaneously.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--period",type=float,default=.2)
    a=p.parse_args()
    if not .005<=a.period<=5:
        p.error("Use a bounded timeline display window.")
    save(a.out,analyze(a.receipt,a.period))


if __name__=="__main__":
    main()
