"""Normalize Native Nsight CUDA/NVTX activity for the existing physical gate."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
import csv
import json
from pathlib import Path
import re
import sqlite3
import subprocess


def nearest_inside(rows, starts, stamp):
    """Find the innermost NVTX interval enclosing a host launch."""
    found=None
    for i in range(bisect_right(starts,stamp)-1,-1,-1):
        row=rows[i]
        if found is not None and row["start"]<found["start"]:
            break
        if row["start"]<=stamp<row["end"] and (
                found is None or row["end"]<found["end"]):
            found=row
    return found


def convert(database, target, uuid):
    with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True)) as sql:
        sql.row_factory=sqlite3.Row
        tables={r[0] for r in sql.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        needed={"NVTX_EVENTS","StringIds","TARGET_INFO_GPU","DIAGNOSTIC_EVENT",
                "TARGET_INFO_CUDA_CONTEXT_INFO","CUPTI_ACTIVITY_KIND_KERNEL"}
        if not needed<=tables:
            raise ValueError(f"Missing Nsight tables: {sorted(needed-tables)}")
        gpu={r["id"]:"GPU-"+r["uuid"].removeprefix("GPU-")
             for r in sql.execute("SELECT id,uuid FROM TARGET_INFO_GPU") if r["uuid"]}
        texts={r["id"]:r["value"] for r in sql.execute("SELECT id,value FROM StringIds")}
        diagnostics=[dict(r) for r in sql.execute("SELECT severity,text FROM DIAGNOSTIC_EVENT")]
        incomplete=[r for r in diagnostics if re.search(
            r"(dropp(?:ed|ing)|lost) (?:\d+ )?(?:activity |trace |CUDA )?(?:records|events)"
            r"|\bCUPTI\b.*(?:error|fail)",r["text"],re.I) and r["severity"]>1]
        by_thread,clocks,shapes=defaultdict(list),defaultdict(list),defaultdict(list)
        for r in sql.execute("SELECT start,end,text,textId,globalTid FROM NVTX_EVENTS ORDER BY start,end DESC"):
            label=r["text"] or texts.get(r["textId"],"")
            t=r["globalTid"]
            if label.startswith("SD.CLOCK "):
                clocks[t].append((r["start"],int(label.split()[1])))
            elif label.startswith("SD.SHAPE "):
                shapes[t].append((r["start"],json.loads(label.removeprefix("SD.SHAPE "))))
            elif label.startswith("SD.") and r["end"] is not None:
                by_thread[t].append(dict(label=label[3:],start=r["start"],end=r["end"]))
        if len(clocks)!=1 or len(next(iter(clocks.values())))!=2:
            raise ValueError("Require two monotonic anchors from one Native worker")
        (start0,start_host),(end0,end_host)=next(iter(clocks.values()))
        if end0<=start0 or abs((end_host-start_host)/(end0-start0)-1)>.005:
            raise ValueError("Nsight and monotonic anchors disagree")
        # Nsight's GPU inventory IDs are not the engine's CUDA ordinals.
        # This converter accepts one UUID in CUDA_VISIBLE_DEVICES. Resolve
        # ordinal zero through that plan and verify the traced worker context.
        process=(next(iter(clocks))>>24)&0xffffff
        contexts={r["deviceId"] for r in sql.execute(
            "SELECT deviceId FROM TARGET_INFO_CUDA_CONTEXT_INFO WHERE processId=?",(process,))}
        if uuid not in gpu.values() or contexts!={0}:
            raise ValueError("The traced worker does not have exactly one registered CUDA device")
        registered=[]
        starts={}
        for t,values in by_thread.items():
            marks=shapes[t]
            shape_starts=[x for x,_ in marks]
            starts[t]=[r["start"] for r in values]
            for r in values:
                ix=bisect_right(shape_starts,r["start"])
                if r["label"]=="TARGET" and ix<len(marks) and marks[ix][0]<r["end"]:
                    r["shape"]=marks[ix][1]
                r["id"]=len(registered)+1
                registered.append(r)
        labels=defaultdict(set)
        cpu_tables=("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER")
        for name in cpu_tables:
            if name not in tables:
                continue
            for r in sql.execute(f"SELECT start,globalTid,correlationId FROM {name}"):
                t=r["globalTid"]
                if t in starts and r["correlationId"] is not None:
                    mark=nearest_inside(by_thread[t],starts[t],r["start"])
                    if mark:
                        labels[(t>>24,r["correlationId"])].add(mark["id"])
        seen=set()
        exact_kernel_rows=0
        with target.open("x",newline="") as stream:
            out=csv.writer(stream)
            out.writerow(("kind","start","end","extra","corr","stream","device","graph"))
            for seq,r in enumerate(sql.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL"),1):
                dev=r["deviceId"]
                if r["end"]<=start0 or r["start"]>=end0:
                    continue
                seen.add(dev)
                if r["globalPid"] is not None and (r["globalPid"]>>24)&0xffffff==process:
                    # Nsight globalPid has the thread bits cleared.
                    marks=labels.get((r["globalPid"]>>24,r["correlationId"]),())
                    if len(marks)==1:
                        out.writerow(("E",0,0,next(iter(marks)),seq,0,dev,0))
                out.writerow(("K",r["start"],r["end"],0,seq,r["streamId"],dev,
                              (r["graphNodeId"] or 0) if "graphNodeId" in r.keys() else 0))
                exact_kernel_rows+=1
            if incomplete:
                out.writerow(("Z",len(incomplete),0,0,0,0,0,0))
        if not exact_kernel_rows or seen!={0}:
            raise ValueError("Kernel-device UUID does not match the reserved worker")
        with target.with_suffix(".ranges.json").open("x") as out:
            json.dump(dict(clock_start=[start0,start_host],clock_end=[end0,end_host],
                           status=0,ranges=registered,activity_device_uuid={0:uuid},
                           traced_process_id=process,
                           collector="nsight_cuda_nvtx_nodes",kernel_only=True,
                           diagnostics=incomplete,database=str(database)),out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",type=Path)
    a=p.parse_args()
    plan=json.loads((a.arm/"plan.json").read_text())
    for worker in plan["servers"]:
        if worker["env"]["CUDA_VISIBLE_DEVICES"]!=worker["uuid"]:
            raise ValueError("Nsight requires one physical UUID per exported worker")
        base=a.arm/f"gpu{worker['gpu']}"
        source=base.with_suffix(".nsys-rep")
        if not source.is_file():
            raise FileNotFoundError(source)
        sql=base.with_suffix(".sqlite")
        if not sql.is_file():
            subprocess.run(["nsys","export","--type=sqlite",f"--output={sql}",str(source)],
                           check=True)
        convert(sql,base.with_suffix(".csv"),worker["uuid"])


if __name__=="__main__":
    main()
