"""Bind Nsight kernels and copies to the existing request-level marker schema."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import sqlite3
import subprocess

from ..sd_pdv_phase4.nsight_activity import nearest_inside
from ..sd_pdv_phase7.common import read, write
from .nsight_peer import select


def normalize(db,folder):
    plan=read(folder/"plan.json")["servers"]
    inventory={r["uuid"].removeprefix("GPU-"):r["id"] for r in
               select(db,"TARGET_INFO_GPU",("id","uuid")) if r["uuid"]}
    texts={r["id"]:r["value"] for r in select(db,"StringIds",("id","value"))}
    intervals=defaultdict(list)
    clocks=defaultdict(list)
    for r in select(db,"NVTX_EVENTS",("start","end","text","textId","globalTid")):
        label=r["text"] or texts.get(r["textId"],"")
        t=r["globalTid"]
        if label.startswith("SDUM_CLOCK "):
            _,g,host=label.split()
            clocks[(int(g),t>>24)].append((r["start"],int(host)))
        elif label.startswith("SDUM_RANGE ") and r["end"] is not None:
            _,g,id_=label.split()
            intervals[t].append(dict(gpu=int(g),id=int(id_),start=r["start"],end=r["end"]))
    diagnostics=[dict(x) for x in select(db,"DIAGNOSTIC_EVENT",("text","severity")) if x["severity"]>1
                 and re.search(r"(dropp(?:ed|ing)|lost) (?:\d+ )?(?:activity |trace |CUDA )?(?:records|events)"
                               r"|\bCUPTI\b.*(?:error|fail)",x["text"],re.I)]
    starts={}
    for t,v in intervals.items():
        v.sort(key=lambda x:x["start"])
        starts[t]=[x["start"] for x in v]
    calls=defaultdict(set)
    for kind in ("CUPTI_ACTIVITY_KIND_RUNTIME","CUPTI_ACTIVITY_KIND_DRIVER"):
        for r in select(db,kind,("start","globalTid","correlationId")):
            t=r["globalTid"]
            if t in starts and r["correlationId"] is not None:
                m=nearest_inside(intervals[t],starts[t],r["start"])
                if m:
                    calls[t>>24,r["correlationId"]].add(m["id"])
    contexts=defaultdict(set)
    for r in select(db,"TARGET_INFO_CUDA_CONTEXT_INFO",("deviceId","processId")):
        contexts[r["processId"]].add(r["deviceId"])
    kernels=defaultdict(list)
    mem=defaultdict(list)
    sync=defaultdict(list)
    for table,store in (("CUPTI_ACTIVITY_KIND_KERNEL",kernels),("CUPTI_ACTIVITY_KIND_MEMCPY",mem),
                        ("CUPTI_ACTIVITY_KIND_SYNCHRONIZATION",sync)):
        for r in select(db,table,("globalPid","start","end","deviceId","streamId","correlationId")):
            if r["globalPid"] is not None:
                store[r["globalPid"]>>24].append(r)
    rec={}
    for w in plan:
        gpu=w["gpu"]
        clock=[(pid,marks) for (g,pid),marks in clocks.items() if g==gpu]
        if len(clock)!=1 or len(clock[0][1])<2:
            raise ValueError(f"GPU {gpu} lacks independent Nsight clock anchors")
        pid,marks=clock[0]
        xa,xb=sorted(marks)[0],sorted(marks)[-1]
        ratio=(xb[1]-xa[1])/(xb[0]-xa[0])
        clock_error=max(abs(h-xa[1]-(n-xa[0])*ratio) for n,h in marks)
        if abs(ratio-1)>.005 or clock_error>500000:
            raise ValueError("Unqualified Nsight clock alignment")
        meta=read(folder/f"nsight_marks_gpu{gpu}.json")
        visible=meta["visible"]
        if not all(v.removeprefix("GPU-") in inventory for v in visible):
            raise ValueError("Nsight inventory omits a registered physical GPU")
        index=set(range(len(visible)))
        if contexts[pid&0xffffff]!=index:
            raise ValueError(f"Nsight CUDA contexts do not confirm registered visibility: {contexts[pid&0xffffff]}")
        ranges=meta["ranges"]
        tag_by_id={r["id"]:r["label"] for r in ranges}
        target=folder/f"gpu{gpu}.csv"
        types=Counter()
        with target.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("kind","start","end","extra","corr","stream","device","graph"))
            counter=0
            for label,data in (("K",kernels[pid]),("M",mem[pid]),("S",sync[pid])):
                for r in data:
                    if r["end"]<=xa[0] or r["start"]>=xb[0] or r["end"]<=r["start"]:
                        continue
                    if r["deviceId"] not in index:
                        raise ValueError("A CUDA event maps outside the registered process")
                    counter+=1
                    linked=calls.get((pid,r["correlationId"]),())
                    name=None
                    if len(linked)==1:
                        mark=next(iter(linked))
                        name=tag_by_id.get(mark)
                        if name:
                            writer.writerow(("E",0,0,mark,counter,0,r["deviceId"],0))
                    if label=="K":
                        writer.writerow(("K",r["start"],r["end"],0,counter,r["streamId"],r["deviceId"],
                                         r["graphNodeId"] or 0))
                        types["K"]+=1
                        continue
                    if label=="S":
                        writer.writerow(("S",r["start"],r["end"],r["syncType"],counter,r["streamId"],r["deviceId"],0))
                        types["S"]+=1
                        continue
                    src,dst=r["srcDeviceId"],r["dstDeviceId"]
                    if src in index and dst in index and src!=dst:
                        k,flags="X",(int(src)<<16)|int(dst)
                        if name:
                            types["peer_"+name]+=1
                    else:
                        k,flags="M",r["copyKind"]
                    writer.writerow((k,r["start"],r["end"],r["bytes"],counter,r["streamId"],r["deviceId"],flags))
                    types[k]+=1
            if diagnostics:
                writer.writerow(("Z",len(diagnostics),0,0,0,0,0,0))
        if not types["K"]:
            raise ValueError("No captured GPU kernels")
        write(target.with_suffix(".ranges.json"),dict(clock_start=xa,clock_end=xb,ranges=ranges,
            activity_device_uuid=dict(enumerate(visible)),status=int(bool(diagnostics)),collector="nsight_node_cuda_nvtx",
            diagnostics=diagnostics,raw_nsight=True,clock_error_ns=clock_error),compact=True)
        rec[gpu]=dict(counts=dict(types),clock_error_ns=clock_error,gpu_mapping=dict(enumerate(visible)))
    write(folder/"nsight_normalization.json",dict(receipt=rec,diagnostics=diagnostics))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture",type=Path)
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    sql=a.capture.with_suffix(".sqlite")
    if not sql.is_file():
        result=subprocess.run(["nsys","export","--type=sqlite",f"--output={sql}",str(a.capture)],capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))
    with sqlite3.connect(sql.resolve().as_uri()+"?mode=ro",uri=True) as db:
        db.row_factory=sqlite3.Row
        normalize(db,a.folder)


if __name__=="__main__":
    main()
