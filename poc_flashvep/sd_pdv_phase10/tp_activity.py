"""Bounded external capture of physical activity for same-TP worker groups."""

import argparse
import asyncio
from collections import defaultdict
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
from time import monotonic
from unittest.mock import patch

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase9.evaluation import correctness
from .serve import main as serve


MARKER = "phase10-tp-physical-window"
WINDOW_S = 12.
DELAY_S = 8.


def registered_processes(out, layout):
    import psutil

    arm = out / layout
    plan = read(arm / "plan.json")
    owners = read(arm / "owned_processes.json")
    roots = {owners[w["url"]]: [v.removeprefix("GPU-") for v in
             w["env"]["CUDA_VISIBLE_DEVICES"].split(",")] for w in plan["servers"]}
    actor = out / f"{layout}.shared_actor.json"
    if actor.is_file():
        row = read(actor)
        roots[row["pid"]] = [v.removeprefix("GPU-") for v in row["visible_devices"].split(",")]
    mapped = {}
    for pid, devices in roots.items():
        proc = psutil.Process(pid)
        for p in [proc, *proc.children(recursive=True)]:
            # Record only device IDs for our own live worker tree.
            try:
                value = p.environ().get("CUDA_VISIBLE_DEVICES", "")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            observed = [v.removeprefix("GPU-") for v in value.split(",")]
            if observed and all(v in devices for v in observed):
                mapped[str(p.pid)] = observed
    return mapped


def child(args, out, layout):
    import torch

    original = native.bench.timed_request
    launched = []

    async def mark(zero):
        await asyncio.sleep(max(0., zero + DELAY_S - monotonic()))
        devices = registered_processes(out, layout)
        before = monotonic()
        torch.cuda.nvtx.range_push(MARKER)
        try:
            await asyncio.sleep(max(0., zero + DELAY_S + WINDOW_S - monotonic()))
        finally:
            torch.cuda.nvtx.range_pop()
        write(out / "tp_window.json", dict(process_devices=devices,start=before,end=monotonic(),
                                           planned_start=zero+DELAY_S,planned_span=WINDOW_S))

    async def request(session, model, row, ordinal, scheduled, agg, prefill, decode, tag):
        if ordinal == 0 and not tag.endswith("-warm") and not launched:
            launched.append(asyncio.create_task(mark(scheduled)))
        result = await original(session,model,row,ordinal,scheduled,agg,prefill,decode,tag)
        if ordinal == 0 and launched and launched[0].done():
            launched[0].result()
        return result

    with patch.object(native.bench,"timed_request",request), patch.object(sys,"argv",[sys.argv[0],*args]):
        serve()


def marker_rows(db):
    return [(int(a),int(b)) for a,b in db.execute(
        "SELECT n.start,n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id "
        "WHERE COALESCE(n.text,s.value)=? AND n.end>n.start",(MARKER,))]


def union_intervals(intervals):
    merged=[]
    for a,b in sorted(intervals):
        if not merged or a>merged[-1][1]:
            merged.append([a,b])
        else:
            merged[-1][1]=max(merged[-1][1],b)
    return merged


def span_union(intervals):
    return sum(b-a for a,b in union_intervals(intervals))


def overlap(a,b):
    i=j=duration=0
    while i<len(a) and j<len(b):
        x,y=a[i],b[j]
        duration+=max(0,min(x[1],y[1])-max(x[0],y[0]))
        if x[1]<y[1]:
            i+=1
        else:
            j+=1
    return duration


def rank_map(log_text, devices, observed):
    """Use a complete TP startup audit only to recover a diagnostic trace."""
    entries={(int(pid),int(rank),int(local),int(size)) for pid,size,rank,local in
             re.findall(r"\(Worker(?:_TP\d+)? pid=(\d+)\).*?world_size=(\d+) "
                        r"rank=(\d+) local_rank=(\d+)",log_text)}
    n=len(devices)
    if (len(entries)!=n or {t[1] for t in entries}!=set(range(n)) or
            len({t[0] for t in entries})!=n):
        return {}
    if any(rank!=local or size!=n or
           (str(pid) in observed and observed[str(pid)]!=devices)
           for pid,rank,local,size in entries):
        return {}
    return {(pid,rank):devices[rank] for pid,rank,_,_ in entries}


def physical(out, layout, source, *, recover_logged_ranks=False):
    db = out/"tp_capture.sqlite"
    w = read(out/"tp_window.json")
    plan=read(out/layout/"plan.json")
    worker=plan["servers"][0]
    ranks=[v.removeprefix("GPU-") for v in worker["env"]["CUDA_VISIBLE_DEVICES"].split(",")]
    log=out/layout/"agg-0.log"
    logged=(rank_map(log.read_text(errors="replace"),ranks,w["process_devices"])
            if recover_logged_ranks and len(plan["servers"])==1 and log.is_file() else {})
    actor=out/f"{layout}.shared_actor.json"
    drafter=read(actor)["uuid"].removeprefix("GPU-") if actor.exists() else None
    expected=set(ranks)|({drafter} if drafter else set())
    intervals,collectives=defaultdict(list),defaultdict(list)
    copy_intervals=defaultdict(list)
    unknown=total=0
    with sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True) as sql:
        marks = marker_rows(sql)
        if len(marks)!=1:
            raise ValueError("Capture does not contain exactly one serving window")
        lo,hi=marks[0]
        diagnostics=[text for sev,text in sql.execute("SELECT severity,text FROM DIAGNOSTIC_EVENT")
                     if sev>1 and re.search(r"dropp|lost|CUPTI.*(?:fail|error)",text,re.I)]
        names=dict(sql.execute("SELECT id,value FROM StringIds"))
        inventory={v.removeprefix("GPU-") for v, in sql.execute("SELECT uuid FROM TARGET_INFO_GPU") if v}
        if not expected<=inventory:
            raise ValueError("Registered devices do not match profiler inventory")

        def device(pid, local):
            pid=(pid or 0)>>24 & 0xffffff
            visibility=w["process_devices"].get(str(pid),[])
            if local is not None and 0<=local<len(visibility):
                return visibility[local]
            return logged.get((pid,local))

        for a,b,dev,pid,name in sql.execute(
            "SELECT start,end,deviceId,globalPid,demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE end>? AND start<?",(lo,hi)):
            total+=1
            gpu=device(pid,dev)
            if gpu not in expected:
                unknown+=1
                continue
            edge=(max(lo,a),min(hi,b))
            intervals[gpu].append(edge)
            if re.search(r"nccl|all[_ ]?reduce|all[_ ]?gather|reduce[_ ]?scatter",names.get(name,""),re.I):
                collectives[gpu].append(edge)
        tablet=sql.execute("SELECT name FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMCPY'").fetchone()
        if tablet:
            for a,b,dev,pid in sql.execute(
                "SELECT start,end,deviceId,globalPid FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                "WHERE end>? AND start<?",(lo,hi)):
                gpu=device(pid,dev)
                if gpu in expected:
                    copy_intervals[gpu].append((max(lo,a),min(hi,b)))
    span=hi-lo
    by_device=[dict(role="target" if x in ranks else "draft",uuid="GPU-"+x,
                    kernel_records=len(intervals[x]),
                    kernel_active=span_union(intervals[x])/span if intervals[x] else None,
                    identified_collective_ms=span_union(collectives[x])/1e6,
                    observed_copy_activity_ms=span_union(copy_intervals[x])/1e6 if tablet else None)
               for x in [*ranks,*([drafter] if drafter else [])]]
    target=union_intervals(edge for x in ranks for edge in intervals[x])
    draft=union_intervals(intervals[drafter]) if drafter else None
    both=overlap(target,draft) if draft is not None else None
    qualified=(not recover_logged_ranks and not diagnostics and total>0 and unknown==0
               and all(r["kernel_records"] for r in by_device)
               and .98*WINDOW_S<=(hi-lo)/1e9<=1.02*WINDOW_S
               and abs(w["start"]-w["planned_start"])<=.25
               and abs((w["end"]-w["start"])/(span/1e9)-1)<=.005)
    return dict(source=str(source),db_sha256=digest(db),physical_coverage=qualified,device_rows=by_device,
                window_s=span/1e9,kernel_records=total,unmapped_kernel_records=unknown,
                rank_log_source_sha256=digest(log) if logged else None,
                logged_rank_recovery=[dict(pid=p,device_id=r,uuid=u) for (p,r),u in sorted(logged.items())],
                diagnostics=diagnostics,both_active=both/span if both is not None else None,
                draft_idle_given_target_active=(1-both/span_union(target))
                if both is not None and target else None,
                scope="Kernel activity in a short serving window. Collective names identify a subset. "
                      "The observer has no request-associated D/V or initial feature attribution.")


def compare(first, profile, repeat):
    a,b,c=map(read,(first,profile,repeat))
    eq=[correctness(first,x,same_arrival=True) for x in (profile,repeat)]
    metrics={}
    for key in ("ttft_ms","tpot_ms","e2e_ms","request_burst_p95_ms","output_tok_s"):
        values=[r["summary"][key] for r in (a,b,c)]
        x,y,z=[v["p95"] if isinstance(v,dict) else v for v in values]
        if any(v is None or v<=0 for v in (x,y,z)):
            return dict(observer_qualified=False,reason=f"Incomplete observer metric: {key}")
        metrics[key]=dict(clean_drift=abs(z/x-1),profile_change=abs(y/((x+z)/2)-1))
    ok=all(v["qualified"] for v in eq) and all(
           v["clean_drift"]<=.05 and v["profile_change"]<=.05 for v in metrics.values())
    return dict(observer_qualified=ok,metrics=metrics,output=eq,
                sources={str(f):digest(f) for f in (first,profile,repeat)})


def main():
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False,description=__doc__)
    parser.add_argument("--tp-child",action="store_true")
    parser.add_argument("--tp-profile-help",action="help")
    opt,args=parser.parse_known_args()
    value=lambda flag: args[args.index(flag)+1]
    out=Path(value("--out"))
    layout=value("--layouts")
    if "," in layout or "," in value("--workloads"):
        parser.error("Use one TP layout and one workload per capture.")
    if opt.tp_child:
        child(args,out,layout)
        return
    log=out.with_suffix(".tp_nsys.log")
    named=out.with_suffix(".nsys-tmp")
    cmd=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
         "--cuda-graph-trace=node","--capture-range=nvtx",f"--nvtx-capture={MARKER}",
         "--capture-range-end=stop","--kill=none","--output",str(named),
         sys.executable,"-B","-m",__package__+".tp_activity","--tp-child",*args]
    with log.open("xb") as stream:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        subprocess.run(cmd,env=os.environ|{"NSYS_NVTX_PROFILER_REGISTER_ONLY":"0"},
                       stdout=stream,stderr=subprocess.STDOUT,check=True)
    report=Path(str(named)+".nsys-rep")
    report.rename(out/"tp_capture.nsys-rep")
    subprocess.run(["nsys","export","--type=sqlite","--output",str(out/"tp_capture.sqlite"),
                    str(out/"tp_capture.nsys-rep")],check=True)
    try:
        status=physical(out,layout,out/"tp_capture.nsys-rep")
    except (OSError,ValueError,sqlite3.Error) as exc:
        status=dict(physical_coverage=False,status="HOLD_MEASUREMENT",reason=str(exc))
    write(out/"tp_activity.json",status|dict(command=cmd,source_sha256=digest(Path(__file__))))


if __name__=="__main__":
    main()
