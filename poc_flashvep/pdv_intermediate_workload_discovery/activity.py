"""Measure kernel union time with a Native clean/profile/clean qualification."""

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import re
from statistics import mean
from struct import iter_unpack
import subprocess
import sys
from time import monotonic,sleep,time

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_dense_motivation.collect import extract


def union(xs):
    clock=0
    last=0
    for a,b in sorted(xs):
        clock+=max(0,b-max(a,last))
        last=max(b,last)
    return clock


def read(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def meta(path):
    rows=[]
    for x in path.read_text().splitlines():
        k,ret,clk,before,after,ts,count,dropped,bad=x.split(",")
        rows.append(dict(event=k,result=int(ret),clock_result=int(clk),lo=int(before),hi=int(after),
                         t=int(ts),count=int(count),dropped=int(dropped),invalid=int(bad)))
    return rows


FILE=re.compile(r"([a-z]+)\.gpu([0-7])\.pid([0-9]+)\.kernels")


def capture(root,raw,ready):
    zero=raw["zero"]
    final=max(r["done"] for r in raw["rows"])
    first,last=round(zero*1e9),round(final*1e9)
    horizon=(last-first)/1e9
    expected={int(p["pid"]):p["uuid"] for p in ready["active_gpu_processes"]}
    device_owner={g:u for worker in ready["lanes"] for g,u in zip(worker["gpu"],worker["uuids"],strict=True)}
    timing=defaultdict(list)
    streams=[]
    problems=[]
    for path in sorted(root.glob("*.kernels")):
        if not path.stat().st_size:
            continue
        found=FILE.fullmatch(path.name)
        if not found:
            problems.append(path.name+": bad file ID")
            continue
        role,gpu,pid=found[1],int(found[2]),int(found[3])
        if expected.get(pid)!=device_owner.get(gpu) or gpu not in device_owner:
            problems.append(path.name+": PID not in ready worker receipt")
            continue
        notes=meta(path.with_suffix(".meta"))
        period=[x for x in notes if x["event"] in ("enabled","disabled")]
        if [x["event"] for x in period]!=["enabled","disabled"] or any(
                x["result"] or x["clock_result"] or x["invalid"] or x["dropped"] for x in period):
            problems.append(path.name+": invalid or incomplete capture metadata")
            continue
        if period[0]["hi"]>first or period[-1]["lo"]<last:
            problems.append(path.name+": capture does not span the measured arrival and drain")
        offsets=[(v["hi"]+v["lo"])//2-v["t"] for v in period]
        if abs(offsets[0]-offsets[1])>1e6:
            problems.append(path.name+": clock correlation drift above 1 ms")
        offset=round(mean(offsets))
        count=0
        graph=0
        for a,b,_device,_ctx,_stream,graphid in iter_unpack("<QQIIII",path.read_bytes()):
            lo,hi=max(first,a+offset),min(last,b+offset)
            if lo<hi:
                timing[role,gpu].append((lo,hi))
                count+=1
                graph+=bool(graphid)
        streams.append(dict(path=path.name,sha256=sha(path),gpu=gpu,pid=pid,role=role,kernels=count,
                            cuda_graph_kernels=graph,clock_start_end_offset_ns=offsets,metadata=notes))
    by=defaultdict(float)
    device=defaultdict(list)
    for (role,g),events in timing.items():
        by[role]+=union(events)/1e9
        device[g].extend(events)
    occupancy={g:union(its)/1e9 for g,its in device.items()}
    every={g for lane in ready["lanes"] for g in lane["gpu"]}
    exclusive=all(sum(g in lane["gpu"] for lane in ready["lanes"])==1 for g in every)
    if every!=set(occupancy):
        problems.append("An expected Native GPU has no observable kernel execution.")
    denominator=sum(occupancy.values())
    return dict(scope="CUPTI_KERNEL_INTERVAL_UNION_BY_PHYSICAL_GPU",gpu_seconds=dict(occupancy),
        gpu_busy_fraction={g:t/horizon for g,t in occupancy.items()},role_seconds=dict(by),start_s=zero,end_s=final,
        streams=streams,overlap_role_seconds=sum(by.values())-denominator,
        captured_v_share=by.get("v",0.)/denominator if denominator and exclusive else None,
        observational_problems=problems,physical_share_unambiguous=exclusive,
        note="Kernel-active intervals, not occupancy or instruction throughput. Does not include DMA-only "
             "time or attribute overlap in a colocated device. Aggregate PD does not separate P and D.")


def qualify(stats):
    a,b,c=stats
    terms=("final_p50","final_p95","duration")
    tests={}
    for k in terms:
        center=(a[k]+c[k])/2
        tests[k]=dict(profile_ratio=b[k]/center,clean_drift=c[k]/a[k]-1)
    ok=all(abs(v["profile_ratio"]-1)<=.05 and abs(v["clean_drift"])<=.05 for v in tests.values())
    preserved=(len({x["verified"] for x in stats})==1 and len({x["completed"] for x in stats})==1 and
               max(x["accuracy"] for x in stats)-min(x["accuracy"] for x in stats)<=.03)
    valid=all(x["warm_qualified"] for x in stats)
    return dict(qualified=ok and preserved and valid,ratios=tests,preserved=preserved,warm_and_jit=valid)


def observation(path,root):
    a=extract(path,root)
    return dict(final_p50=a["final_ms"]["p50"],final_p95=a["final_ms"]["p95"],duration=a["duration_s"],
                  completed=a["complete"],verified=a["verified"],accuracy=a["accuracy"],
                  warm_qualified=a["warm"]["qualified"] and a["warm"]["shape_jit_qualified"],
                  source=str(path),sha256=sha(path))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("out","model","prm","library","manifest","warm"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--layout",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--kind",choices=("prm","think"),default="prm")
    p.add_argument("--think-mode",choices=("natural","concise"),default="natural")
    p.add_argument("--budget",type=int,default=1024)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--qps",type=float,default=2.)
    p.add_argument("--search",choices=("beam","bon"),default="beam")
    p.add_argument("--width",type=int,default=4)
    p.add_argument("--interval",type=int,default=1)
    a=p.parse_args()
    cap=a.out/"capture"
    cap.mkdir(parents=True,exist_ok=False)
    root=a.out/"native"
    check=root/"server/ready.json"
    root.mkdir()
    context=8192 if a.kind=="think" else 4096
    if a.kind=="think":
        # Match the Native layout and the realistic TTS control, not the
        # shorter settings of the earlier Scoring-PRM device probe.
        engine=["--gen-kv","8","--v-kv","12","--gen-seqs","40",
                "--v-seqs","40","--v-batch",str(context)]
        policy=["--max-tokens","1536","--step-tokens","512","--rounds","8",
                "--request-timeout","420","--think-mode",a.think_mode,"--v-max-tokens",str(a.budget)]
    else:
        engine=["--gen-kv","16","--v-kv","8"]
        policy=[]
    cmd=[sys.executable,"-B","-m",__package__+".activity_launch","--gpus",a.gpus,"--layout",a.layout,
         "--out",str(check.parent),"--model",str(a.model),"--prm",str(a.prm),"--port",str(a.port),
         "--verifier",a.kind,"--v-context",str(context),"--jit-monitor-verbose",*engine]
    env=dict(os.environ,PDVI_ACTIVITY_ROOT=str(cap),PDVI_ACTIVITY_LIBRARY=str(a.library))
    begin=time()
    with (root/"server_launch.log").open("xb") as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        try:
            timeout=monotonic()+450
            while not check.is_file() and monotonic()<timeout and child.poll() is None:
                sleep(.5)
            if not check.is_file():
                raise RuntimeError("Observed Native deployment never became ready.")
            stats=[]
            cmds=[]
            for arm in ("clean_first","profile","clean_last"):
                switch=cap/"enabled"
                if arm=="profile":
                    switch.touch(exist_ok=False)
                    sleep(.20)
                out=root/(arm+".json.gz")
                run=[sys.executable,"-B","-m",__package__+".run","--ready",str(check),
                     "--model",str(a.model),"--prm",str(a.prm),"--manifest",str(a.manifest),
                     "--warm-manifest",str(a.warm),"--out",str(out),"--count",str(a.n),
                     "--warm","48","--warm-wave","8","--warm-open-loop","--arrival-kind","constant",
                     "--arrival-seed","785819","--qps",str(a.qps),"--algorithm",a.search,
                     "--width",str(a.width),"--verify-every",str(a.interval),"--verifier",a.kind,
                     "--v-context",str(context),"--semantic-steps","--sticky",*policy]
                if a.kind=="prm" and "pd" in a.layout.split(","):
                    run.append("--append-local")
                cmds.append(run)
                with (root/(arm+".log")).open("xb") as log:
                    try:
                        subprocess.run(run,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
                    finally:
                        if arm=="profile" and switch.is_file():
                            switch.unlink()
                            sleep(.30)
                stats.append(observation(out,a.out))
            ranges=capture(cap,read(root/"profile.json.gz"),json.loads(check.read_text()))
            test=qualify(stats)
            accepted=test["qualified"] and not ranges["observational_problems"]
            physical=accepted and ranges["physical_share_unambiguous"]
            evidence=("QUALIFIED_DEVICE_KERNEL_INTERVALS" if physical else
                    ("QUALIFIED_DEVICE_OCCUPANCY_ONLY" if accepted else "DIAGNOSTIC_DEVICE_KERNEL_INTERVALS"))
            save(a.out/"result.json",dict(observer_qualification=test,arms=stats,activity=ranges,
                 evidence=evidence,
                 qualified_v_service_share=ranges["captured_v_share"] if physical else None,
                 reserved_began_epoch=begin,ended_epoch=time(),worker_command=cmd,client_commands=cmds))
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=60)


if __name__=="__main__":
    main()
