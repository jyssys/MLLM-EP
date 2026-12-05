"""Run the existing Native ThinkPRM phase probe on the two Dense source traces."""

import argparse
import asyncio
import gzip
import json
from pathlib import Path
import signal
import sqlite3
from statistics import mean
import subprocess
import sys
from time import monotonic, sleep, time

import aiohttp

from ..pd_tts_salience_workload_reduction.profile_b import length, union
from ..pd_tts_salience_workload_reduction.serve import sha, write
from ..pdv_feedback_aware_placement import probe, summarize, think_phase_probe


async def physical_brackets(a, config):
    options=think_phase_probe.parser().parse_args([
        "--ready",str(a.root/"server/ready.json"),"--manifest",str(a.source[0]),"--out",str(a.root/"unused"),
        "--model",str(a.model),"--prm",str(a.prm),"--request-timeout","240",
    ])
    options.reverse_order=False
    shapes=think_phase_probe.shapes(probe.load(a.source[0]),a.profile_cap)
    if len(shapes)<9:
        raise ValueError("Need nine real critique and verdict pairs before profiling.")
    lane=config["lanes"][0]
    brackets=[]
    async with aiohttp.ClientSession() as h:
        async def profiler(action):
            async with h.post(lane["url"]+f"/{action}_profile",timeout=180) as reply:
                reply.raise_for_status()
                await reply.read()
            return time()-monotonic()

        for label in ("clean1","profile","clean2"):
            utc=await profiler("start") if label=="profile" else None
            try:
                cases=await think_phase_probe.probe(options,lane,shapes)
                part=dict(label=label,utc_offset=utc,cases=cases)
                brackets.append(part)
                # Preserve completed work even if Nsight export blocks the stop RPC.
                with gzip.open(a.root/f"think_{label}_bracket.json.gz","xt") as f:
                    json.dump(part,f,separators=(",",":"),allow_nan=False)
            finally:
                if label=="profile":
                    await profiler("stop")
    return brackets


def physical_summary(a, config, brackets):
    report,=(a.root/"server").glob("*.nsys-rep")
    database=a.root/"capture.sqlite"
    subprocess.run(["nsys","export","--type","sqlite","--output",str(database),str(report)],
                   check=True,timeout=180)
    with sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True) as db:
        epoch=db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
        workers={x["pid"] for x in config["active_gpu_processes"]}
        gids={i for i,p in db.execute("SELECT globalPid,pid FROM PROCESSES") if p in workers}
        spans=[(x,y) for x,y,p in db.execute("SELECT start,end,globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL") if p in gids]
    if not spans:
        raise ValueError("No recorded kernel interval belongs to the declared native verifier.")
    measured=brackets[1]
    to_gpu=lambda t:round((t+measured["utc_offset"])*1e9)-epoch
    groups=[]
    for first,during,last in zip(*(r["cases"] for r in brackets),strict=True):
        width=during["submitted_width"]
        def clocks(case):
            return summarize.stats([(r["rpc_ready_s"]-r["arrival"])*1e3 for r in case["samples"]])
        b,p,c=map(clocks,(first,during,last))
        change={q:p[q]/mean((b[q],c[q]))-1 for q in ("p50","p95")}
        drift={q:c[q]/b[q]-1 for q in change}
        sample=during["samples"]
        gpu=[]
        for i in range(0,len(sample),width):
            wave=sample[i:i+width]
            lo=to_gpu(min(x["arrival"] for x in wave));hi=to_gpu(max(x["rpc_ready_s"] for x in wave))
            gpu.append(length(union(spans,lo,hi))/1e6)
        groups.append(dict(phase=during["phase"],submitted_width=width,candidates=len(sample),waves=len(gpu),
                           observer=change,clean_drift=drift,qualified=all(abs(x)<=.05 for x in (*change.values(),*drift.values())),
                           kernel_union_ms_per_wave=summarize.stats(gpu),client_latency_ms=[b,p,c]))
    write(a.root/"think_kernel_probe.json",dict(evidence="ISOLATED_NATIVE_FIXED_LENGTH_MICROBENCHMARK",
          source_sha256=sha(a.source[0]),db_sha256=sha(database),groups=groups,critique_cap=a.profile_cap,
          limitation="Kernel union within each submitted wave. Do not infer a joint P/D/V share, a native batch size, "
                     "or actual quality from forced critique lengths."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","model","prm"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpu",required=True,type=int)
    p.add_argument("--port",required=True,type=int)
    p.add_argument("--source",type=Path,required=True,action="append")
    p.add_argument("--kernel-profile",action="store_true")
    p.add_argument("--profile-cap",type=int,choices=(256,512,1024),default=1024)
    a=p.parse_args()
    if a.kernel_profile and len(a.source)!=1:
        p.error("Instrument one frozen source per capture.")
    a.root.mkdir(parents=True,exist_ok=False)
    server=a.root/"server"
    ready=server/"ready.json"
    base=[sys.executable,"-B","-m"]
    package=think_phase_probe.__package__
    command=[*base,package+".launch","--out",str(server),"--gpus",str(a.gpu),"--port",str(a.port),
             "--layout","v","--verifier","think","--model",str(a.model),"--prm",str(a.prm),
             "--v-context","8192","--v-batch","8192","--v-kv","12","--v-seqs","32"]
    if a.kernel_profile:
        command += ["--profile-role","v"]
    receipt=dict(command=command,started_epoch=time(),probes=[])

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    with (a.root/"controller.log").open("xb") as f:
        child=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
    try:
        deadline=monotonic()+420
        while not ready.is_file() and child.poll() is None and monotonic()<deadline:
            sleep(.5)
        if not ready.is_file():
            raise RuntimeError("Isolated Native ThinkPRM worker failed to start.")
        if a.kernel_profile:
            config=json.loads(ready.read_text())
            brackets=asyncio.run(physical_brackets(a,config))
            with gzip.open(a.root/"think_kernel_brackets.json.gz","xt") as f:
                json.dump(brackets,f,separators=(",",":"),allow_nan=False)
        for i,source in enumerate(() if a.kernel_profile else a.source,1):
            tag=f"source_{i}"
            cmd=[*base,package+".think_phase_probe","--ready",str(ready),"--manifest",str(source),
                 "--model",str(a.model),"--prm",str(a.prm),"--source",str(source),
                 "--out",str(a.root/(tag+".json.gz")),"--cap","1024","--request-timeout","240",
                 *(["--reverse-order"] if i%2==0 else [])]
            with (a.root/(tag+".log")).open("xb") as f:
                status=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
            receipt["probes"].append(dict(command=cmd,exit_status=status,source_sha256=sha(source)))
            print(tag,status,flush=True)
    finally:
        if child.poll() is None:
            child.terminate()
        receipt.update(ended_epoch=time(),worker_status=child.wait(timeout=60))
        write(a.root/"receipt.json",receipt)
    if a.kernel_profile:
        physical_summary(a,config,brackets)


if __name__=="__main__":
    main()
