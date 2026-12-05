"""Native one-GPU cold prefill and hot-prefix decode controls without NIXL."""
import argparse
import asyncio
import json
from pathlib import Path
from random import Random
import sqlite3
from statistics import mean
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

import aiohttp

from ..pd_tts_salience_workload_reduction.bench import metric_snapshot
from ..pd_tts_salience_workload_reduction.profile_b import length, union
from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import qstats
from .probe import invoke, load, write
from .summarize import metrics_delta, native_sum


def pools(rows, phase):
    prompts=sorted({tuple(e["prompt"]) for r in rows if r["status"]=="OK" for e in r["generations"]},
                   key=lambda p:(len(p),p))
    if phase=="p":
        if len(prompts)<64:
            raise ValueError("Require 64 distinct actual prompts.")
        return {"short":prompts[:32],"long":prompts[-32:]}
    out={}
    for target in (129,513):
        unique=sorted({x[:target] for x in prompts if len(x)>=target})
        if len(unique)>=16:
            # Prefer distinct blocks to reduce sharing across members of a batch.
            by_block={p[:target-1]:p for p in unique}
            if len(by_block)>=16:
                out[str(target)]=list(by_block.values())[:32]
    if not out:
        raise ValueError("No suitable distinct page-aligned prefixes in the source.")
    return out


async def batch(url, http, prompts, output, salt):
    payload=dict(model="poc",prompt=prompts,max_tokens=output,temperature=.6,top_p=.95,top_k=20,
                 ignore_eos=True,seed=519040,cache_salt=salt)
    start=monotonic()
    async with http.post(url+"/v1/completions",json=payload) as r:
        r.raise_for_status()
        result=await r.json()
    stop=monotonic()
    if result["usage"]["completion_tokens"]!=output*len(prompts):
        raise ValueError("Probe output did not match the fixed forward budget.")
    return start,stop


async def run(lane, phase, shapes, repeats, runs):
    url=lane["url"]
    rng=Random(416212)
    jobs=[(bucket,n,rng.sample(rows,n)) for bucket,rows in shapes.items() for n in (4,16)
          for _ in range(repeats)]
    rng.shuffle(jobs)
    tag=uuid4().hex
    output=1 if phase=="p" else 32
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=35)) as http:
        if phase=="d":
            for prompts in shapes.values():
                for i in range(0,len(prompts),16):
                    await batch(url,http,prompts[i:i+16],1,tag)
        for i,(bucket,n,prompts) in enumerate(jobs[:16]):
            await batch(url,http,prompts,output,f"{tag}-warm-{i}" if phase=="p" else tag)
        for label in ("clean1","profile","clean2"):
            before=await metric_snapshot(http,[("agg",url)])
            mark=dict(label=label, samples=[], before=before)
            runs.append(mark)
            if label=="profile":
                mark["epoch_offset"]=await invoke(url,"start_profile",http)
            try:
                for i,(bucket,n,prompts) in enumerate(jobs):
                    start,stop=await batch(url,http,prompts,output,f"{tag}-{label}-{i}" if phase=="p" else tag)
                    mark["samples"].append(dict(bucket=bucket,batch=n,start=start,stop=stop,
                                                prompt_lengths=list(map(len,prompts))))
            finally:
                if label=="profile":
                    await invoke(url,"stop_profile",http)
            mark["after"]=await metric_snapshot(http,[("agg",url)])


def analyze(db,ready,runs,phase):
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True) as con:
        epoch=con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
        workers={x["pid"] for x in ready["active_gpu_processes"]}
        ids={g for g,pid in con.execute("SELECT globalPid,pid FROM PROCESSES") if pid in workers}
        intervals=[(x,y) for x,y,pid in con.execute(
            "SELECT start,end,globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start") if pid in ids]
    if not intervals:
        raise ValueError("No exported GPU kernel interval for the identified Native worker.")
    profile=next(r for r in runs if r["label"]=="profile")
    place=lambda t:round((t+profile["epoch_offset"])*1e9)-epoch
    groups=[]
    def times(samples):
        return qstats([(x["stop"]-x["start"])*1e3 for x in samples])
    for bucket,n in sorted({(x["bucket"],x["batch"]) for x in profile["samples"]}):
        is_cell=lambda x:x["bucket"]==bucket and x["batch"]==n
        samples=[x for x in profile["samples"] if is_cell(x)]
        clean=[[x for x in r["samples"] if is_cell(x)] for r in runs if r["label"]!="profile"]
        before,after=map(times,clean)
        p=times(samples)
        delta={k:p[k]/((before[k]+after[k])*.5)-1 for k in ("p50","p95")}
        drift={k:after[k]/before[k]-1 for k in ("p50","p95")}
        actual=[length(union(intervals,place(s["start"]),place(s["stop"])))/1e6 for s in samples]
        groups.append(dict(bucket=bucket,batch=n,samples=len(samples),profile_http_ms=p,
                           clean_http_ms=[before,after],relative_profile_deltas=delta,clean_drift=drift,
                           kernel_union_ms=qstats(actual),
                           qualified=all(abs(x)<=.05 for x in (*delta.values(),*drift.values())),
                           mean_input_tokens=mean(k for s in samples for k in s["prompt_lengths"])))
    counters=[dict(part=r["label"],counters=metrics_delta(dict(
        metrics_before=r["before"],metrics_after=r["after"]))) for r in runs]
    fractions=[]
    for r in counters:
        q=native_sum(r["counters"],"vllm:prefix_cache_queries_total")
        hits=native_sum(r["counters"],"vllm:prefix_cache_hits_total")
        r.update(prefix_queried_tokens=q,prefix_hit_tokens=hits,fraction=hits/q if q else None)
        fractions.append(r["fraction"])
    cold_apc_disabled=phase=="p" and all("--no-enable-prefix-caching" in lane["cmd"] for lane in ready["lanes"])
    if cold_apc_disabled:
        permitted=all(r["prefix_hit_tokens"]==0. for r in counters)
    else:
        permitted=all(x is not None and (x<=.01 if phase=="p" else x>=.95) for x in fractions)
    for group in groups:
        group["qualified"] &= permitted
    return dict(evidence="MEASURED_MICROBENCHMARK",phase=phase,groups=groups,engine_counters=counters,
                verified_prefix_regime=permitted,cold_apc_disabled=cold_apc_disabled,
                limitation="P includes a first-token forward. D uses an aligned hot prefix and 32 output "
                           "tokens with residual prompt work. No NIXL and no live search. "
                           "Only qualified cells support a physical latency comparison.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","model","prm","source"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--phase",choices=("p","d"),required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--repeats",type=int,default=24)
    p.add_argument("--disable-apc",action="store_true",help="Use explicit cold prefill with APC disabled.")
    a=p.parse_args()
    if a.phase=="d" and a.disable_apc:
        p.error("The hot-prefix decode control requires APC.")
    shapes=pools(load(a.source)["rows"],a.phase)
    a.root.mkdir(parents=True,exist_ok=False)
    server=a.root/"server"
    cmd=[sys.executable,"-B","-m",__package__+".launch","--out",str(server),"--gpus",str(a.gpu),
         "--layout","pd","--model",str(a.model),"--prm",str(a.prm),"--port",str(a.port),
         "--profile-role","agg",*(["--no-gen-apc"] if a.disable_apc else [])]
    runs=[]
    with (a.root/"controller.log").open("xb") as log:
        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
    try:
        ready=server/"ready.json"
        deadline=monotonic()+450
        while not ready.is_file():
            if child.poll() is not None or monotonic()>deadline:
                raise RuntimeError("Native generator failed to start.")
            sleep(.5)
        receipt=json.loads(ready.read_text())
        asyncio.run(run(receipt["lanes"][0],a.phase,shapes,a.repeats,runs))
    finally:
        if child.poll() is None:
            child.terminate()
        status=child.wait(timeout=60)
        write(a.root/"commands.json",dict(command=cmd,phase=a.phase,source=str(a.source),
                                          source_sha256=sha(a.source),exit_code=status,runs=runs))
    report,=server.glob("*.nsys-rep")
    db=a.root/"capture.sqlite"
    subprocess.run(["nsys","export","--type","sqlite","--output",str(db),str(report)],check=True)
    write(a.root/"physical.json",analyze(db,receipt,runs,a.phase))


if __name__=="__main__":
    main()
