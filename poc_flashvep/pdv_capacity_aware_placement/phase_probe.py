"""Measure native closed-wave rates and fixed-residency joint load controls."""

import argparse
import asyncio
from collections import defaultdict
import gzip
import json
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
from time import monotonic, sleep, time
from uuid import uuid4

import aiohttp

from ..pdv_feedback_aware_placement import generator_probe, probe, run
from ..pdv_feedback_aware_placement.summarize import stats
from ..pd_tts_salience_workload_reduction.bench import metric_snapshot
from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import Runner
from ..pd_verification_disaggregation.verify import score
from .plans import PAIRS


ROLES = "pdv"
BATCHES = (1,4,8,16,32)
JOINT = {
    "pd_equal": (.5,.5,0.),
    "pv_equal": (.5,0.,.5),
    "dv_equal": (0.,.5,.5),
    "dv_dominant_v": (0.,.25,.75),
    "dv_dominant_d": (0.,.75,.25),
    "pv_dominant_v": (.25,0.,.75),
    "pdv_mixed": (.2,.45,.35),
}


def decks(raw, typical=False):
    low,high = "short","long"
    p = generator_probe.pools(raw["rows"],"p")
    d = generator_probe.pools(raw["rows"],"d")
    v = probe.trace_pools(raw)
    result={low:dict(p=p[low],d=d[min(d,key=int)],v=v[low]),
            high:dict(p=p[high],d=d[max(d,key=int)],v=v[high])}
    if typical:
        prompts=sorted({tuple(e["prompt"]) for r in raw["rows"] if r["status"]=="OK"
                        for e in r["generations"]},key=lambda x:(len(x),x))
        verifiers={}
        for r in raw["rows"]:
            for event in r["verifications"]:
                if "scores" in event and "inputs" in event:
                    for tokens,steps in zip(event["inputs"],event["step_counts"],strict=True):
                        verifiers.setdefault(tuple(tokens),steps)
        pool=sorted(verifiers.items(),key=lambda x:(len(x[0]),x[0]))
        start=lambda seq,half:max(0,len(seq)//2-half)
        pp,vp=start(prompts,16),start(pool,32)
        length=len(prompts[len(prompts)//2])
        chosen=min(d,key=lambda k:abs(int(k)-length))
        result["typical"]=dict(p=prompts[pp:pp+32],d=d[chosen],v=pool[vp:vp+64])
    return result


def service(records):
    if not records:
        return {}
    spans = [x["end"]-x["start"] for x in records]
    units = sum(r["work_units"] for r in records if r["status"]=="OK")
    return dict(waves=len(records), actual_success=sum(r["status"]=="OK" for r in records),
                wall_ms=stats([dt*1000 for dt in spans]),
                median_rate=median([x["work_units"]/dt for x,dt in zip(records,spans,strict=True)
                                    if x["status"]=="OK"]) if units else 0.,
                submitted_work=sum(r["nominal_units"] for r in records),
                successful_work=units, wall_rate_over_sum=units/sum(spans) if sum(spans)>0 else 0.,
                mean_input_tokens=sum(sum(x["input_lengths"]) for x in records)/
                                  sum(len(x["input_lengths"]) for x in records),
                d_tpot_ms=stats([t for r in records for t in r.get("d_tpot_ms",[])]),
                d_tbt_ms=stats([t for r in records for t in r.get("d_tbt_ms",[])]))


def window_stats(rows, t0, duration):
    bounds=[t0+duration*f for f in (.25,.50,.75,1.)]
    out=[]
    for l,r in zip(bounds,bounds[1:]):
        a=[x for x in rows if l<=x["scheduled"]<r]
        c=[x for x in rows if l<=x["end"]<r and x["status"]=="OK"]
        out.append(dict(seconds=r-l, submitted=len(a), completed=len(c), offered_work=sum(x["nominal_units"] for x in a),
                        completed_work=sum(x["work_units"] for x in c),
                        unsettled_start=sum(x["scheduled"]<l<=x["end"] for x in rows),
                        unsettled_end=sum(x["scheduled"]<r<=x["end"] for x in rows)))
    return out


async def execute(a, info, paths):
    g=next(l for l in info["lanes"] if l["role"]=="agg")
    v=next(l for l in info["lanes"] if l["role"]=="v")
    endpoint=[("agg",g["url"]),("v",v["url"])]
    rng=Random(a.seed)
    salt=uuid4().hex
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=40),
                                     connector=aiohttp.TCPConnector(limit=0)) as http:
        settings=run.parser().parse_args([f"--ready={a.root/'server/ready.json'}",
            f"--manifest={a.source}", f"--model={a.model}", f"--prm={a.prm}", f"--out={a.root/'unused'}"])
        runner=Runner(settings,[g,v],http,None)

        async def one(role, prompts, number, offered=None):
            delay=max(0,offered-monotonic()) if offered is not None else 0
            if delay:
                await asyncio.sleep(delay)
            begin=monotonic()
            inputs=[len(p) if role!="v" else len(p[0]) for p in prompts]
            units={"p":sum(inputs),"d":a.decode_tokens*len(prompts),"v":len(prompts)}[role]
            record=dict(role=role, number=number, start=begin, scheduled=offered or begin,
                        nominal_units=units, work_units=0,input_lengths=inputs,status="OK")
            try:
                if role=="p":
                    await generator_probe.batch(g["url"],http,prompts,1,f"{salt}:p:{number}")
                elif role=="v":
                    words,steps=zip(*prompts,strict=True)
                    await score(http,v,words,steps,{})
                else:
                    async def stream(idx,p):
                        body=dict(model="poc",prompt=p,max_tokens=a.decode_tokens,n=1,
                                  seed=a.seed+idx,temperature=0.,ignore_eos=True,
                                  return_token_ids=True,stream=True,
                                  stream_options={"include_usage":True},cache_salt=salt)
                        out,=await runner.emit(g,body,0,begin,f"{salt}:d:{number}:{idx}",{})
                        if len(out["token_ids"])!=a.decode_tokens:
                            raise ValueError("Decode wave did not complete its fixed token work.")
                        return out["times"]
                    timings=await asyncio.gather(*(stream(i,p) for i,p in enumerate(prompts)),
                                                 return_exceptions=True)
                    if any(isinstance(x,BaseException) for x in timings):
                        raise ValueError("An emission in the decode wave did not complete.")
                    record["d_tpot_ms"]=[(x[-1]-x[0])/(len(x)-1) for x in timings if len(x)>1]
                    record["d_tbt_ms"]=[b-a for x in timings for a,b in zip(x,x[1:]) if b>a]
                record["work_units"]=units
            except (ValueError, RuntimeError, TimeoutError, aiohttp.ClientError) as error:
                record.update(status="ERR",error=type(error).__name__)
            record["end"]=monotonic()
            return record

        n=0
        for shape in paths.values():
            for start in range(0,len(shape["d"]),16):
                await generator_probe.batch(g["url"],http,shape["d"][start:start+16],1,salt)
            for role in ROLES:
                for batch in (4,16,32):
                    await one(role, sample(rng,shape[role],batch), n)
                    n+=1
        design=[(b,r,k) for b in paths for r in ROLES for k in BATCHES for _ in range(a.repeats)]
        rng.shuffle(design)
        raw=defaultdict(list)
        clean_before=await metric_snapshot(http,endpoint)
        for bucket,role,batch in design:
            raw[bucket,role,batch].append(await one(role,sample(rng,paths[bucket][role],batch),n))
            n+=1
        clean_after=await metric_snapshot(http,endpoint)
        isolated=[dict(bucket=b,role=r,submitted_batch=k,summary=service(rows), raw=rows)
                  for (b,r,k),rows in sorted(raw.items())]

        envelopes=[]
        capacity={r:1/median(x["end"]-x["start"] for x in raw[a.mix_bucket,r,a.joint_batch]
                             if x["status"]=="OK") for r in ROLES
                  if any(x["status"]=="OK" for x in raw[a.mix_bucket,r,a.joint_batch])}
        if len(capacity)!=3:
            return dict(isolated=isolated,envelopes=envelopes,capacity_input_waves_per_s=capacity,
                        clean_before=clean_before,clean_after=clean_after,warning="An isolated role did not qualify.")
        axes={**JOINT, **{r:tuple(float(x==r) for x in ROLES) for r in ROLES}}
        mixes=[(name,mult) for name in axes for mult in ((.95,1.30) if len(name)>1 else (.95,))]
        rng.shuffle(mixes)
        for name,mult in mixes:
            q={r:g*mult*capacity[r] for r,g in zip(ROLES,axes[name],strict=True) if g}
            schedule=[]
            for role,rate in q.items():
                at=0.
                while at<a.mix_seconds:
                    schedule.append((at,role,sample(rng,paths[a.mix_bucket][role],a.joint_batch),n))
                    at+=rng.expovariate(rate)
                    n+=1
            before=await metric_snapshot(http,endpoint)
            start=monotonic()+.25
            rows=await asyncio.gather(*(one(r,x,seq,start+dt) for dt,r,x,seq in schedule))
            after=await metric_snapshot(http,endpoint)
            envelopes.append(dict(mix=name,shape_bucket=a.mix_bucket,joint_batch=a.joint_batch,
                                  coefficient=mult,rate_waves_s=q,
                                  role_share=dict(zip(ROLES,axes[name],strict=True)),
                                  started=start,offered_seconds=a.mix_seconds,
                                  stats={r:window_stats([x for x in rows if x["role"]==r],start,a.mix_seconds)
                                         for r in q},
                                  work={r:service([x for x in rows if x["role"]==r]) for r in q},
                                  rows=rows,metrics_before=before,metrics_after=after))
    return dict(isolated=isolated,envelopes=envelopes,capacity_input_waves_per_s=capacity,
                clean_before=clean_before,clean_after=clean_after)


def sample(rng, rows, n):
    return rng.sample(rows,n) if len(rows)>=n else rng.choices(rows,k=n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","model","prm","source"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--pair",choices=("m1","m3"),required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--mix-seconds",type=int,default=24)
    p.add_argument("--joint-batch",type=int,choices=BATCHES,default=8)
    p.add_argument("--mix-bucket",choices=("long","typical"),default="long")
    p.add_argument("--decode-tokens",type=int,default=32)
    p.add_argument("--seed",type=int,default=912603)
    a=p.parse_args()
    if a.repeats<3 or a.mix_seconds<12 or a.decode_tokens<2:
        p.error("Use a non-trivial wave count and observation horizon.")
    input_pools=decks(probe.load(a.source),typical=a.mix_bucket=="typical")
    a.root.mkdir(parents=True,exist_ok=False)
    server=a.root/"server"
    command=[sys.executable,"-B","-m",run.__package__+".launch","--out",str(server),
             "--gpus",str(a.gpu),"--layout","pdv","--model",str(a.model),"--prm",str(a.prm),
             "--port",str(a.port),*PAIRS[a.pair].worker_args()]
    start=time()
    with (a.root/"controller.log").open("xb") as f:
        native=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
    try:
        ready=server/"ready.json"
        stop=monotonic()+450
        while not ready.is_file() and native.poll() is None and monotonic()<stop:
            sleep(.5)
        if not ready.is_file():
            raise RuntimeError("Fixed-residency native server did not start.")
        info=json.loads(ready.read_text())
        metrics=asyncio.run(execute(a,info,input_pools))
        metrics.update(evidence="MEASURED_MICROBENCHMARK",pair=a.pair,gpu=a.gpu,ready_sha256=sha(ready),
                       source_sha256=sha(a.source),source=str(a.source),seed=a.seed,
                       units={"p":"cold input tokens including a one-token output forward",
                              "d":"hot-prefix client-delivered tokens","v":"completed scored candidates"},
                       limits="Open-loop matched HTTP wave controls, not live reasoning. Measured work/second "
                              "includes queuing and host overhead. Closed-wave size is not native GPU batch size.")
        with gzip.open(a.root/"joint_capacity.json.gz","xt") as f:
            json.dump(metrics,f,separators=(",",":"),allow_nan=False)
    finally:
        if native.poll() is None:
            native.terminate()
        status=native.wait(timeout=60)
        probe.write(a.root/"receipt.json",dict(native_exit=status,started_epoch=start,ended_epoch=time(),command=command))


if __name__=="__main__":
    main()
