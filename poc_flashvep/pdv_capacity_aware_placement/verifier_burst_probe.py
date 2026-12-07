"""Replay fixed Native scoring groups at the same mean rate with different release timing."""

import argparse
import asyncio
from datetime import datetime
import gzip
import json
import math
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic, sleep, time

import aiohttp

from ..pd_verification_disaggregation.run import Runner
from ..pd_verification_disaggregation.verify import score
from ..pd_tts_salience_workload_reduction.bench import metric_snapshot
from ..pdv_dense_motivation.collect import jit_records
from ..pdv_feedback_aware_placement import generator_probe, probe, run
from ..pdv_feedback_aware_placement.summarize import stats
from .optimizer import save, sha
from .plans import PAIRS


RATES = (80,120)
WIDTH = 8
HORIZON = 30
BURST_PERIOD = .50
DECODE_RATE = 8
DECODE_TOKENS = 64


def release(i, count, burst):
    regular=i*HORIZON/count
    return math.floor(regular/BURST_PERIOD)*BURST_PERIOD if burst else regular


def corpus(raw):
    unique={}
    for row in raw["rows"]:
        for group in row["verifications"]:
            if "scores" in group and "inputs" in group:
                for tokens,n in zip(group["inputs"],group["step_counts"],strict=True):
                    unique.setdefault(tuple(tokens),n)
    items=sorted(unique.items(),key=lambda x:(len(x[0]),x[0]))
    if len(items)<64:
        raise ValueError("At least 64 distinct actual verification inputs are required.")
    midpoint=len(items)//2
    return items[midpoint-32:midpoint+32]


async def play(ready,deck,a,decode_prompts):
    lane=next(x for x in ready["lanes"] if x["role"]=="v")
    endpoint=[("v",lane["url"])]
    g=next(x for x in ready["lanes"] if x["role"]=="agg")
    if a.decode_control:
        endpoint.append(("agg",g["url"]))
    rng=Random(a.seed)
    records=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=40),
                                     connector=aiohttp.TCPConnector(limit=0,force_close=a.force_close_http)) as http:
        async def issue(index, group, start):
            await asyncio.sleep(max(0.,start-monotonic()))
            note=dict(index=index, scheduled=start)
            x,c=zip(*group,strict=True)
            try:
                scores=await score(http,lane,x,c,note)
                note.update(ok=True,scores=scores)
            except (ValueError,RuntimeError,TimeoutError,aiohttp.ClientError) as e:
                note.update(ok=False,reason=type(e).__name__)
            note["done"]=monotonic()
            return note

        settings=run.parser().parse_args([f"--ready={a.root/'server/ready.json'}",
            f"--manifest={a.source}",f"--model={a.model}",f"--prm={a.prm}",f"--out={a.root/'unused'}"])
        runner=Runner(settings,[g,lane],http,None)
        salt=f"pdv-burst-control-{a.seed}"

        async def decode(index,prompt,start,tag):
            await asyncio.sleep(max(0.,start-monotonic()))
            begin=monotonic()
            body=dict(model="poc",prompt=prompt,max_tokens=DECODE_TOKENS,n=1,
                      seed=a.seed+index,temperature=0.,ignore_eos=True,return_token_ids=True,
                      stream=True,stream_options={"include_usage":True},cache_salt=salt)
            try:
                item,=await runner.emit(g,body,0,begin,f"{tag}-{index}",{})
                count=len(item["token_ids"])
                timings=item["times"]
                return dict(index=index,scheduled=start,submit=begin,done=monotonic(),tokens=count,
                            ok=count==DECODE_TOKENS,times=timings)
            except (ValueError,RuntimeError,TimeoutError,aiohttp.ClientError) as e:
                return dict(index=index,scheduled=start,submit=begin,done=monotonic(),tokens=0,
                            ok=False,error=type(e).__name__,times=[])

        warm_start=monotonic()+.05
        warmed=await asyncio.gather(*(issue(i,rng.sample(deck,WIDTH),warm_start+i*.09) for i in range(16)))
        if not all(r["ok"] for r in warmed):
            raise RuntimeError("The Native scorer did not finish representative warm waves.")
        if a.decode_control:
            for i in range(0,len(decode_prompts),16):
                await generator_probe.batch(g["url"],http,decode_prompts[i:i+16],1,salt)
            warm_start=monotonic()+.05
            warm_d=await asyncio.gather(*(decode(i,decode_prompts[i],warm_start+i/DECODE_RATE,"warm")
                                           for i in range(32)))
            if not all(r["ok"] for r in warm_d):
                raise RuntimeError("The Native generator did not finish representative warm waves.")
        for rate in ((a.score_rate,) if a.decode_control else RATES):
            count=rate*HORIZON//WIDTH
            groups=[rng.sample(deck,WIDTH) for _ in range(count)]
            arm_order=(False,True,True,False) if rate==RATES[0] else (True,False,False,True)
            modes=[(b,False) for b in arm_order]
            if a.decode_control:
                half=[(False,False),(False,True),(True,True),(True,False)]
                modes=half+half[::-1]
            by_rate=[]
            for trial,(burst,active_d) in enumerate(modes,1):
                before=await metric_snapshot(http,endpoint)
                epoch=time()+.25
                start=monotonic()+.25
                v_future=asyncio.gather(*(issue(i,g,start+release(i,count,burst)) for i,g in enumerate(groups)))
                ds=[]
                if active_d:
                    d_future=asyncio.gather(*(decode(i,decode_prompts[i%len(decode_prompts)],
                                                     start+i/DECODE_RATE,f"trial{trial}")
                                              for i in range(DECODE_RATE*HORIZON)))
                    rows,ds=await asyncio.gather(v_future,d_future)
                else:
                    rows=await v_future
                after=await metric_snapshot(http,endpoint)
                last_done=max(x["done"] for x in rows+ds)
                await asyncio.sleep(max(0.,start+HORIZON-monotonic()))
                valid=[x for x in rows if x["ok"]]
                good_d=[x for x in ds if x["ok"]]
                gaps=[t1-t0 for x in good_d for t0,t1 in zip(x["times"],x["times"][1:]) if t1>t0]
                tags=dict(rate_candidates_s=rate,groups=count,width=WIDTH,mode="burst" if burst else "even",
                          decode_active=active_d,decode_offered=len(ds),decode_completed=len(good_d),
                          decode_delivered_tokens=sum(x["tokens"] for x in ds),
                          decode_tbt_ms=stats(gaps),
                          scheduled_horizon_s=HORIZON,wall_start=epoch,wall_end=epoch+last_done-start,
                          valid_groups=len(valid),valid_candidates=WIDTH*len(valid),
                          by_horizon_candidates=WIDTH*sum(x["done"]<start+HORIZON for x in valid),
                          offered_input_tokens=sum(len(x[0]) for group in groups for x in group),
                          unfinished_candidate_at_horizon=WIDTH*sum(x["done"]>=start+HORIZON for x in rows),
                          latency_ms=stats([1000*(x["done"]-x["scheduled"]) for x in valid]),
                          dispatch_lag_ms=stats([1000*(x["v_submit"]-x["scheduled"]) for x in rows]),
                          end_overrun_s=max(0.,last_done-start-HORIZON))
                by_rate.append(dict(tags,rows=rows,decode_rows=ds,metrics_before=before,metrics_after=after))
            reference=by_rate[0]["rows"]
            for arm in by_rate:
                diffs=[abs(a-b) for x,y in zip(arm["rows"],reference,strict=True) if x["ok"] and y["ok"]
                       for seqx,seqy in zip(x["scores"],y["scores"],strict=True)
                       for px,py in zip(seqx,seqy,strict=True) for a,b in zip(px,py,strict=True)]
                arm["paired_prm_score_mae"]=sum(diffs)/len(diffs) if diffs else None
                arm["paired_prm_score_max_abs_error"]=max(diffs,default=None)
            records.extend(by_rate)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","model","prm"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--seed",type=int,default=928071)
    p.add_argument("--decode-control",action="store_true")
    p.add_argument("--force-close-http",action="store_true")
    p.add_argument("--score-rate",choices=RATES,type=int,default=RATES[-1])
    a=p.parse_args()
    source=probe.load(a.source)
    selected=corpus(source)
    prompts=[]
    if a.decode_control:
        tokens=sorted({tuple(g["prompt"]) for r in source["rows"] for g in r["generations"]
                       if g.get("prompt")},key=lambda x:(len(x),x))
        if len(tokens)<64:
            raise ValueError("At least 64 actual Native generation prompts are required.")
        middle=len(tokens)//2
        prompts=tokens[middle-32:middle+32]
    a.root.mkdir(parents=True,exist_ok=False)
    server=a.root/"server"
    command=[sys.executable,"-B","-m",run.__package__+".launch","--out",str(server),
             "--gpus",str(a.gpu),"--layout","pdv","--model",str(a.model),"--prm",str(a.prm),
             "--port",str(a.port),*PAIRS["m1"].worker_args()]
    start=time()
    with (a.root/"controller.log").open("xb") as log:
        native=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
    try:
        marker=server/"ready.json"
        stop=monotonic()+180
        while not marker.is_file() and native.poll() is None and monotonic()<stop:
            sleep(.25)
        if not marker.is_file():
            raise RuntimeError("Native PRM did not become ready.")
        results=asyncio.run(play(json.loads(marker.read_text()),selected,a,prompts))
        files,jits=jit_records(server,datetime.fromtimestamp(start).year)
        for i,result in enumerate(results):
            result["trial"]=i+1
            result["jit_in_measurement"]=[x for x in jits if result["wall_start"]<=x["epoch"]<=result["wall_end"]]
        data=dict(evidence="MEASURED_MICROBENCHMARK / FIXED_REPLAY",gpu=a.gpu,seed=a.seed,
            origin=str(a.source),origin_sha256=sha(a.source),ready_sha256=sha(marker),
            rates=(a.score_rate,) if a.decode_control else RATES,group_width=WIDTH,burst_period_s=BURST_PERIOD,
            decode_control=a.decode_control,force_close_http=a.force_close_http,jit_logs_examined=files,
            boundary="One Native server start with fixed Scoring input/checkpoint. No Live Search, GPU Kernel "
                     "time or independent-start uncertainty. The resident generator is inactive except in "
                     "measured decode-control arms.",
            arms=results)
        with gzip.open(a.root/"native_burst.json.gz","xt") as f:
            json.dump(data,f,separators=(",",":"),allow_nan=False)
        save(a.root/"native_burst_summary.json",dict(data,arms=[{k:v for k,v in r.items()
            if k not in {"rows","decode_rows","metrics_before","metrics_after"}} for r in results]))
    finally:
        if native.poll() is None:
            native.terminate()
        status=native.wait(timeout=60)
        save(a.root/"receipt.json",dict(command=command,native_exit=status,started_epoch=start,ended_epoch=time()))


if __name__=="__main__":
    main()
