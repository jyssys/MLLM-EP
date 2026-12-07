"""Measure closed-wave stage curves with Native vLLM and real trace lengths."""

import argparse
import asyncio
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime
import gzip
import json
from pathlib import Path
from random import Random
from statistics import mean
import subprocess
import sys
from time import monotonic,sleep,time
from types import SimpleNamespace
from uuid import uuid4

import aiohttp
from transformers import AutoTokenizer

from ..pdv_capacity_aware_placement.optimizer import save,sha
from ..pdv_dense_motivation import gpm_counters
from ..pdv_dense_motivation.collect import jit_records
from ..pdv_feedback_aware_placement import generator_probe,run
from ..pd_verification_disaggregation.run import Runner
from ..pd_verification_disaggregation.verify import score
from .think_contract import natural_verify,steps_prompt
from .trace_audit import distribution
from .length_shapes import design


WAVES=(1,2,4,8,16,32,64)
GPU_KIND={"generator":"pd","scoring":"v","generative":"v"}


def deck(args):
    if args.kind=="generative":
        t=AutoTokenizer.from_pretrained(args.prm,local_files_only=True)
        rows=json.loads(args.source.read_text())["rows"]
        vals=[(steps_prompt(t,r["question"],r["steps"]),len(r["steps"])) for r in rows]
        return {"V_GENERATIVE":sorted(vals,key=lambda x:len(x[0]))},t
    with gzip.open(args.source,"rt") as f:
        raw=json.load(f)
    if args.kind=="scoring":
        seen={}
        for row in raw["rows"]:
            for v in row["verifications"]:
                for x,k in zip(v.get("inputs",()),v.get("step_counts",()),strict=True):
                    seen[tuple(x)]=k
        return {"V_SCORE":sorted(seen.items(),key=lambda x:len(x[0]))},None
    prompts=sorted({tuple(x["prompt"]) for r in raw["rows"] for x in r["generations"]},key=len)
    return {"P":prompts,"D":[x for x in prompts if len(x)>=257]},None


def cut(source,phase):
    # Middle and upper portions of observed lengths. They are not padded.
    n=len(source)
    if n<12:
        return {"all":source}
    k=max(8,min(96,n//4))
    m=max(0,n//2-k//2)
    return {"typical":source[m:m+k],"long":source[-k:]}


def metric_values(snap):
    out=defaultdict(float)
    for d in snap:
        for l in d["lines"]:
            stem=l.split("{",1)[0]
            if stem in ("vllm:iteration_tokens_total_count","vllm:iteration_tokens_total_sum",
                        "vllm:prompt_tokens_total","vllm:prefix_cache_hits_total",
                        "vllm:num_preemptions_total","vllm:request_queue_time_seconds_sum",
                        "vllm:request_queue_time_seconds_count"):
                out[stem]+=float(l.split()[-1])
    return out


async def profile(a,ready,pools,tokenizer):
    lane=ready["lanes"][0]
    lanes=[(lane["role"],lane["url"])]
    rng=Random(797155)
    salt=uuid4().hex
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180),
                                     connector=aiohttp.TCPConnector(limit=0)) as http:
        settings=run.parser().parse_args(["--ready",str(a.out/"server/ready.json"),"--manifest",str(a.source),
            "--model",str(a.model),"--prm",str(a.prm),"--out",str(a.out/"unused.json")])
        runner=Runner(settings,[lane],http,None)
        async def once(phase,sub,seq):
            note={}
            times=[]
            before=metric_values(await run.metric_snapshot(http,lanes))
            start=monotonic()
            if phase=="P":
                await generator_probe.batch(lane["url"],http,sub,1,f"{salt}:cold:{seq}")
                inputs=list(map(len,sub))
                work=sum(inputs)
                generated=len(inputs)
            elif phase=="D":
                async def emit(j,ids):
                    request=dict(model="poc",prompt=ids,max_tokens=32,n=1,temperature=0,
                        ignore_eos=True,seed=715+j,return_token_ids=True,stream=True,
                        stream_options={"include_usage":True},cache_salt=salt)
                    out,=await runner.emit(lane,request,0,start,f"{salt}:d:{seq}:{j}",{})
                    return out
                responses=await asyncio.gather(*(emit(j,ids) for j,ids in enumerate(sub)))
                times=[q["times"] for q in responses]
                inputs=list(map(len,sub))
                generated=sum(len(q["token_ids"]) for q in responses)
                work=generated
            else:
                packs,sizes=zip(*sub,strict=True)
                inputs=list(map(len,packs))
                if phase=="V_SCORE":
                    await score(http,lane,packs,sizes,note)
                    generated=0
                    work=len(sub)
                else:
                    cfg=SimpleNamespace(v_context=8192,v_max_tokens=a.budget)
                    vals=await natural_verify(http,lane,tokenizer,cfg,note,packs,sizes)
                    generated=note["v_output_tokens"]
                    work=generated
            end=monotonic()
            after=metric_values(await run.metric_snapshot(http,lanes))
            delta={k:after[k]-before[k] for k in after}
            iters=delta.get("vllm:iteration_tokens_total_count",0.)
            return dict(start=start,end=end,seconds=end-start,work=work,n=len(sub),inputs=inputs,
                input_tokens=sum(inputs),generated_tokens=generated,
                verified_candidates=sum(v>=0 for v in vals) if phase=="V_GENERATIVE" else (
                    len(sub) if phase=="V_SCORE" else None),
                after_prefill_ms=[(x[-1]-x[0])/(len(x)-1) for x in times if len(x)>1],
                first_token_ms=[x[0] for x in times if x],
                native_mean_iteration_tokens=delta.get("vllm:iteration_tokens_total_sum",0.)/iters if iters else None,
                counters=delta,finish_reasons=note.get("v_finish_reasons"))
        shaped=None
        if a.matched_shapes:
            deck=design(pools["V_SCORE"])
            if not deck:
                shaped=dict(scope="NOT_RUN",reason="Insufficient naturally matched length compositions.")
            else:
                measured=[]
                for idx,group in enumerate(deck["groups"]):
                    roles=("uniform","heterogeneous") if idx%2==0 else ("heterogeneous","uniform")
                    rec={}
                    for role in roles:
                        rec[role]=await once("V_SCORE",group[role],f"matched-{idx}-{role}")
                    measured.append(rec)
                shaped=dict(scope="MEASURED_NATIVE_FIXED_REPLAY",pivot=deck["pivot"],seed=deck["seed"],
                    kept=measured[2:],warm=measured[:2],bounds=deck["bounds"],
                    caveat="Equal candidate count, aggregate input within a 1% band, naturally observed tokens. "
                            "No padding, same Native worker, alternating order. Wall time includes RPC. "
                            "These waves do not establish end-to-end placement benefit.")
        cells=[]
        device=[]
        for phase,source in pools.items():
            for bucket,prompts in cut(source,phase).items():
                if not prompts:
                    continue
                if phase=="D":
                    for start in range(0,len(prompts),16):
                        await generator_probe.batch(lane["url"],http,prompts[start:start+16],1,salt)
                x=list(prompts)
                rng.shuffle(x)
                for b in (a.widths or WAVES):
                    measured=[]
                    for repeat in range(a.repeats+a.warmups):
                        sub=[x[(repeat+j)%len(x)] for j in range(b)]
                        try:
                            row=await once(phase,sub,f"{phase}-{bucket}-{b}-{repeat}")
                            if repeat>=a.warmups:
                                measured.append(row)
                        except (ValueError,RuntimeError,TimeoutError,aiohttp.ClientError) as ex:
                            if repeat>=a.warmups:
                                measured.append(dict(error=f"{type(ex).__name__}: {str(ex)[:180]}"))
                    ok=[r for r in measured if "seconds" in r]
                    cells.append(dict(phase=phase,bucket=bucket,submitted_batch=b,attempts=len(measured),
                        succeeded=len(ok),latency_ms=distribution([1000*x["seconds"] for x in ok]),
                        throughput=distribution([x["work"]/x["seconds"] for x in ok]),
                        observed_iteration_tokens=distribution([x["native_mean_iteration_tokens"] for x in ok
                                                       if x["native_mean_iteration_tokens"] is not None]),
                        input_lengths=distribution([n for x in ok for n in x["inputs"]]),
                        decode_tpot_ms=distribution([n for x in ok for n in x["after_prefill_ms"]]),
                        intervals=measured))
                    print(phase,bucket,b,len(ok),flush=True)
            if a.device_counters and source:
                # Short individual waves do not span full counter windows.
                # Repeated long-context waves hold the same submission
                # shape while a read-only sidecar samples the device.
                for b in (4,32):
                    seq=[source[(len(source)*3//4+i)%len(source)] for i in range(b)]
                    details=[]
                    cap=a.out/f"{phase}_b{b}_device_gpm.json.gz"
                    notes=[]
                    for stage in ("clean_first","profile","clean_last"):
                        mode=gpm_counters.sample(ready,cap,period_s=.25) if stage=="profile" else nullcontext()
                        seen=[]
                        begin=monotonic()
                        try:
                            with mode:
                                while monotonic()-begin<40:
                                    seen.append(await once(phase,seq,f"{phase}-gpm-{stage}-{len(seen)}"))
                        except (RuntimeError,ValueError,aiohttp.ClientError,TimeoutError) as exc:
                            notes.append(f"{stage}: {type(exc).__name__}: {str(exc)[:250]}")
                        end=monotonic()
                        details.append(dict(stage=stage,begin=begin,end=end,rows=seen,
                                      wall_ms=distribution([1000*x["seconds"] for x in seen]),
                                      rate=sum(x["work"] for x in seen)/sum(x["seconds"] for x in seen)
                                      if seen else 0.))
                    result=dict(phase=phase,batch=b,arms=details,issues=notes,qualified=False)
                    if cap.is_file() and all(x["rows"] for x in details):
                        obs=details[1]
                        with gzip.open(cap,"rt") as f:
                            gpm=json.load(f)
                        ratios={}
                        for k in ("p50","p95"):
                            before,measure,after=(x["wall_ms"][k] for x in details)
                            ratios[k]=dict(observer=measure/mean((before,after))-1.,drift=after/before-1.)
                        result.update(gpm_errors=gpm["errors"],latency_overhead=ratios,
                            counters=gpm_counters.integrals(gpm["rows"],lane["role"],obs["begin"],obs["end"],
                                             sum(r["n"] for r in obs["rows"]),period_s=.25),
                            gpm_source_sha256=sha(cap))
                        result["qualified"]=not (notes or gpm["errors"]) and all(
                            abs(v)<=.05 for t in ratios.values() for v in t.values()) and result[
                                "counters"]["qualified_coverage"]
                    device.append(result)
    return cells,device,shaped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("out","model","prm","source"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--kind",choices=GPU_KIND,required=True)
    p.add_argument("--budget",type=int,default=512)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--warmups",type=int,default=1)
    p.add_argument("--widths",action="append",type=int,choices=WAVES)
    p.add_argument("--phase",action="append",choices=("P","D","V_SCORE","V_GENERATIVE"))
    p.add_argument("--device-counters",action="store_true")
    p.add_argument("--matched-shapes",action="store_true")
    a=p.parse_args()
    source,tok=deck(a)
    if a.phase:
        source={k:v for k,v in source.items() if k in a.phase}
    if not source or min(a.warmups,a.repeats)<1 or a.matched_shapes and a.kind!="scoring":
        p.error("Use a valid single-worker phase, at least one warm wave, and actual measurements.")
    a.out.mkdir(parents=True,exist_ok=False)
    ready=a.out/"server/ready.json"
    command=[sys.executable,"-B","-m",run.__package__+".launch","--out",str(ready.parent),"--gpus",str(a.gpu),
             "--layout",GPU_KIND[a.kind],"--model",str(a.model),"--prm",str(a.prm),"--port",str(a.port),
             "--gen-kv","16","--gen-seqs","96","--v-seqs","96","--jit-monitor-verbose"]
    if a.kind=="generative":
        command.extend(("--verifier","think","--v-context","8192","--v-batch","8192"))
    with (a.out/"controller.log").open("xb") as f:
        child=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
        try:
            end=monotonic()+450
            while not ready.exists() and child.poll() is None and monotonic()<end:
                sleep(.5)
            if not ready.exists():
                raise RuntimeError("Native single-role worker did not initialize.")
            wall_zero=time()-monotonic()
            cells,device,shaped=asyncio.run(profile(a,json.loads(ready.read_text()),source,tok))
            logs,events=jit_records(ready.parent,datetime.fromtimestamp(time()).year)
            for c in cells:
                matched=[e for e in events if any(e["epoch"]+1>k["start"]+wall_zero and
                         e["epoch"]<=k["end"]+wall_zero for k in c["intervals"] if "start" in k)]
                c.update(jit_events=matched,jit_log_count=logs,known_jit_free=bool(logs) and not matched)
            save(a.out/"closed_wave_curves.json",dict(scope="MEASURED_MICROBENCHMARK",gpu=a.gpu,
                kind=a.kind,source_sha256=sha(a.source),budget=a.budget,ready_sha256=sha(ready),cells=cells,
                warm_waves_per_cell=a.warmups,wall_clock_offset=wall_zero,
                device_characterization=device,matched_length_shapes=shaped,
                units={"P":"input tokens/s, includes first output token", "D":"client output tokens/s",
                       "V_SCORE":"scored candidates/s","V_GENERATIVE":"generated critique and verdict tokens/s"},
                caveat="Closed waves are not live TTS. Submitted request count is not Native iteration batch size. "
                       "Fixed short generation limits here are cost probes, not quality-qualified policies."))
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=60)


if __name__=="__main__":
    main()
