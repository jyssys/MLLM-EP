"""Measure request-level open-loop native serving and fixed-budget branch placement."""

import argparse
import asyncio
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from time import monotonic, time
from uuid import uuid4

import aiohttp

from .serve import sha
from ..pd_prefill_acceleration_composability.benchmark import (
    METRIC_KEEP, count_leaves, prompt_hash, quantiles,
)
from ..pd_prefill_acceleration_composability.nvlink import delta, snapshot


BOUNDARIES = {64,128,256,512,1024,2048,4096,8192,16384}
SLO = dict(ttft_ms=5000, tpot_ms=33, tbt_ms=34, final_ms=60000)


def body(row, n, seed, salt, args):
    return {
        "model":"poc", "prompt":row["prompt"], "max_tokens":args.fixed or args.max_output or row["output_tokens"],
        "temperature":.6 if args.reason else 0, "top_p":.95 if args.reason else 1,
        "top_k":20 if args.reason else -1, "min_p":0, "seed":seed,"n":n,
        "cache_salt":salt,"ignore_eos":bool(args.fixed),"stream":True,
        "stream_options":{"include_usage":True}, "return_token_ids":True,
        **({"logprobs":5} if args.logprobs else {}),
    }


def remote_params(value):
    p = value.get("kv_transfer_params")
    if not p or not p.get("do_remote_prefill") or not count_leaves(p.get("remote_block_ids")):
        raise RuntimeError("P did not return a usable native KV descriptor")
    return p


async def prefill(http, lane, payload, tag, record):
    record["p_submit"]=monotonic()
    values=dict(payload, n=1, max_tokens=1, stream=False, ignore_eos=True,
                stream_options=None, temperature=0, top_p=1, top_k=-1,
                kv_transfer_params={"do_remote_decode":True,"do_remote_prefill":False,
                                    "remote_block_ids":None,"remote_engine_id":None,
                                    "remote_host":None,"remote_port":None})
    values.pop("logprobs",None)
    async with http.post(lane["url"]+"/v1/completions", json=values,
                         headers={"x-request-id":tag+"-p"}) as r:
        if r.status!=200:
            raise RuntimeError(f"P HTTP {r.status}: {(await r.text())[:300]}")
        result=await r.json()
    record["p_ready"]=monotonic()
    record["p_usage"]=result.get("usage")
    p=remote_params(result)
    record["descriptor_entries"]=count_leaves(p.get("remote_block_ids"))
    return p


def branch_row(index, seed, arrival):
    return dict(index=index, seed=seed, times=[], text="", token_ids=[], features={},
                finish_reason=None, arrival=arrival)


def store_features(b, delta, logprobs):
    if not logprobs:
        return
    choices=logprobs.get("top_logprobs") or []
    tokens=logprobs.get("tokens") or []
    begin=len(b["token_ids"])-len(delta)
    # Do not interpolate missing samples, or treat a missing EOS in top-k as probability zero.
    if len(choices)!=len(delta):
        return
    for offset,k in enumerate(choices,1):
        step=begin+offset
        if step not in BOUNDARIES or not k:
            continue
        probabilities={name:math.exp(lp) for name,lp in k.items() if lp is not None and lp>-80}
        b["features"][str(step)]=dict(
            top_p1=max(probabilities.values(),default=None),
            entropy_lower=-sum(p*math.log(p) for p in probabilities.values()),
            topmass=sum(probabilities.values()), visible_eos_p=probabilities.get("<|im_end|>"),
        )


async def branches(http,lane,payload,base,arrival,tag,record,first=None,tick=None):
    n=payload["n"]
    results=[branch_row(base+i,payload["seed"]+i,arrival) for i in range(n)]
    record.update(emitter=lane["index"], d_submit=monotonic(), count=n, offset=base)
    try:
        async with http.post(lane["url"]+"/v1/completions",json=payload,
                             headers={"x-request-id":tag+"-emit"}) as r:
            if r.status!=200:
                raise RuntimeError(f"D/Agg HTTP {r.status}: {(await r.text())[:320]}")
            record["headers"]=monotonic()
            async for ln in r.content:
                if not ln.startswith(b"data:"):
                    continue
                now=monotonic()
                data=ln[5:].strip()
                if data==b"[DONE]":
                    record["sse_done"]=True
                    break
                item=json.loads(data)
                if item.get("error"):
                    raise RuntimeError(str(item["error"])[:350])
                record["engine_response_id"]=item.get("id")
                if item.get("usage"):
                    record["usage"]=item["usage"]
                for choice in item.get("choices",[]):
                    b=results[choice["index"]]
                    delta=choice.get("token_ids") or []
                    b["token_ids"].extend(delta)
                    b["text"]+=choice.get("text") or ""
                    b["times"].extend([round((now-arrival)*1e3,4)]*len(delta))
                    if delta and "d_first" not in record:
                        record["d_first"]=now
                        if first is not None and not first.done():
                            first.set_result(True)
                    store_features(b,delta,choice.get("logprobs"))
                    if choice.get("finish_reason"):
                        b["finish_reason"]=choice["finish_reason"]
                        b["completion_ms"]=round((now-arrival)*1e3,4)
                        if tick:
                            tick()
        if not record.get("sse_done") or not all(b["finish_reason"] and b["times"] for b in results):
            raise RuntimeError("incomplete branch stream")
        if sum(len(b["token_ids"]) for b in results)!=record.get("usage",{}).get("completion_tokens"):
            raise RuntimeError("token count differs from native usage")
        if payload["ignore_eos"] and any(len(b["times"])!=payload["max_tokens"] for b in results):
            raise RuntimeError("fixed output length failed")
        return results
    finally:
        if first is not None and not first.done():
            first.set_result(False)


async def warmfork(http,lane,payload,base,arrival,tag,phases,p_descriptor=None,tick=None):
    # Emit one of the requested branches first. Later siblings reuse local APC.
    # No extra generated branch, shared remote descriptor or invalid fake KV.
    done=asyncio.get_running_loop().create_future()
    prelude=phases["seed_branch"]={}
    one=dict(payload,n=1)
    if p_descriptor:
        one["kv_transfer_params"]=p_descriptor
    leaf=asyncio.create_task(branches(http,lane,one,base,arrival,tag+"-seed",prelude,done,tick))
    tail=None
    try:
        alive=await done
        if alive and payload["n"]>1:
            phases["cached_siblings"]={}
            tail=asyncio.create_task(branches(
                http,lane,dict(payload,n=payload["n"]-1,seed=payload["seed"]+1),base+1,
                arrival,tag+"-siblings",phases["cached_siblings"],tick=tick))
        settled=await asyncio.gather(*([leaf,tail] if tail else [leaf]),return_exceptions=True)
        for item in settled:
            if isinstance(item,BaseException):
                raise item
        return sum(settled,[])
    finally:
        pending=[t for t in (leaf,tail) if t is not None and not t.done()]
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending,return_exceptions=True)


def scatter_plan(active, emitters, n, width, policy, ordinal):
    if policy=="rr":
        ranked=emitters[ordinal % len(emitters):]+emitters[: ordinal % len(emitters)]
    elif policy=="most_packed":
        # Work-conserving affinity comparator. Prefer any empty lane.
        ranked=sorted(emitters,key=lambda lane:(active[lane["index"]]>0,
                                                -active[lane["index"]],lane["index"]))
    else:
        ranked=sorted(emitters,key=lambda lane:(active[lane["index"]],lane["index"]))
    w=min(width,n,len(emitters))
    return [(lane,n//w+(i<n%w)) for i,lane in enumerate(ranked[:w])]


async def request(http,row,ordinal,at,args,pool,active,tag):
    await asyncio.sleep(max(0, at-monotonic()))
    ident=f"{tag}-{ordinal}-{row['id']}"
    output=dict(id=row["id"], task=row["task"], scheduled=at, sent=monotonic(), branches=[], lanes=[],
                input_tokens=len(row["prompt"]), original_input_tokens=row.get("original_input_tokens",len(row["prompt"])),
                prompt_sha256=prompt_hash(row["prompt"]), status="FAILED")
    agg=[l for l in pool if l["role"]=="agg"]
    p=[l for l in pool if l["role"]=="p"]
    d=[l for l in pool if l["role"]=="d"]
    emit=agg or d
    width=args.width
    if args.regime_widths and len(row["prompt"])>=args.long_threshold:
        width=1
    plan=scatter_plan(active,emit,args.n,width,args.route,ordinal)
    key=ident
    offset=0
    tasks=[]
    for lane,num in plan:
        active[lane["index"]]+=num

    async def run_shard(lane,num,base,remote):
        laneid=lane["index"]
        rec=dict(gpus=lane["gpu"], emitter=laneid, phase={}, assigned=num,
                 planned_active=active[laneid], offset=base, affinity_seed=key)
        output["lanes"].append(rec)
        outstanding=num

        def retire():
            nonlocal outstanding
            if outstanding:
                active[laneid]-=1
                outstanding-=1

        try:
            payload=body(row,num,row["branch_seed"]+base,key,args)
            # For secondary replicas, await the canonical P request before asking P for a new export.
            descriptor=await remote if remote else None
            if p and descriptor is None:
                descriptor=await prefill(http,p[ordinal%len(p)],payload,ident+f"-{base}",rec)
            if num>1 and (p or args.fork):
                return await warmfork(http,lane,payload,base,at,ident+f"-{base}",rec["phase"],descriptor,retire)
            if descriptor:
                payload["kv_transfer_params"]=descriptor
            return await branches(http,lane,payload,base,at,ident+f"-{base}",rec["phase"],tick=retire)
        finally:
            active[laneid]-=outstanding

    if p and len(plan)>1:
        # Register a different producer reservation for every destination.
        # A completed canonical producer is the one cold prefill.
        # P APC hits, not the intended policy, determine whether later exports reuse it.
        cache_gate=asyncio.get_running_loop().create_future()

        async def canonical(lane,num):
            rec={}
            output["canonical_p"]=rec
            try:
                desc=await prefill(http,p[ordinal%len(p)],body(row,num,row["branch_seed"],key,args),
                                   ident+"-canonical",rec)
            except BaseException as error:
                cache_gate.set_exception(error)
                active[lane["index"]]-=num
                raise
            cache_gate.set_result(True)
            async def value():
                return desc
            return await run_shard(lane,num,0,value())

        async def other(lane,num,base):
            try:
                await cache_gate
            except BaseException:
                active[lane["index"]]-=num
                raise
            return await run_shard(lane,num,base,None)

        for i,(lane,num) in enumerate(plan):
            tasks.append(canonical(lane,num) if i==0 else other(lane,num,offset))
            offset+=num
    else:
        for lane,num in plan:
            tasks.append(run_shard(lane,num,offset,None))
            offset+=num

    settled=await asyncio.gather(*tasks,return_exceptions=True)
    errors=[f"{type(r).__name__}: {r}"[:500] for r in settled if isinstance(r,BaseException)]
    output["branches"]=sorted((b for v in settled if isinstance(v,list) for b in v),key=lambda b:b["index"])
    if errors:
        output["errors"]=errors
    if not errors and len(output["branches"])==args.n:
        output["status"]="OK"
        if args.reason and not args.fixed:
            from .quality import final_answer
            from collections import Counter
            vote_start=monotonic()
            votes=Counter(a for b in output["branches"] if (a:=final_answer(b["text"])) is not None)
            output["voted_answer"]=votes.most_common(1)[0][0] if votes else None
            output["vote_ms"]=(monotonic()-vote_start)*1e3
            output["final_ms"]=(monotonic()-at)*1e3
    output["done"]=monotonic()
    return output


def summarize(rows,zero):
    completed=[r for r in rows if r["status"]=="OK"]
    q=lambda v:quantiles(v)
    ttft,alltime,finaltime,tpot,tbt=[],[],[],[],[]
    attain=final=joint=0
    censored=outputs=joint_outputs=no_followup=0
    for r in completed:
        br=r["branches"]
        ttft.append(min(b["times"][0] for b in br))
        alltime.append(max(b["completion_ms"] for b in br))
        finaltime.append(r.get("final_ms",alltime[-1]))
        pass_decode=True
        for b in br:
            ids,ts=b["token_ids"],b["times"]
            outputs+=len(ids)
            censored+=b["finish_reason"]=="length"
            gaps=[z-a for a,z in zip(ts,ts[1:]) if z>a]
            tbt.extend(gaps)
            if len(ts)<2:
                no_followup+=1
                continue
            rate=(ts[-1]-ts[0])/(len(ts)-1)
            tpot.append(rate)
            pass_decode&=rate<=SLO["tpot_ms"] and not any(g>SLO["tbt_ms"] for g in gaps)
        attain+=pass_decode
        if finaltime[-1]<=SLO["final_ms"]:
            final+=1
            if pass_decode and ttft[-1]<=SLO["ttft_ms"]:
                joint+=1
                joint_outputs+=sum(len(b["token_ids"]) for b in br)
    span=max(r["done"] for r in rows)-zero
    offered_span=max(r["scheduled"] for r in rows)-zero
    def rate_over(n,d):
        return n/d if d>0 else None
    return dict(offered=len(rows),completed=len(completed),failed=len(rows)-len(completed),
                offered_qps_realized=rate_over(len(rows)-1,offered_span),duration_s=span,
                ttft_ms=q(ttft),time_to_all_ms=q(alltime),time_to_vote_ms=q(finaltime),tpot_ms=q(tpot),
                tbt_ms={**q(tbt),"max":max(tbt,default=None)}, no_followup_branches=no_followup,
                completed_req_s=rate_over(len(completed),span), output_tok_s=rate_over(outputs,span),
                output_tokens=outputs, cap_finish_branches=censored, decode_pass=attain, final_pass=final,
                joint_pass=joint,joint_req_s=rate_over(joint,span),
                joint_output_tok_s=rate_over(joint_outputs,span))


async def metric_snapshot(http,urls):
    out=[]
    for role,url in urls:
        async with http.get(url+"/metrics",timeout=5) as reply:
            reply.raise_for_status()
            lines=[s for s in (await reply.text()).splitlines() if not s.startswith("#")
                   and (METRIC_KEEP.search(s) or s.startswith("vllm:num_preemptions"))]
            out.append(dict(role=role,url=url,time=monotonic(),lines=lines))
    return out


async def run(args,rows,pool):
    tag=uuid4().hex[:12]
    active=defaultdict(int)
    urls=[(l["role"],l["url"]) for l in pool]
    devs=[dev for l in pool for dev in l["uuids"]]
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=args.timeout)) as http:
        warm=[]
        for k,row in enumerate(rows[:args.warmups*len([l for l in pool if l["role"] in ("d","agg")])]):
            settings=argparse.Namespace(**{**vars(args),"fixed":args.warm_output,"logprobs":False,"route":"rr"})
            warm.append(await request(http,row,k,monotonic(),settings,pool,active,tag+"-warm"))
        before=await metric_snapshot(http,urls)
        link0=snapshot(devs)
        zero=monotonic()+.05
        if all(r["status"]=="OK" for r in warm):
            result=await asyncio.gather(*(
                request(http,row,idx,zero+(row["at_s"]*args.rate_scale),args,pool,active,tag)
                for idx,row in enumerate(rows)
            ))
        else:
            result=[]
        link1=snapshot(devs)
        after=await metric_snapshot(http,urls)
    return dict(start_epoch=time(), manifest_sha256=sha(args.manifest), bench_sha256=sha(__file__),
                server_plan_sha256=sha(args.ready), arms={k:v for k,v in vars(args).items()
                                                          if isinstance(v,(int,float,bool,str))},
                label="MEASURED_ONLINE_SCREEN" if result else "FAILED_EXECUTION",
                slo=SLO,zero=zero,warmups=warm,rows=result,summary=summarize(result,zero) if result else None,
                metrics_before=before,metrics_after=after,
                nvlink=dict(before=link0,after=link1,delta_kib=delta(link0,link1)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ready",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,default=1)
    p.add_argument("--width",type=int,default=1)
    p.add_argument("--route",choices=["rr","least","most_packed"],default="least")
    p.add_argument("--fork",action="store_true")
    p.add_argument("--reason",action="store_true")
    p.add_argument("--logprobs",action="store_true")
    p.add_argument("--fixed",type=int,default=0)
    p.add_argument("--max-output",type=int,default=0)
    p.add_argument("--task",help="Select this task without changing the relative recorded interarrival times.")
    p.add_argument("--rate-scale",type=float,default=1)
    p.add_argument("--warmups",type=int,default=1)
    p.add_argument("--warm-output",type=int,default=16)
    p.add_argument("--count",type=int,default=0)
    p.add_argument("--timeout",type=float,default=540)
    p.add_argument("--regime-widths",action="store_true")
    p.add_argument("--long-threshold",type=int,default=4096)
    a=p.parse_args()
    if (a.n<=0 or a.width<=0 or a.rate_scale<0 or a.count<0 or a.warmups<0 or a.warm_output<=0 or a.max_output<0
            or (a.fixed and a.max_output)):
        p.error("invalid branch, width or load condition")
    rows=json.loads(a.manifest.read_text())["rows"]
    if a.task:
        subset=[r for r in rows if r["task"]==a.task]
        rows=[{**r,"at_s":r["at_s"]-subset[0]["at_s"]} for r in subset]
    rows=rows[:a.count] if a.count else rows
    if not rows or rows[0]["at_s"]!=0 or len({r["id"] for r in rows})!=len(rows):
        p.error("Frozen arrival trace needs nonempty distinct requests and zero start")
    for r in rows:
        if prompt_hash(r["prompt"])!=r.get("prompt_sha256"):
            p.error("frozen prompt hash mismatch")
    pool=json.loads(a.ready.read_text())["lanes"]
    record=asyncio.run(run(a,rows,pool))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.out,"xt",encoding="utf8",compresslevel=5) as stream:
        json.dump(record,stream,separators=(",",":"))
    print(a.out,record["summary"],flush=True)
    if not record["summary"] or record["summary"]["failed"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
