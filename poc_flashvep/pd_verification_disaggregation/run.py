"""Drive native P, D, and V with an open-loop reasoning request trace."""
from argparse import ArgumentParser
import asyncio
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import re
from time import monotonic, time
from uuid import uuid4

import aiohttp
from transformers import AutoTokenizer

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.bench import (
    SLO, branch_row, metric_snapshot, prefill, prompt_hash, summarize,
)
from ..pd_tts_salience_workload_reduction.quality import boxed, canonical_math, math_ok
from ..pd_tts_salience_workload_reduction.serve import sha
from .verify import SYSTEM, PoolerCoalescer, encode, make_steps, score


def final_answer(text,thinking):
    if thinking and "</think>" not in text:
        return None
    visible=text.rsplit("</think>",1)[-1]
    value=boxed(visible)
    if value is not None:
        return canonical_math(value)
    lines=visible.strip().splitlines()
    if lines:
        match=re.fullmatch(r"\s*(?:final answer|answer)\s*[:=]\s*(.*)",lines[-1],re.I)
        if match:
            return canonical_math(match[1])
        if re.fullmatch(r"\s*\$?[+-]?\d+\$?\.?\s*",lines[-1]):
            return canonical_math(lines[-1].strip().removesuffix("."))
    return None


def good_decode(b):
    timestamps=b["times"]
    if len(timestamps)<2:
        return True
    return ((timestamps[-1]-timestamps[0])/(len(timestamps)-1)<=SLO["tpot_ms"]
            and all(y-x<=SLO["tbt_ms"] for x,y in zip(timestamps,timestamps[1:])))


def qstats(values):
    return {q:percentile(values,p) for q,p in (("p50",.5),("p95",.95),("p99",.99))}


def remeasure(rows,zero,budget,server_work_drain=None):
    value=summarize(rows,zero)
    if server_work_drain is not None and server_work_drain-zero>value["duration_s"]:
        duration=server_work_drain-zero
        scale=value["duration_s"]/duration
        for name in ("completed_req_s","output_tok_s","joint_req_s","joint_output_tok_s"):
            value[name]*=scale
        value["duration_s"]=duration
    valid=[r for r in rows if r["status"]=="OK"]
    c=sum(r["correct"] for r in valid)
    vh=[r for r in valid if r["verified"]]
    good=sum(r["correct"] and r["final_ms"]<=SLO["final_ms"]
             and min(b["times"][0] for b in r["branches"])<=SLO["ttft_ms"]
             and all(good_decode(b) for b in r["branches"]) for r in vh)
    v_calls=[event for r in rows for event in r["verifications"] if "v_ready" in event]
    v_physical={e.get("server_id") or i:e for i,e in enumerate(v_calls)}
    p_calls=[event for r in rows for event in r["generations"] if "p_ready" in event]
    n=len(rows)
    return dict(**value,correct=c,generator_first_correct=sum(r["first_correct"] for r in valid),
                oracle_any_correct=sum(r["any_correct"] for r in valid),verified=len(vh),
                verified_goodput=good/value["duration_s"],
                slo_correct_verified=good,accuracy=c/n,
                gpu_seconds_per_answer=budget*value["duration_s"]/len(valid) if valid else None,
                gpu_seconds_per_correct=budget*value["duration_s"]/c if c else None,
                v_calls=len(v_physical),v_logical_calls=len(v_calls),v_calls_per_offered=len(v_physical)/n,
                v_inputs=sum(x["num_inputs"] for x in v_calls),
                v_input_tokens=sum(sum(x["input_tokens"]) for x in v_calls),
                v_step_count=sum(sum(x["step_counts"]) for x in v_calls),
                v_http_ms=qstats([(x["v_ready"]-x["v_submit"])*1000 for x in v_physical.values()]),
                p_http_ms=qstats([(x["p_ready"]-x["p_submit"])*1000 for x in p_calls]),
                feedback_host_ms=qstats([r["feedback_wait_ms"] for r in valid]),
                discarded_tokens=sum(r["discarded_tokens"] for r in valid),
                v_started_while_same_request_generating=sum(r["early_v_calls"] for r in valid))


class Runner:
    def __init__(self,args,lanes,client,prm_tokenizer):
        self.a=args
        self.lanes=lanes
        self.http=client
        self.prm_tokenizer=prm_tokenizer
        self.p=[x for x in lanes if x["role"]=="p"]
        self.d=[x for x in lanes if x["role"] in ("d","agg")]
        self.v=[x for x in lanes if x["role"]=="v"]
        self.active=defaultdict(int)
        self.spec_inflight=0
        self.orphans=[]
        self.v_batchers={l["index"]:PoolerCoalescer(client,l,args.lazy_v_token_budget,args.lazy_v_wait_ms)
                         for l in self.v} if args.lazy_v_token_budget else {}

    def choose(self,lanes,ordinal,affinity=None):
        eligible=[l for l in lanes if affinity and l["gpu"] in affinity]
        return min(eligible or lanes,key=lambda l: (self.active[l["index"]],
                   (l["index"]-ordinal)%max(1,len(self.lanes))))

    async def emit(self,lane,body,base,at,ident,trace,first=None,finished=None):
        out=[branch_row(base+i,body["seed"]+i,at) for i in range(body["n"])]
        trace.update(d_submit=monotonic(),gpu=lane["gpu"],branches=body["n"])
        self.active[lane["index"]]+=body["n"]
        try:
            async with self.http.post(lane["url"]+"/v1/completions",json=body,
                                      headers={"x-request-id":ident}) as reply:
                trace["d_headers"]=monotonic()
                if reply.status!=200:
                    raise RuntimeError(f"Generation HTTP {reply.status}: {(await reply.text())[:700]}")
                async for line in reply.content:
                    if not line.startswith(b"data:"):
                        continue
                    payload=line[5:].strip()
                    if payload==b"[DONE]":
                        trace["sse_done"]=True
                        break
                    item=json.loads(payload)
                    if item.get("error"):
                        raise RuntimeError(str(item["error"])[:500])
                    if item.get("usage"):
                        trace["usage"]=item["usage"]
                    now=monotonic()
                    for choice in item.get("choices",[]):
                        b=out[choice["index"]]
                        token_ids=choice.get("token_ids") or []
                        b["text"]+=choice.get("text") or ""
                        b["times"].extend([(now-at)*1000]*len(token_ids))
                        b["token_ids"].extend(token_ids)
                        if token_ids and "d_first" not in trace:
                            trace["d_first"]=now
                            if first and not first.done():
                                first.set_result(True)
                        if choice.get("finish_reason") and not b["finish_reason"]:
                            b.update(finish_reason=choice["finish_reason"],stop_reason=choice.get("stop_reason"),
                                     completion_ms=(now-at)*1000,completed_epoch_monotonic=now)
                            if finished:
                                finished(b)
            if not trace.get("sse_done") or not all(b["finish_reason"] and b["times"] for b in out):
                raise RuntimeError("Incomplete native generation stream.")
            if sum(len(b["token_ids"]) for b in out)!=trace.get("usage",{}).get("completion_tokens"):
                raise RuntimeError("Token record does not match native usage.")
            return out
        finally:
            trace["d_ready"]=monotonic()
            self.active[lane["index"]]-=body["n"]
            if first and not first.done():
                first.set_result(False)

    async def generate(self,row,ids,n,seed,at,key,request,finished=None,step=False,ordinal=0):
        d=self.choose(self.d,ordinal)
        p=self.choose(self.p,ordinal) if self.p else None
        rec=dict(input_tokens=len(ids),p_gpu=p["gpu"] if p else None,d_gpu=d["gpu"],emissions=[])
        request["generations"].append(rec)
        body=dict(model="poc",prompt=ids,n=n,seed=seed,temperature=self.a.temperature,
                  top_p=.95,top_k=20,max_tokens=self.a.step_tokens if step else self.a.max_tokens,
                  ignore_eos=False,stream=True,return_token_ids=True,stream_options={"include_usage":True},
                  cache_salt=key if not self.a.share_across_rounds else request["tag"])
        if step:
            body.update(stop=["\n\n"],include_stop_str_in_output=True)
        affinity=[l["gpu"] for l in [p,d] if l is not None]
        def on_done(branch):
            if finished:
                finished(branch,affinity)
        if p:
            self.active[p["index"]]+=1
            try:
                desc=await prefill(self.http,p,body,key,rec)
            finally:
                self.active[p["index"]]-=1
        else:
            desc=None
        if desc and n>1:
            # Native NIXL reservation is consumed by one decode request.
            # Later siblings reuse that request's local APC, if it hits.
            first=asyncio.get_running_loop().create_future()
            a={}
            rec["emissions"].append(a)
            begin=asyncio.create_task(self.emit(
                d,dict(body,n=1,kv_transfer_params=desc),0,at,key+"-seed",a,first,on_done
            ))
            tail=None
            try:
                if await first:
                    b={}
                    rec["emissions"].append(b)
                    tail=asyncio.create_task(self.emit(d,dict(body,n=n-1,seed=seed+1),1,
                                                       at,key+"-siblings",b,finished=on_done))
                got=await asyncio.gather(*([begin,tail] if tail else [begin]),return_exceptions=True)
                for result in got:
                    if isinstance(result,BaseException):
                        raise result
                return sum(got,[]),affinity
            finally:
                for job in (begin,tail):
                    if job and not job.done():
                        job.cancel()
                await asyncio.gather(*(job for job in (begin,tail) if job),return_exceptions=True)
        if desc:
            body["kv_transfer_params"]=desc
        meta={}
        rec["emissions"].append(meta)
        return await self.emit(d,body,0,at,key+"-gen",meta,finished=on_done),affinity

    async def verify(self,row,texts,aff,request,ordinal):
        if not self.v:
            return [0. for _ in texts]
        events=request["verifications"]
        event=dict(v_prepare=monotonic())
        events.append(event)
        verifier=self.choose(self.v,ordinal,aff)
        self.active[verifier["index"]]+=len(texts)
        try:
            steps=[make_steps(t) for t in texts]
            ids=await asyncio.to_thread(
                lambda:[encode(self.prm_tokenizer,row["question"],item) for item in steps]
            )
            if verifier["index"] in self.v_batchers:
                rewards=await self.v_batchers[verifier["index"]].request(ids,[len(s) for s in steps],event)
            else:
                rewards=await score(self.http,verifier,ids,[len(s) for s in steps],event)
            event["rewards"]=rewards
            event["step_chars"]=[[len(x) for x in sequence] for sequence in steps]
            return [min(y[1] for y in x) if self.a.aggregate=="min" else x[-1][1] for x in rewards]
        finally:
            self.active[verifier["index"]]-=len(texts)

    async def bon(self,row,at,key,out,ordinal):
        pending={}
        def on_finish(branch,affinity):
            if self.a.overlap and self.v:
                pending[branch["index"]]=asyncio.create_task(
                    self.verify(row,[branch["text"]],affinity,out,ordinal)
                )
        try:
            bs,aff=await self.generate(row,row["prompt"],self.a.n,row["seed"],at,key,
                                       out,on_finish,ordinal=ordinal)
            out["branches"].extend(bs)
            done=max(b["completed_epoch_monotonic"] for b in bs)
            if pending:
                values=[(await pending[b["index"]])[0] for b in bs]
            else:
                values=await self.verify(row,[b["text"] for b in bs],aff,out,ordinal)
            out["early_v_calls"]=sum(x.get("v_submit",float("inf"))<done for x in out["verifications"])
            out["feedback_wait_ms"]=(monotonic()-done)*1000 if self.v else 0.
            index=max(range(len(bs)),key=lambda j:values[j])
            out["rank_scores"]=values
            return bs[index]["text"],len(bs[index]["token_ids"])
        finally:
            for task in pending.values():
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending.values(),return_exceptions=True)

    async def beam(self,row,at,key,out,ordinal):
        live=[("",[],False,0.)]
        probe=None
        def retire(p):
            async def account():
                try:
                    result,_=await p["job"]
                    p["receipt"]["wasted_tokens"]=sum(len(b["token_ids"]) for b in result)
                except Exception as exc:
                    p["receipt"]["error"]=str(exc)[:160]
            self.orphans.append(asyncio.create_task(account()))

        for stage in range(self.a.rounds):
            children=[]
            affinities=[]
            candidates=[(i,node) for i,node in enumerate(live) if not node[2]]
            if not candidates:
                break
            jobs=[]
            for i,node in candidates:
                if i==0 and probe is not None and probe["parent"]==node[:2]:
                    probe["receipt"]["reused"]=True
                    jobs.append(probe["job"])
                    probe=None
                else:
                    jobs.append(self.generate(
                        row,row["prompt"]+node[1],self.a.fanout,row["seed"]+100*stage+10*i,
                        at,f"{key}-r{stage}-p{i}",out,step=True,ordinal=ordinal+i
                    ))
            if probe is not None:
                retire(probe)
                probe=None
            for (_,node),(generated,aff) in zip(candidates,await asyncio.gather(*jobs),strict=True):
                out["branches"].extend(generated)
                affinities.extend(aff)
                children.extend((node[0]+b["text"],node[1]+b["token_ids"],
                                 b["finish_reason"]=="stop" and b.get("stop_reason")!="\n\n")
                                for b in generated)
            before=monotonic()
            scoring=asyncio.create_task(self.verify(row,[x[0] for x in children],affinities,out,ordinal))
            # Exact-search proxy: predict the first nonterminal child will be
            # rank zero. Only reuse its next-stage expansion if this is true.
            # The speculative job uses the baseline rank-zero prompt and seed.
            opt=next((child for child in children if not child[2]),None)
            if (self.a.spec_beam and self.v and stage+1<self.a.rounds and opt is not None
                and self.spec_inflight<self.a.spec_max_inflight
                and sum(self.active[l["index"]] for l in self.d)<=self.a.spec_decode_cap):
                start_stage=stage+1
                receipt=dict(launched=monotonic(),stage=start_stage,reused=False,wasted_tokens=0)
                out["speculations"].append(receipt)
                self.spec_inflight+=1
                async def spec(parent,step,r):
                    try:
                        return await self.generate(row,row["prompt"]+parent[1],self.a.fanout,
                            row["seed"]+100*step,at,f"{key}-r{step}-p0-spec",out,step=True,ordinal=ordinal)
                    finally:
                        self.spec_inflight-=1
                        r["finished"]=monotonic()
                probe=dict(parent=opt[:2],job=asyncio.create_task(spec(opt,start_stage,receipt)),receipt=receipt)
            try:
                values=await scoring
            except Exception:
                if probe is not None:
                    retire(probe)
                raise
            out["feedback_wait_ms"]+=(monotonic()-before)*1000
            live=sorted([s for s in live if s[2]]+
                        [(*item,val) for item,val in zip(children,values,strict=True)],
                        key=lambda j:j[3],reverse=True)[:self.a.n]
        selected=live[0]
        if probe is not None:
            retire(probe)
        out["search_rounds"]=stage+1
        out["selected_hit_round_cap"]=not selected[2]
        if not selected[2] and self.a.finalize_unfinished:
            suffix,aff=await self.generate(row,row["prompt"]+selected[1],1,row["seed"]+50000,
                                           at,key+"-finalize",out,ordinal=ordinal)
            out["branches"].extend(suffix)
            combined=selected[0]+suffix[0]["text"]
            before=monotonic()
            out["final_score"]=(await self.verify(row,[combined],aff,out,ordinal))[0]
            out["feedback_wait_ms"]+=(monotonic()-before)*1000
            return combined,len(selected[1])+len(suffix[0]["token_ids"])
        return selected[0],len(selected[1])

    async def revise(self,row,at,key,out,ordinal):
        best=None
        ids=row["prompt"]
        for i,prompt in enumerate((ids,None)):
            if prompt is None:
                prompt=out["revision_prompt"]
            branches,aff=await self.generate(row,prompt,1,row["seed"]+i,at,f"{key}-r{i}",out,ordinal=ordinal)
            out["branches"].extend(branches)
            start=monotonic()
            value=(await self.verify(row,[branches[0]["text"]],aff,out,ordinal))[0]
            out["feedback_wait_ms"]+=(monotonic()-start)*1000
            if best is None or value>best[0]:
                best=(value,branches[0]["text"],len(branches[0]["token_ids"]))
            if i==0:
                out["revision_prompt"]=row["reviser"](branches[0]["text"],value)
        return best[1],best[2]

    async def request(self,row,at,i,tag):
        await asyncio.sleep(max(0.,at-monotonic()))
        ident=f"{tag}-{i}"
        out=dict(id=row["id"],task=row["task"],tag=ident,scheduled=at,sent=monotonic(),
                 input_tokens=len(row["prompt"]),prompt_sha256=prompt_hash(row["prompt"]),
                 status="FAILED",branches=[],generations=[],verifications=[],
                 feedback_wait_ms=0.,early_v_calls=0,verified=bool(self.v),seed=row["seed"],
                 speculations=[])
        try:
            fn={"bon":self.bon,"beam":self.beam,"revise":self.revise}[self.a.algorithm]
            text,winner=await fn(row,at,ident,out,i)
            answer=final_answer(text,self.a.thinking)
            correctness=[math_ok(final_answer(b["text"],self.a.thinking),row["answer"],False)
                         for b in out["branches"]]
            out.update(status="OK",answer=answer,correct=math_ok(answer,row["answer"],False),
                       selected_text=text,final_ms=(monotonic()-at)*1000,first_correct=correctness[0],
                       any_correct=any(correctness),
                       discarded_tokens=max(0,sum(len(b["token_ids"]) for b in out["branches"])-winner))
        except Exception as exc:
            out["error"]=str(exc)[:800]
        out["done"]=monotonic()
        return out


def chat(tokenizer,question,thinking):
    return tokenizer.apply_chat_template([{"role":"system","content":SYSTEM},
                                          {"role":"user","content":question}],
                                          add_generation_prompt=True,enable_thinking=thinking,
                                          tokenize=True,return_dict=False)


async def screen(a,ready,rows,verifier):
    endpoint=[(l["role"],l["url"]) for l in ready["lanes"]]
    rng=random.Random(a.arrival_seed)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=a.timeout),connector=aiohttp.TCPConnector(limit=0)
    ) as client:
        runner=Runner(a,ready["lanes"],client,verifier)
        if a.warm:
            warm=await asyncio.gather(*(runner.request(rows[-i-1],monotonic(),i,"warm"+uuid4().hex[:10])
                                       for i in range(a.warm)))
        else:
            warm=[]
        if runner.orphans:
            await asyncio.gather(*runner.orphans)
            runner.orphans.clear()
        metrics0=await metric_snapshot(client,endpoint)
        zero=monotonic()+.2
        at=zero
        jobs=[]
        ref=uuid4().hex[:12]
        for i,row in enumerate(rows):
            if i:
                at+=rng.expovariate(a.qps)
            jobs.append(runner.request(row,at,i,ref))
        outputs=await asyncio.gather(*jobs)
        if runner.orphans:
            await asyncio.gather(*runner.orphans)
        drain=monotonic()
        metrics1=await metric_snapshot(client,endpoint)
    optional_drain=max((q["finished"] for r in outputs for q in r["speculations"]
                        if "finished" in q),default=None)
    return dict(zero=zero,rows=outputs,metrics_before=metrics0,metrics_after=metrics1,
                server_work_drain=optional_drain,client_drained=drain,
                summary=remeasure(outputs,zero,len(ready["requested_gpus"]),optional_drain),
                warm=[dict(status=r["status"],error=r.get("error")) for r in warm])


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("ready","manifest","model","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--prm",type=Path)
    p.add_argument("--algorithm",choices=("bon","beam","revise"),default="bon")
    p.add_argument("--aggregate",choices=("last","min"),default="min")
    p.add_argument("--qps",type=float,default=1.)
    p.add_argument("--temperature",type=float,default=.6)
    p.add_argument("--timeout",type=float,default=240)
    for name,value in (("n",4),("max-tokens",768),("count",32),("offset",0),("step-tokens",160),
                       ("fanout",2),("rounds",4),("arrival-seed",873589),("warm",2)):
        p.add_argument("--"+name,type=int,default=value)
    p.add_argument("--spec-max-inflight",type=int,default=1)
    p.add_argument("--spec-decode-cap",type=int,default=4)
    p.add_argument("--lazy-v-token-budget",type=int,default=0)
    p.add_argument("--lazy-v-wait-ms",type=float,default=4.)
    for flag in ("overlap","thinking","share-across-rounds","finalize-unfinished","spec-beam"):
        p.add_argument("--"+flag,action="store_true")
    a=p.parse_args()
    if a.overlap and a.algorithm!="bon":
        p.error("Early verification is supported for completed Best-of-N branches only.")
    if a.spec_beam and (a.algorithm!="beam" or not a.share_across_rounds):
        p.error("Feedback speculation needs beam search and a common request cache salt.")
    if a.lazy_v_token_budget<0 or a.lazy_v_wait_ms<0:
        p.error("The verification batching budget and wait must be nonnegative.")
    ready=json.loads(a.ready.read_text())
    manifest=json.loads(a.manifest.read_text())
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    verifier=AutoTokenizer.from_pretrained(a.prm,local_files_only=True) if a.prm else None
    rows=manifest["rows"][a.offset:a.offset+a.count]
    if len(rows)!=a.count or (any(l["role"]=="v" for l in ready["lanes"]) and not verifier):
        p.error("Missing frozen prompts or verifier tokenizer.")
    for row in rows:
        row["prompt"]=chat(tok,row["question"],a.thinking)
        row["reviser"]=lambda text,value,q=row["question"]:chat(
            tok,f"{q}\n\nPrevious attempt:\n{text}\n\nVerifier score: {value:.4f}. Check the reasoning and revise.",
            a.thinking
        )
    start=time()
    data=asyncio.run(screen(a,ready,rows,verifier))
    data.update(scope="MEASURED_ONLINE_SCREEN",start_epoch=start,end_epoch=time(),
                client_sha256=sha(__file__),ready_sha256=sha(a.ready),manifest_sha256=sha(a.manifest),
                settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.out,"xt") as stream:
        json.dump(data,stream,separators=(",",":"))
    print(json.dumps(data["summary"]))


if __name__=="__main__":
    main()
