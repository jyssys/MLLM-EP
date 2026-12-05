"""Bridge the pinned SPEX search coroutine to real native generator and verifier endpoints."""
import argparse
import asyncio
from collections import defaultdict
from contextvars import ContextVar
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic, time
from types import SimpleNamespace

import aiohttp
import yaml


context = ContextVar("request")
DRIVER = "6333f10f1ef9b637bd7e5accb7dcc6447a334ee4"


def percentile(values,p):
    if not values:
        return None
    v=sorted(values)
    j=(len(v)-1)*p
    i=int(j)
    return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(j-i)


class NativeBridge:
    def __init__(self,http,lanes,append_max_active=0):
        self.http=http
        self.roles={c:[l for l in lanes if l["role"] in r]
                    for c,r in (("p",("p",)),("d",("agg","d")),("v",("v",)))}
        self.outstanding=defaultdict(int)
        self.append_max_active=append_max_active

    def choose(self,role,idx):
        return min(self.roles[role], key=lambda lane:
                   (self.outstanding[lane["index"]],(lane["index"]-idx)%16))

    async def rpc(self,lane,path,body):
        async with self.http.post(lane["url"]+path,json=body) as r:
            if r.status!=200:
                raise RuntimeError(f"Native bridge HTTP {r.status}: {(await r.text())[:500]}")
            return await r.json()

    async def generate(self,text,base_url,max_step_tokens=None,stop=None,temperature=None,
                       forward_only=False,logits_require_id=None):
        r=context.get()
        k=len(r["calls"])
        item=dict(id=k,started=monotonic(),prompt_chars=len(text),role="v" if forward_only else "g")
        r["calls"].append(item)
        lane=self.choose("v" if forward_only else "d",r["idx"])
        idx=lane["index"]
        self.outstanding[idx]+=1
        item["gpu"]=lane["gpu"]
        try:
            if forward_only:
                if logits_require_id!=8094:
                    raise ValueError("The Llemma adapter supports delimiter 8094 only.")
                reply=await self.rpc(lane,"/pooling",
                    dict(model="prm",input=[text],task="token_classify",use_activation=True))
                probs=[x[1] for x in reply["data"][0]["data"]]
                item.update(scored=len(probs),usage=reply.get("usage"))
                return probs,{"scores":probs}
            # Stable relative to the individual search launch order. Live
            # speculation can change that order. Do not claim RNG equivalence.
            seed=int.from_bytes(hashlib.blake2b(f"{r['id']}:{k}:{text}".encode(),digest_size=4).digest(),"little")
            body=dict(model="poc",prompt=text,max_tokens=max_step_tokens or 256,
                      temperature=1.0 if temperature is None else temperature,stop=stop,
                      top_p=1.,top_k=-1,n=1,seed=seed,stream=True,stream_options={"include_usage":True},
                      return_token_ids=True,cache_salt=r["tag"])
            append_local=False
            if self.roles["p"] and self.append_max_active and self.outstanding[idx]<=self.append_max_active:
                prior=r["seen"].get(idx,{})
                append_local=any(n>=128 and text.startswith(prefix) for prefix,n in prior.items())
            item["append_local"]=append_local
            if self.roles["p"] and not append_local:
                pe=self.choose("p",r["idx"])
                item["p_submit"]=monotonic()
                self.outstanding[pe["index"]]+=1
                try:
                    x=await self.rpc(pe,"/v1/completions",dict(body,max_tokens=1,stream=False,
                          stream_options=None,stop=None,temperature=0.,ignore_eos=True,
                          kv_transfer_params={"do_remote_decode":True,"do_remote_prefill":False}))
                    remote=x.get("kv_transfer_params")
                    if not remote or not remote.get("do_remote_prefill"):
                        raise ValueError("NIXL did not publish a usable descriptor.")
                    body["kv_transfer_params"]=remote
                    item["p_ready"]=monotonic()
                    item["p_gpu"]=pe["gpu"]
                finally:
                    self.outstanding[pe["index"]]-=1
            output=""
            tokens=[]
            stamps=[]
            item.update(token_ids=tokens,times=stamps)
            item["d_submit"]=monotonic()
            async with self.http.post(lane["url"]+"/v1/completions",json=body) as response:
                if response.status!=200:
                    raise RuntimeError(f"Native generation HTTP {response.status}: {(await response.text())[:500]}")
                done=False
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    payload=line[5:].strip()
                    if payload==b"[DONE]":
                        done=True
                        break
                    data=json.loads(payload)
                    if data.get("usage"):
                        item["usage"]=data["usage"]
                    for token in data.get("choices",[]):
                        output+=token.get("text") or ""
                        vv=token.get("token_ids") or []
                        tokens.extend(vv)
                        stamps.extend([monotonic()]*len(vv))
                        if token.get("finish_reason"):
                            item["finish_reason"]=token["finish_reason"]
                if not done or len(tokens)!=item.get("usage",{}).get("completion_tokens"):
                    raise ValueError("Incomplete native SPEX generation receipt.")
            if self.append_max_active:
                # A completed prefix on this D lane is evidence of a
                # possible hit, not proof that the cache block is still live.
                r["seen"].setdefault(idx,{})[text]=item["usage"]["prompt_tokens"]
            item.update(token_ids=tokens,times=stamps)
            return output,{"completion_tokens":len(tokens)}
        except Exception as exc:
            item["error"]=f"{type(exc).__name__}: {exc}"[:1000]
            raise
        finally:
            item["ended"]=monotonic()
            self.outstanding[idx]-=1


async def bench(a,ready,problems,bfs,utils):
    params=yaml.safe_load((a.source/"hype-parameters/bfs.yaml").read_text())
    params.update(width=4,num_threads=4,speculative=a.speculative,early_termination=False,ets=False,
                  trace_dir=str(a.trace))
    utils.setup_inter_query_budget(params,SimpleNamespace(num_threads=4,width=4),"bfs")
    stub=SimpleNamespace(stream_executor=SimpleNamespace(backend=SimpleNamespace(base_url="native-g")))
    reward=SimpleNamespace(base_url="native-v")
    warm,problems=problems[-a.warm_count:],problems[:a.count]
    ref=f"spex-native-{time():.9f}"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as http:
        adapter=NativeBridge(http,ready["lanes"],a.append_max_active)
        utils.generate_async=bfs.generate_async=adapter.generate
        async def native_snapshot():
            async def one(lane):
                try:
                    async with http.get(lane["url"]+"/metrics",timeout=8) as reply:
                        reply.raise_for_status()
                        return dict(role=lane["role"],url=lane["url"],lines=[
                            ln for ln in (await reply.text()).splitlines() if ln.startswith("vllm:")
                            and ("nixl_" in ln or "prefix_cache_" in ln or "prompt_tokens_" in ln)])
                except (aiohttp.ClientError,asyncio.TimeoutError) as exc:
                    return dict(role=lane["role"],url=lane["url"],lines=[],error=str(exc))
            return await asyncio.gather(*(one(lane) for lane in ready["lanes"]))
        async def query(row,idx,at):
            await asyncio.sleep(max(0,at-monotonic()))
            r=dict(id=row["id"],idx=idx,tag=f"{ref}-{idx}",scheduled=at,sent=monotonic(),
                   calls=[],seen={},status="FAILED")
            token=context.set(r)
            try:
                correct=await asyncio.wait_for(
                    bfs._reward_guided_search(stub,idx,row["question"],row,params,reward,"min","majority",False,1.),
                    timeout=220)
                r.update(status="OK",correct=bool(correct))
            except Exception as exc:
                r["error"]=f"{type(exc).__name__}: {exc}"[:1000]
            finally:
                context.reset(token)
                r["done"]=monotonic()
            return {k:v for k,v in r.items() if k!="seen"}
        prepare_at=monotonic()
        # Distinct held-back prompts exercise concurrent native batch shapes.
        warm_results=await asyncio.gather(*(query(row,len(problems)+i,prepare_at+i*.12)
                                              for i,row in enumerate(warm)))
        before=await native_snapshot()
        rng=Random(a.arrival_seed)
        zero=at=monotonic()+.2
        jobs=[]
        for i,row in enumerate(problems):
            if i:
                at+=rng.expovariate(a.qps)
            jobs.append(query(row,i,at))
        outputs=await asyncio.gather(*jobs)
        after=await native_snapshot()
    coord=params.get("budget_coordinator")
    if coord is not None:
        utils.dump_global_request_log(coord,str(a.trace),num_threads=params["num_threads"],
                                     width=params["width"],speculative=a.speculative,algo="bfs")
    eligible=verified=correct=dec=rpc_failures=0
    spans=[]
    gaps=[]
    ttft=[]
    tpot=[]
    all_generation_tokens=0
    all_scoring_calls=0
    for r in outputs:
        v=[x for x in r["calls"] if x["role"]=="v"]
        gens=[x for x in r["calls"] if x.get("times")]
        times=[x["times"] for x in gens]
        passed=bool(times) and all((u[-1]-u[0])*1e3/(len(u)-1)<=33 and
            all((b-a)*1e3<=34 for a,b in zip(u,u[1:])) for u in times if len(u)>1)
        good=r.get("correct",False)
        v_ok=bool(v) and all(q.get("scored",0)>0 for q in v)
        all_generation_tokens+=sum(len(x.get("token_ids",[])) for x in r["calls"])
        all_scoring_calls+=len(v)
        rpc_failures+=sum("error" in x for x in r["calls"])
        finished=r["status"]=="OK"
        r.update(decode=passed,verified=v_ok)
        if finished:
            delay=r["done"]-r["scheduled"]
            spans.append(delay)
            gaps.extend((b-a)*1e3 for u in times for a,b in zip(u,u[1:]) if b>a)
            if times:
                ttft.append((min(u[0] for u in times)-r["scheduled"])*1e3)
                tpot.extend((u[-1]-u[0])*1e3/(len(u)-1) for u in times if len(u)>1)
            correct+=good
            verified+=v_ok
            dec+=passed
            eligible+=good and v_ok and passed and delay<=60 and min(u[0] for u in times)-r["scheduled"]<=5
    duration=max(r["done"] for r in outputs)-zero
    metrics=dict(offered=len(outputs),completed=len(spans),correct=correct,verified=verified,decode_pass=dec,
                 duration_s=duration,verified_goodput=eligible/duration,final_p95_s=percentile(spans,.95),
                 ttft_p95_ms=percentile(ttft,.95),tpot_p95_ms=percentile(tpot,.95),
                 tbt_p99_ms=percentile(gaps,.99),native_rpc_failures=rpc_failures,
                 local_append_calls=sum(x.get("append_local",False) for r in outputs for x in r["calls"]),
                 generated_tokens_observed=all_generation_tokens,verification_calls=all_scoring_calls)
    return dict(evidence="UPSTREAM_SEARCH_NATIVE_TRANSPORT_ADAPTATION",layout=ready["layout"],
                qps=a.qps,speculative=a.speculative,append_max_active=a.append_max_active,
                seed=a.arrival_seed,warm=("OK" if all(r["status"]=="OK" for r in warm_results) else "FAILED"),
                warm_count=a.warm_count,warm_receipts=[
                    dict(id=r["id"],status=r["status"],native_calls=len(r["calls"])) for r in warm_results],
                driver=DRIVER,zero=zero,rows=outputs,metrics=metrics,
                metrics_before=before,metrics_after=after)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","ready","manifest","trace","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--qps",type=float,default=.65)
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--warm-count",type=int,default=1)
    p.add_argument("--arrival-seed",type=int,default=74351)
    p.add_argument("--speculative",action="store_true")
    p.add_argument("--append-max-active",type=int,default=0,
                   help="Allow D-local appends with a known prior prefix and a bounded active request count.")
    a=p.parse_args()
    if a.append_max_active<0:
        p.error("Use a nonnegative append limit.")
    if a.count<1 or a.warm_count<1:
        p.error("Use positive measurement and warm-up counts.")
    revision=subprocess.check_output(["git","-C",str(a.source),"rev-parse","HEAD"],text=True).strip()
    if revision!=DRIVER:
        p.error("The source checkout does not match the pinned SPEX driver.")
    sys.path.insert(0,str(a.source))
    import bfs_async as bfs
    import utils
    rows=json.loads(a.manifest.read_text())["rows"]
    if (len(rows)<a.count+a.warm_count or
            set(r["id"] for r in rows[:a.count])&set(r["id"] for r in rows[-a.warm_count:])):
        p.error("Supply enough separate warm-up rows.")
    a.trace.mkdir(parents=True,exist_ok=False)
    data=asyncio.run(bench(a,json.loads(a.ready.read_text()),rows,bfs,utils))
    with gzip.open(a.out,"xt") as f:
        json.dump(data,f,separators=(",",":"))
    print(json.dumps(data["metrics"]),flush=True)


if __name__=="__main__":
    main()
