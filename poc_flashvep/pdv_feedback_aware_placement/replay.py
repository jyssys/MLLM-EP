"""Hold native calls fixed and remove only the verification-to-selection barriers."""
import asyncio
import gzip
import json
from pathlib import Path
from random import Random
from time import monotonic, time
from uuid import uuid4

import aiohttp

from ..pd_tts_salience_workload_reduction.bench import metric_snapshot, prompt_hash
from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import qstats, remeasure
from .probe import load
from .run import Search, event, parser


def error_receipt(exc):
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(error_receipt(child) for child in exc.exceptions)
    return f"{type(exc).__name__}: {exc}"


def recipe(source, edges):
    ordered = {}
    previous_v=None
    for item in source["dag"]:
        if item["id"] == "answer":
            continue
        parents = item["parents"]
        remove=edges in ("unblocked","g-overlap-only") or (edges=="alternate" and item.get("round",0)%2==0)
        if remove and item["phase"] == "controller" and item["id"].startswith("s"):
            # Keep actual reasoning operands. Only remove the score edge.
            parents = list(dict.fromkeys(p for v in parents for p in ordered[v]["parents"]))
        if item["phase"]=="verification":
            if edges=="g-overlap-only" and previous_v is not None and previous_v not in parents:
                parents=[*parents,previous_v]
            previous_v=item["id"]
        copied = dict(item, parents=parents)
        if any(parent not in ordered for parent in parents):
            raise ValueError("Expected source events in dependency order.")
        ordered[item["id"]] = copied
    return ordered


async def frozen_think(s,out,item,ordinal):
    """Serve exactly the recorded V lengths; do not substitute replayed scores."""
    e=event(out,item["id"],item["parents"],phase="verification",round=item["round"],
            branches=item["branches"],blocking=False,v_type="think")
    out["verifications"].append(e)
    lane=s.choose(s.v,ordinal)
    idx=lane["index"]
    inputs=item["inputs"]
    lengths=item["v_critique_output_lengths"]
    verdicts=item["v_verdict_inputs"]
    e.update(v_prepare=monotonic(),inputs=inputs,input_tokens=list(map(len,inputs)),num_inputs=len(inputs),
             step_counts=item["step_counts"],v_gpu=lane["gpu"],verifier_index=idx,
             v_verdict_inputs=verdicts,v_verdict_input_tokens=list(map(len,verdicts)),
             v_critique_output_lengths=lengths,v_physical_http_calls=0,v_request_bytes=0,v_response_bytes=0)
    async def call(seq,n,**extra):
        payload=dict(model="prm",prompt=seq,max_tokens=n,temperature=0.,ignore_eos=True,
                     cache_salt=out["tag"],**extra)
        e["v_physical_http_calls"]+=1
        e["v_request_bytes"]+=len(json.dumps(payload).encode())
        async with s.http.post(lane["url"]+"/v1/completions",json=payload) as reply:
            if reply.status!=200:
                raise RuntimeError(f"Frozen V HTTP {reply.status}: {(await reply.text())[:750]}")
            raw=await reply.read()
        e["v_response_bytes"]+=len(raw)
        if json.loads(raw)["usage"]["completion_tokens"]!=n:
            raise ValueError("Native V did not execute the frozen decode length.")
        return n
    async def batch(prompts,sizes,**extra):
        async with asyncio.TaskGroup() as group:
            jobs=[group.create_task(call(p,n,**extra)) for p,n in zip(prompts,sizes,strict=True)]
        return [job.result() for job in jobs]
    s.active[idx]+=len(inputs)
    try:
        e["v_submit"]=monotonic()
        first=await batch(inputs,lengths)
        e["v_verdict_submit"]=monotonic()
        second=await batch(verdicts,[1]*len(verdicts),allowed_token_ids=item["v_verdict_allowed_ids"])
        e.update(v_ready=monotonic(),ended=monotonic(),v_output_tokens=sum(first)+sum(second))
    finally:
        s.active[idx]-=len(inputs)


async def request(s, old, at, ordinal, tag, edges):
    await asyncio.sleep(max(0,at-monotonic()))
    out = dict(id=old["id"], task=old["task"], tag=f"{tag}-{ordinal}", scheduled=at, sent=monotonic(),
               status="FAILED", branches=[], generations=[], verifications=[], dag=[], feedback_wait_ms=0.,
               early_v_calls=0, discarded_tokens=0, verified=False, first_correct=False, any_correct=False,
               correct=False, input_tokens=old["input_tokens"])
    plan = recipe(old, edges)
    tasks = {}
    row = {"task":old["task"], "question":"All model inputs are frozen in the source trace."}

    async def execute(item):
        for parent in item["parents"]:
            await tasks[parent]
        k = item["id"]
        if item["phase"] == "generation":
            node = dict(id=item["parent_branch"], ids=[], text="", group=k, finished=False)
            # Split native n into fixed-length individual emissions in both replay arms.
            # Live n, actual generation quality, and step score feedback are not reproduced.
            await asyncio.gather(*(s.generation(dict(row, prompt=item["prompt"]), node,
                n=1, seed=item["seed"]+j, out=out, name=f"{k}-fixed{j}", round_id=item["round"],
                step=False, fixed_length=length, parents=item["parents"], ordinal=ordinal+j)
                for j, length in enumerate(item["output_lengths"])))
        elif item["phase"] == "verification":
            if s.a.verifier=="think":
                await frozen_think(s,out,item,ordinal)
            else:
                g = [dict(id=b, group=b.rsplit(".", 1)[0], text="", ids=[]) for b in item["branches"]]
                await s.verification(row,g,out,k,item["round"],ordinal,False,fixed=item)
        else:
            mark=event(out,k,item["parents"],phase="controller",round=item["round"])
            mark["ended"]=monotonic()
    try:
        async with asyncio.timeout(s.a.request_timeout):
            for node in plan.values():
                tasks[node["id"]] = asyncio.create_task(execute(node))
            await asyncio.gather(*tasks.values())
        out.update(status="OK", final_ms=(monotonic()-at)*1e3)
    except Exception as exc:
        out["error"] = error_receipt(exc)[:1200]
    finally:
        for t in tasks.values():
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        out["done"]=monotonic()
    return out


def exact_work(data):
    g = [x for row in data for x in row["generations"]]
    v = [x for row in data for x in row["verifications"]]
    gen_shapes=sorted((prompt_hash(x["prompt"]),tuple(x.get("output_lengths",[]))) for x in g)
    verifier_groups=sorted((tuple(zip(map(prompt_hash,x.get("inputs",[])),x.get("step_counts",[]),strict=True)),
                            tuple(x.get("v_critique_output_lengths",[])),
                            tuple(map(prompt_hash,x.get("v_verdict_inputs",[])))) for x in v)
    return dict(g_calls=len(g), d_tokens=sum(sum(x.get("output_lengths", [])) for x in g),
                generator_input_tokens=sum(x["input_tokens"] for x in g),
                generation_input_hash=prompt_hash(sorted(prompt_hash(x["prompt"]) for x in g)),
                generator_shape_hash=prompt_hash(gen_shapes),
                v_calls=len(v), v_candidates=sum(x.get("num_inputs",0) for x in v),
                v_tokens=sum(sum(x.get("input_tokens",[]))+sum(x.get("v_verdict_input_tokens",[])) for x in v),
                v_output_tokens=sum(x.get("v_output_tokens",0) for x in v),
                v_physical_http_calls=sum(x.get("v_physical_http_calls",1) for x in v),
                v_group_shape_hash=prompt_hash(verifier_groups),
                v_input_hash=prompt_hash(sorted(prompt_hash(t) for x in v for t in x.get("inputs",[]))))


async def replay(a, ready, traces, warm_traces):
    rng = Random(a.arrival_seed)
    endpoints = [(l["role"], l["url"]) for l in ready["lanes"]]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=a.request_timeout),
                                     connector=aiohttp.TCPConnector(limit=0)) as http:
        s = Search(a, ready["lanes"], http, None)
        ref = uuid4().hex[:12]
        warm = await asyncio.gather(*(request(s,r,monotonic(),i,ref+"-warm","blocking")
                                      for i,r in enumerate(warm_traces)))
        failures=[(r["id"],r.get("error")) for r in warm if r["status"]!="OK"]
        if failures:
            raise RuntimeError(f"Warm replay failed for {failures}.")
        before = await metric_snapshot(http,endpoints)
        zero = monotonic()+.25
        offsets = [0.]
        for _ in traces[1:]:
            offsets.append(offsets[-1]+rng.expovariate(a.qps))
        rows = await asyncio.gather(*(request(s,r,zero+offsets[i],i,ref,a.edges) for i,r in enumerate(traces)))
        after = await metric_snapshot(http,endpoints)
    summary = remeasure(rows,zero,len(ready["requested_gpus"]))
    summary["fixed_work"] = exact_work(rows)
    return dict(zero=zero, offsets_s=offsets, summary=summary, rows=rows,
                metrics_before=before, metrics_after=after,
                warm=[dict(id=r["id"],status=r["status"]) for r in warm])


def completed_searches(data,verifier="prm"):
    def matches(x):
        if verifier=="prm":
            return x.get("v_type","prm")=="prm"
        ls=x.get("v_critique_output_lengths",[])
        return bool(ls and all(n>0 for n in ls) and
                    len(ls)==len(x.get("inputs",[]))==len(x.get("v_verdict_inputs",[])) and
                    len(x.get("v_verdict_allowed_ids",[]))==2 and
                    x.get("v_verdict_usage",{}).get("completion_tokens")==len(ls))
    return [r for r in data["rows"] if r["status"]=="OK" and r["verifications"]
            and any(x["blocking"] for x in r["verifications"]) and all(matches(x) for x in r["verifications"])]


def main():
    p = parser()
    p.description = __doc__
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--warm-replay-source",type=Path)
    p.add_argument("--edges",choices=("blocking","alternate","g-overlap-only","unblocked"),required=True)
    a=p.parse_args()
    if a.verifier not in ("prm","think"):
        p.error("Use scoring PRM or a source with exact two-call ThinkPRM receipts.")
    ready=json.loads(a.ready.read_text())
    source=load(a.source)
    rows=completed_searches(source,a.verifier)[a.offset:a.offset+a.count]
    if len(rows)!=a.count:
        p.error(f"Require {a.count} eligible completed stepwise searches. Found {len(rows)}.")
    warm=[]
    if a.warm_replay_source:
        warm=completed_searches(load(a.warm_replay_source),a.verifier)[:a.warm]
        if len(warm)!=a.warm or {r["id"] for r in rows} & {r["id"] for r in warm}:
            p.error("Use a large enough warm replay with disjoint problem IDs.")
    began=time()
    data=asyncio.run(replay(a,ready,rows,warm))
    data.update(scope="MEASURED_NATIVE_CONTROLLED_REPLAY", start_epoch=began, end_epoch=time(),
                source_sha256=sha(a.source), ready_sha256=sha(a.ready),
                warm_source_sha256=sha(a.warm_replay_source) if a.warm_replay_source else None,
                settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                observed_work_only=True)
    with gzip.open(a.out,"xt") as f:
        json.dump(data,f,separators=(",",":"))
    print(json.dumps(data["summary"]), flush=True)


if __name__ == "__main__":
    main()
