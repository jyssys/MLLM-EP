"""Send an open-loop trace to the unchanged SPEX search coroutine."""
from argparse import ArgumentParser
import asyncio
import json
from pathlib import Path
from random import Random
import sys
from time import monotonic
from types import SimpleNamespace

import yaml


async def bench(a,bfs,utils):
    prompts,gold=bfs.get_prompts(SimpleNamespace(input_path=str(a.source/"math500.jsonl")))
    params=yaml.safe_load((a.source/"hype-parameters/bfs.yaml").read_text())
    params.update(width=4,num_threads=4,speculative=a.speculative,early_termination=False,ets=False,
                  trace_dir=str(a.out/"trace"))
    args=SimpleNamespace(num_threads=4,width=4)
    utils.setup_inter_query_budget(params,args,"bfs")
    frontend=SimpleNamespace(stream_executor=SimpleNamespace(backend=SimpleNamespace(base_url=a.policy)))
    reward=bfs.RuntimeEndpoint(a.reward)
    rng=Random(a.arrival_seed)
    async def solve(i,when):
        await asyncio.sleep(max(0.,when-monotonic()))
        receipt=dict(i=i,scheduled=when,sent=monotonic(),status="FAILED")
        try:
            correct=await asyncio.wait_for(
                bfs._reward_guided_search(frontend,i,prompts[i],gold[i],params,reward,"min","majority",False,1.),
                timeout=240)
            receipt.update(status="OK",correct=bool(correct))
        except Exception as exc:
            receipt["error"]=str(exc)[:400]
        receipt["done"]=monotonic()
        return receipt
    warm=[await solve(len(prompts)-1,monotonic())]
    zero=monotonic()+.2
    now=zero
    jobs=[]
    for i in range(a.count):
        if i:
            now+=rng.expovariate(a.qps)
        jobs.append(solve(a.offset+i,now))
    rows=await asyncio.gather(*jobs)
    budget=params["budget_coordinator"]
    return dict(rows=rows,zero=zero,warm=warm,duration=max(r["done"] for r in rows)-zero,
                controls=dict(speculative=a.speculative,arrival_seed=a.arrival_seed,offset=a.offset,
                              num_offered=a.count,nominal_qps=a.qps),
                scope="UPSTREAM_SPEX_OPEN_LOOP_COROUTINE_NONSTREAMING",
                budget=budget.stats() if budget else None,
                api_calls=budget.request_log if budget else [])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--policy",required=True)
    p.add_argument("--reward",required=True)
    p.add_argument("--speculative",action="store_true")
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--offset",type=int,default=32)
    p.add_argument("--arrival-seed",type=int,default=90145)
    p.add_argument("--qps",type=float,default=.55)
    a=p.parse_args()
    sys.path.insert(0,str(a.source))
    import bfs_async
    import utils
    evidence=asyncio.run(bench(a,bfs_async,utils))
    with (a.out/"openloop_trace.json").open("x") as f:
        json.dump(evidence,f,indent=2)
        f.write("\n")
    print("OPEN_LOOP_RESULTS",sum(r.get("correct",False) for r in evidence["rows"]),
          a.count,evidence["duration"],flush=True)


if __name__=="__main__":
    main()
