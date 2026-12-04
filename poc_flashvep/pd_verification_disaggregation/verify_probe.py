"""Measure native V calls on generated branches, outside the serving trace."""
from argparse import ArgumentParser
import asyncio
import gzip
import json
from pathlib import Path
from random import Random

import aiohttp
from transformers import AutoTokenizer

from ..pd_tts_salience_workload_reduction.bench import metric_snapshot
from ..pd_tts_salience_workload_reduction.serve import sha, write
from .verify import encode, make_steps, score


def samples(data,manifest,tok):
    questions={r["id"]:r["question"] for r in manifest["rows"]}
    out=[]
    for row in data["rows"]:
        if row["status"]!="OK":
            continue
        for b in row["branches"]:
            steps=make_steps(b["text"])
            q=questions[row["id"]]
            ids=encode(tok,q,steps)
            if len(ids)<=4096 and len(steps)>2:
                out.append((row["id"],b["index"],q,steps,ids))
    return sorted(out,key=lambda row:len(row[-1]))


async def measure(lane,pool,tok,repeats):
    out=[]
    rng=Random(779103)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as cli:
        await score(cli,lane,[pool[0][-1]],[len(pool[0][-2])],{})
        before=await metric_snapshot(cli,[("v",lane["url"])])
        regimes=("short","long")
        groups=dict(short=pool[:32],long=pool[-32:])
        if len(pool)<64:
            raise ValueError("The probe needs at least 64 eligible generated traces.")
        workload=[(regime,n,k) for regime in regimes for n in (1,4,8,16,32) for k in range(repeats)]
        rng.shuffle(workload)
        for regime,n,k in workload:
            picked=rng.sample(groups[regime],n)
            ids=[r[-1] for r in picked]
            info=dict(regime=regime,batch=n,repetition=k,source_ids=[[r[0],r[1]] for r in picked])
            await score(cli,lane,ids,[len(r[-2]) for r in picked],info)
            out.append(info)
        along=[]
        for req,branch,q,steps,full in pool[-8:]:
            mid=len(steps)//2
            prefix=encode(tok,q,steps[:mid])
            if len(prefix)<128:
                continue
            p,repeat,rec={},{},{}
            initial=(await score(cli,lane,[prefix],[mid],p))[0]
            next_=(await score(cli,lane,[full],[len(steps)],rec))[0]
            await score(cli,lane,[full],[len(steps)],repeat)
            err=max(abs(a-b) for x,y in zip(initial,next_[:mid],strict=True)
                    for a,b in zip(x,y,strict=True))
            along.append(dict(request=req,branch=branch,prefix=p,extended=rec,repeat=repeat,
                              literal_common_prefix=next((i for i,(x,y) in
                                enumerate(zip(prefix,full)) if x!=y),len(prefix)),
                              prefix_score_max_abs_error=err))
        after=await metric_snapshot(cli,[("v",lane["url"])])
    return dict(batch_calls=out,incremental_semantics=along,metrics_before=before,metrics_after=after)


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("ready","manifest","trace","prm","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--repeats",type=int,default=6)
    a=p.parse_args()
    lane=next(l for l in json.loads(a.ready.read_text())["lanes"] if l["role"]=="v")
    with gzip.open(a.trace,"rt") as src:
        data=json.load(src)
    tok=AutoTokenizer.from_pretrained(a.prm,local_files_only=True)
    result=asyncio.run(measure(lane,samples(data,json.loads(a.manifest.read_text()),tok),tok,a.repeats))
    result.update(scope="DIAGNOSTIC_NATIVE_API",trace_sha256=sha(a.trace),ready_sha256=sha(a.ready),
                  model_revision=a.prm.name)
    write(a.out,result)


if __name__=="__main__":
    main()
