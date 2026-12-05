"""Run native verifier quality checks on disjoint, human-labeled ProcessBench rows."""
import argparse
import asyncio
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic

import aiohttp
from transformers import AutoTokenizer

from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import qstats
from ..pd_verification_disaggregation.verify import encode, score
from .probe import write
from .verifiers import llemma_input, verify_other


async def measure(a,lane,tok,records):
    guard=asyncio.Semaphore(a.concurrent)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as http:
        async def one(r):
            async with guard:
                x=dict(id=r["id"],truth=r["label"],candidate_steps=len(r["steps"]))
                try:
                    if a.verifier in ("prm","llama"):
                        encode_text=llemma_input if a.verifier=="llama" else encode
                        ids=encode_text(tok,r["problem"],r["steps"])
                        if len(ids)>a.v_context:
                            raise ValueError("Context limit.")
                        scores=(await score(http,lane,[ids],[len(r["steps"])],x))[0]
                        x.update(scores=[p[1] for p in scores],
                                 guess=next((i for i,p in enumerate(scores) if p[1]<.5),-1))
                    else:
                        text="\n\n".join(r["steps"])
                        value=await verify_other(http,lane,tok,dict(task="math500",question=r["problem"]),[text],x,a)
                        flags=x["v_labels"][0]
                        x["scores"]=value
                        if len(flags)==len(r["steps"]) or "incorrect" in flags:
                            x["guess"]=next((i for i, f in enumerate(flags) if f=="incorrect"),-1)
                        else:
                            x.update(guess=None, incomplete=True)
                except Exception as exc:
                    x.update(guess=None,error=f"{type(exc).__name__}: {exc}"[:1000])
                return x
        start=monotonic()
        rows=await asyncio.gather(*(one(r) for r in records))
        duration=monotonic()-start
    error=[r for r in rows if r["truth"]!=-1]
    correct=[r for r in rows if r["truth"]==-1]
    a_error=mean(r["guess"]==r["truth"] for r in error)
    a_correct=mean(r["guess"]==-1 for r in correct)
    f1=(2*a_error*a_correct/(a_error+a_correct) if a_error+a_correct else 0.)
    return dict(evidence="CORRECTNESS_ONLY", rows=rows, duration_s=duration, count=len(rows),
                n_errors=len(error), n_fully_correct=len(correct), a_error=a_error, a_correct=a_correct,
                processbench_f1=f1, invalid=sum(r["guess"] is None for r in rows),
                batch_rpc_ms=qstats([(r["v_ready"]-r["v_submit"])*1000 for r in rows if "v_ready" in r]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("ready","source","model","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--concurrent",type=int,default=8)
    p.add_argument("--v-context",type=int,default=4096)
    p.add_argument("--v-max-tokens",type=int,default=4096)
    p.add_argument("--verifier",choices=("prm","llama","think"),required=True)
    a=p.parse_args()
    source=json.loads(a.source.read_text())
    rng=Random(817033)
    bad=rng.sample([r for r in source if r["label"]!=-1],a.count//2)
    good=rng.sample([r for r in source if r["label"]==-1],a.count-len(bad))
    rows=bad+good
    rng.shuffle(rows)
    lane=next(x for x in json.loads(a.ready.read_text())["lanes"] if x["role"]=="v")
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    data=asyncio.run(measure(a,lane,tok,rows))
    data.update(verifier=a.verifier,revision=a.model.name,input_sha256=sha(a.source),
                ready_sha256=sha(a.ready), pass_threshold=.5)
    write(a.out,data)


if __name__=="__main__":
    main()
