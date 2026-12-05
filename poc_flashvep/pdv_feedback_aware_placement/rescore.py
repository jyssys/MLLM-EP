"""Rescore frozen native generator outputs. This is not live end-to-end serving."""
import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic

import aiohttp
from transformers import AutoTokenizer

from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import qstats
from ..pd_verification_disaggregation.verify import score
from .probe import load, write
from .run import grade
from .verifiers import llemma_input, llemma_steps


async def rerank(a, tok, lane, rows, prompts):
    guard=asyncio.Semaphore(a.concurrent)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as http:
        async def one(r):
            out=dict(id=r["id"],verified=False)
            async with guard:
                prompt=prompts[r["id"]]
                try:
                    texts=[x["text"] for x in r["branches"]]
                    steps=[llemma_steps(t) for t in texts]
                    inputs=[llemma_input(tok,prompt["question"],s) for s in steps]
                    out["words"]=[len(t.split()) for t in texts]
                    values=await score(http,lane,inputs,[len(s) for s in steps],out)
                    ranks=[min(p[1] for p in seq) for seq in values]
                    answers=[grade(t,prompt,False)[1] for t in texts]
                    i=max(range(len(ranks)),key=ranks.__getitem__)
                    out.update(winner=i, correct=answers[i], first=answers[0], any_correct=any(answers),
                               ranks=ranks, verified=True, full_scores=values)
                except Exception as exc:
                    out["error"]=f"{type(exc).__name__}: {exc}"[:1000]
            return out
        start=monotonic()
        data=await asyncio.gather(*(one(x) for x in rows))
        span=monotonic()-start
    return dict(rows=data, calls=len(data), duration_s=span, success=sum(x["verified"] for x in data),
                correct=sum(x.get("correct",False) for x in data), first=sum(x.get("first",False) for x in data),
                any_correct=sum(x.get("any_correct",False) for x in data),
                v_http_ms=qstats([(x["v_ready"]-x["v_submit"])*1e3 for x in data if "v_ready" in x]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("ready","trace","manifest","model","out"):
        p.add_argument("--"+opt,type=Path,required=True)
    p.add_argument("--concurrent",type=int,default=4)
    a=p.parse_args()
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    lane=next(x for x in json.loads(a.ready.read_text())["lanes"] if x["role"]=="v")
    rows=load(a.trace)["rows"]
    refs={r["id"]:r for r in json.loads(a.manifest.read_text())["rows"]}
    result=asyncio.run(rerank(a,tok,lane,rows,refs))
    result.update(evidence="CORRECTNESS_ONLY_FROZEN_GENERATION",verifier=a.model.name,
                  trace_sha256=sha(a.trace),manifest_sha256=sha(a.manifest),ready_sha256=sha(a.ready))
    write(a.out,result)

if __name__=="__main__":
    main()
