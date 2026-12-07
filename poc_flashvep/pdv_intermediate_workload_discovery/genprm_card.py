"""Run the public GenPRM model-card forward without executing generated code."""

import argparse
import asyncio
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from time import monotonic

import aiohttp
from transformers import AutoTokenizer

from ..pdv_capacity_aware_placement.optimizer import sha
from .trace_audit import distribution


JUDGMENT=re.compile(r"\\boxed\{\s*(yes|no)\s*\}",re.I)


def prompts(tok,rows):
    values=[]
    for row in rows:
        prefix=row["steps"] if row["label"]<0 else row["steps"][:row["label"]+1]
        user="Question: "+row["question"]+"\n\n"+"\n\n".join(prefix)
        messages=[
            dict(role="system",content="You are a math teacher. Your task is to review and critique the paragraphs in solution step by step."),
            dict(role="user",content=user)]
        ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=False)
        values.append((row,ids))
    return values


async def evaluate(args,tok,lane,rows):
    deck=prompts(tok,rows)
    records=[]
    groups=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as http:
        for i in range(0,len(deck),args.batch):
            group=deck[i:i+args.batch]
            inputs=[x[1] for x in group]
            if max(map(len,inputs))+args.budget>16384:
                raise ValueError("Model-card completion context would exceed the pinned Native limit.")
            req=dict(model="prm",prompt=inputs,temperature=.6,top_p=.95,top_k=20,
                     max_tokens=args.budget,repetition_penalty=1.,return_token_ids=True,seed=791145+i)
            begin=monotonic()
            async with http.post(lane["url"]+"/v1/completions",json=req) as reply:
                reply.raise_for_status()
                body=await reply.json()
            choices=sorted(body["choices"],key=lambda x:x["index"])
            groups.append(dict(start=begin,end=monotonic(),input_tokens=list(map(len,inputs)),
                               outputs=choices,usage=body["usage"]))
            for (r,_),x in zip(group,choices,strict=True):
                hits=JUDGMENT.findall(x["text"])
                vote=hits[-1].lower()=="yes" if hits else None
                records.append(dict(id=r["id"],problem_sha256=r["question_sha256"],label=r["label"],
                    valid=vote is not None,step_correct=vote==(r["label"]<0),vote=vote,
                    finish=x["finish_reason"],output_tokens=len(x["token_ids"])))
    return records,groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("ready","prm","manifest","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--budget",type=int,default=8192)
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    source=json.loads(a.manifest.read_text())["rows"][:a.count]
    if len(source)!=a.count:
        p.error("Use a declared ProcessBench cohort.")
    tok=AutoTokenizer.from_pretrained(a.prm,local_files_only=True)
    info=json.loads(a.ready.read_text())
    lane=next(x for x in info["lanes"] if x["role"]=="v")
    rs,group=asyncio.run(evaluate(a,tok,lane,source))
    result=dict(n=len(rs),valid=sum(r["valid"] for r in rs),exact_step=sum(r["step_correct"] for r in rs),
                finish=dict(Counter(r["finish"] for r in rs)),
                output_tokens=distribution([r["output_tokens"] for r in rs]))
    with gzip.open(a.out,"xt") as f:
        json.dump(dict(scope="NATIVE_FIXED_GENPRM_MODEL_CARD_SINGLE_PASS",budget=a.budget,
                revision=a.prm.name,manifest_sha256=sha(a.manifest),ready_sha256=sha(a.ready),
                summary=result,rows=rs,groups=group,caveat="No generated code is executed. This tests the "
                    "known last-step correctness in a prefix; it is not whole-trajectory first-error detection "
                    "or the complete multi-call GenPRM evaluator."),f,allow_nan=False)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
