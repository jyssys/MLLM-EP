"""Screen the released R-PRM contract with Native HTTP on real step prefixes."""

import argparse
import asyncio
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
from time import monotonic

import aiohttp
from transformers import AutoTokenizer

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_capacity_aware_placement.plans import PAIRS, suite
from ..pdv_feedback_aware_placement.verifiers import think_score
from .processbench import summarize
from .trace_audit import distribution


PROMPT_SHA = "020647b468fd1fb0ecd955d349f1f2cbcc33477da09110c4a7ef85d5856865ca"
CUE = "Is the step correct (Yes/No)?"
FALLBACK = "\nBased on your analysis. Is the answer correct (Yes/No)?"
VERDICT_RESERVE = 32


def flatten(rows, template):
    return [(r["id"],j,template.format(r["question"],"\n".join(r["steps"][:j]),step))
            for r in rows for j,step in enumerate(r["steps"])]


async def fixed(a, rows, tpl, tok, url):
    inputs = flatten(rows,tpl)
    yes,no = [tok.encode(t,add_special_tokens=False)[0] for t in (" Yes"," No")]
    groups,answers = [],defaultdict(list)
    if yes==no:
        raise ValueError("Distinct Yes and No tokens are required.")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300.)) as http:
        async def post(payload):
            async with http.post(url+"/v1/completions",json=payload) as reply:
                reply.raise_for_status()
                return await reply.json()
        for pos in range(0,len(inputs),a.batch):
            batch = inputs[pos:pos+a.batch]
            prompt = [x[2].strip() for x in batch]
            start = monotonic()
            issued = {}
            v1,v2 = None,None
            try:
                lengths = list(map(len,tok(prompt)["input_ids"]))
                if max(lengths)+a.budget+VERDICT_RESERVE>a.context:
                    raise ValueError("The complete prefix and reserved verdict exceed the configured context.")
                v1 = await post(dict(model="prm",prompt=prompt,max_tokens=a.budget,
                    temperature=0.,top_p=.95,stop=["<|eot_id|>"],return_token_ids=True))
                issued["critique_ready"] = monotonic()
                choices = sorted(v1["choices"],key=lambda n:n["index"])
                texts = [x["text"] for x in choices]
                judged = [p+(c.split(CUE,1)[0]+CUE if CUE in c else c+FALLBACK)
                          for (_,_,p),c in zip(batch,texts,strict=True)]
                if max(map(len,tok(judged)["input_ids"]))+1>a.context:
                    raise ValueError("The decision input exceeds the measured Native context.")
                v2 = await post(dict(model="prm",prompt=judged,max_tokens=1,temperature=0.,
                    allowed_token_ids=[yes,no],logprobs=2,logprob_token_ids=[yes,no],return_tokens_as_token_ids=True))
                scores = [think_score(z,yes,no) for z in sorted(v2["choices"],key=lambda n:n["index"])]
                for (pid,j,_),choice,(score,n,_labels) in zip(batch,choices,scores,strict=True):
                    answers[pid].append(dict(step=j,p_yes=score if n else None,
                        finish=choice["finish_reason"],fallback=CUE not in choice["text"],
                        native_eos=choice["finish_reason"]=="stop" and choice.get("stop_reason") is None,
                        tokens=len(choice["token_ids"])))
            except (ValueError,RuntimeError,aiohttp.ClientError,TimeoutError) as err:
                issued["error"] = f"{type(err).__name__}: {err}"
            groups.append(dict(start=start,end=monotonic(),first_index=pos,count=len(batch),
                               inputs=batch,critique=v1,verdict=v2,**issued))
    out=[]
    for r in rows:
        n=len(r["steps"])
        found=sorted(answers[r["id"]],key=lambda x:x["step"])
        valid=len(found)==n and all(t["p_yes"] is not None for t in found)
        scores=[x["p_yes"] for x in found] if valid else []
        label=r["label"]
        gold=[True]*n if label==-1 else [True]*label+[False]
        first_error=next((j for j,x in enumerate(scores) if x<.5),-1) if valid else None
        out.append(dict(id=r["id"],problem_sha256=r["question_sha256"],label=label, valid_verdict=valid,
            first_error=first_error,exact=first_error==label,error_score=1-min(scores) if valid else None,
            cap=any(t["finish"]=="length" for t in found),output_tokens=sum(t["tokens"] for t in found),
            native_eos=len(found)==n and all(t["native_eos"] for t in found),
            step_prefix_evaluated=min(len(scores),len(gold)),
            step_prefix_correct=sum((x>=.5)==y for x,y in zip(scores,gold)),steps=found))
    return out,groups


def design():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--prompt",type=Path,required=True)
    p.add_argument("--prm",type=Path,required=True)
    p.add_argument("--budget",type=int,default=2048)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if sha(a.prompt)!=PROMPT_SHA:
        p.error("Use the exact released R-PRM prompt.")
    context=int(json.loads((a.prm/"config.json").read_text())["max_position_embeddings"])
    if not 0<a.budget<context-VERDICT_RESERVE:
        p.error("Reserve enough space for the full step prefix and verdict.")
    cfg=PAIRS["m2"].worker_args()
    cfg[cfg.index("--v-context")+1]=str(context)
    arm=dict(name="one_critique_per_step",manifest="process_olymp_screen",runner="rprm",
             args=["--prompt",str(a.prompt),"--count","24","--batch","12",
                   "--context",str(context),"--budget",str(a.budget)])
    save(a.out,suite("m2",{"v":"v"},[arm],port=a.port,settings={"v":cfg}))


def main():
    if sys.argv[1:2]==["design"]:
        sys.argv.pop(1)
        design()
        return
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("ready","prm","manifest","prompt","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--budget",type=int,default=2048)
    p.add_argument("--context",type=int,default=4096)
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    if sha(a.prompt)!=PROMPT_SHA:
        p.error("Use the exact released R-PRM prompt.")
    model_context=int(json.loads((a.prm/"config.json").read_text())["max_position_embeddings"])
    if not 0<a.budget+VERDICT_RESERVE<a.context<=model_context:
        p.error("The R-PRM probe must stay inside the released context limit.")
    rows=json.loads(a.manifest.read_text())["rows"][:a.count]
    if len(rows)!=a.count or not 0<a.batch<=32 or any(not r["steps"] or r["label"]>=len(r["steps"]) for r in rows):
        p.error("Use a full declared cohort and valid ProcessBench step labels.")
    info=json.loads(a.ready.read_text())
    v=next(l for l in info["lanes"] if l["role"]=="v")
    tok=AutoTokenizer.from_pretrained(a.prm,local_files_only=True)
    out,groups=asyncio.run(fixed(a,rows,a.prompt.read_text(),tok,v["url"]))
    summary=summarize(out)
    all_steps=[s for r in out for s in r["steps"]]
    summary.update(step_count=len(all_steps),step_finish=dict(Counter(s["finish"] for s in all_steps)),
                   fallback_steps=sum(s["fallback"] for s in all_steps),
                   native_eos_steps=sum(s["native_eos"] for s in all_steps),
                   step_critique_tokens=distribution([s["tokens"] for s in all_steps]))
    with gzip.open(a.out,"xt") as f:
        json.dump(dict(scope="NATIVE_FIXED_PROCESSBENCH_QUALITY_ONLY",rows=out,groups=groups,summary=summary,
            verifier="R-PRM-7B-DPO",mode="official_contract_single_critique",budget=a.budget,revision=a.prm.name,
            manifest_sha256=sha(a.manifest),ready_sha256=sha(a.ready),prompt_sha256=sha(a.prompt),
            context=a.context,caveat="Single greedy critique per step. Not the authors' default multi-critique evaluation. "
                   "Cold-wave wall time includes RPC and is not physical service time."),f,allow_nan=False)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
