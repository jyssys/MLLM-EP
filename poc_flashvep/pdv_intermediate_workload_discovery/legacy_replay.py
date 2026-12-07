"""Test the ThinkPRM prompt and completion contract on the same archived candidates."""

import argparse
import asyncio
from collections import Counter
import gzip
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import aiohttp
from transformers import AutoTokenizer

from ..pd_verification_disaggregation.verify import make_steps
from ..pdv_capacity_aware_placement.evaluate import pct
from ..pdv_capacity_aware_placement.optimizer import save, sha
from .think_contract import natural_verify, steps_prompt, verify


def pack(raw,manifest,n):
    prompts={r["id"]:r["question"] for r in json.loads(manifest.read_text())["rows"]}
    result=[]
    for row in raw["rows"]:
        nodes={"root":""}
        for b in row["branches"]:
            nodes[b["id"]]=nodes[b["parent_id"]]+b["text"]
        for group in row["verifications"]:
            if "v_outputs" not in group:
                continue
            slot=0
            branch=group["branches"][slot]
            result.append(dict(id=row["id"],branch=branch,question=prompts[row["id"]],
                trajectory=nodes[branch],archived_input=group["inputs"][slot],
                archived_critique_tokens=group["v_critique_output_lengths"][slot],
                archived_score=group["scores"][slot],archived_round=group["round"]))
            if len(result)>=n:
                return result
    return result


async def run(lane,tok,data,budget,width):
    out=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as http:
        for mode in ("legacy_forced","aligned_forced","natural"):
            receipts=[]
            vals=[]
            settings=SimpleNamespace(verifier="think",think_mode=mode,v_context=8192,
                   v_max_tokens=budget,think_forced_decision=mode.endswith("forced"))
            for i in range(0,len(data),width):
                group=data[i:i+width]
                steps=[make_steps(x["trajectory"]) for x in group]
                texts=[x["trajectory"] for x in group]
                inputs=[x["archived_input"] for x in group] if mode=="legacy_forced" else [
                    steps_prompt(tok,x["question"],st) for x,st in zip(group,steps,strict=True)]
                trace={}
                start=monotonic()
                if mode=="natural":
                    y=await natural_verify(http,lane,tok,settings,trace,inputs,list(map(len,steps)))
                else:
                    y=await verify(http,lane,tok,dict(question=group[0]["question"],task="math"),
                                   texts,trace,settings,dict(inputs=inputs))
                lengths=trace["v_critique_output_lengths"]
                for x,score,length in zip(group,y,lengths,strict=True):
                    vals.append(dict(id=x["id"],branch=x["branch"],score=score,n=length,
                                     archived_n=x["archived_critique_tokens"]))
                receipts.append(dict(trace,wall_s=monotonic()-start))
            caps=sum(r["v_finish_reasons"].get("length",0) for r in receipts)
            out.append(dict(mode=mode,valid=sum(r["score"]>=0 for r in vals),caps=caps,n=len(vals),
                output_p50=pct([x["n"] for x in vals],.5),output_p95=pct([x["n"] for x in vals],.95),
                group_wall_p50=pct([r["wall_s"] for r in receipts],.5),rows=vals,groups=receipts))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","manifest","ready","prm","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--budget",type=int,default=4096)
    a=p.parse_args()
    with gzip.open(a.archive,"rt") as f:
        raw=json.load(f)
    if raw["manifest_sha256"]!=sha(a.manifest):
        p.error("The original candidate prompts do not match the fixed source manifest.")
    ready=json.loads(a.ready.read_text())
    if ready["prm_snapshot"]!=Path(raw["settings"]["prm"]).name:
        p.error("Fixed format replay requires the same verifier checkpoint.")
    lane=next(x for x in ready["lanes"] if x["role"]=="v")
    tok=AutoTokenizer.from_pretrained(a.prm,local_files_only=True)
    data=pack(raw,a.manifest,a.count)
    results=asyncio.run(run(lane,tok,data,a.budget,a.batch))
    save(a.out,dict(scope="FIXED_REPLAY_CONTRACT_COST",source_sha256=sha(a.archive),
        ready_sha256=sha(a.ready),selection="First candidate in chronological verification group order",
        candidates=len(data),starts=1,results=results,
        caveat="Do not infer quality from this fixed replay; old trajectories have no ProcessBench labels."))
    print(json.dumps([{k:v for k,v in q.items() if k not in ("rows","groups")} for q in results]),flush=True)


if __name__=="__main__":
    main()
