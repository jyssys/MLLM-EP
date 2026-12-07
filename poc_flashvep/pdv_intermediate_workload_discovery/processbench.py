"""Compare first-error quality and critique cost on a fixed native cohort."""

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

from ..pd_verification_disaggregation.verify import encode, score
from ..pdv_capacity_aware_placement.evaluate import pct
from ..pdv_capacity_aware_placement.optimizer import sha
from .think_contract import MODES, natural_verify, steps_prompt, verify


def summarize(rows):
    candidates=[r for r in rows if r["valid_verdict"]]
    cm=Counter((r["label"]!=-1,r["error_score"]>=.5) for r in candidates)
    pos=[r["error_score"] for r in candidates if r["label"]>=0]
    neg=[r["error_score"] for r in candidates if r["label"]<0]
    auc=sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg)) if pos and neg else None
    tp,fp,fn=cm[True,True],cm[False,True],cm[True,False]
    return dict(offered=len(rows),valid_verdict=len(candidates),first_error_exact=sum(r["exact"] for r in rows),
                parseable_first_error=sum(r["first_error"] is not None for r in rows),
                binary_correct=sum((r["error_score"]>=.5)==(r["label"]>=0) for r in candidates),
                cap_count=sum(r.get("cap",False) for r in rows),
                natural_eos=sum(r.get("native_eos",False) for r in rows),
                step_prefix_covered=sum(r.get("step_prefix_evaluated",0) for r in rows),
                step_prefix_correct=sum(r.get("step_prefix_correct",0) for r in rows),
                auroc_valid_only=auc,f1_valid_only=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                tp=tp,fp=fp,fn=fn,tn=cm[False,False],
                median_generation_tokens=pct([r["output_tokens"] for r in rows if r.get("output_tokens") is not None],.5))


def result(row, p, labels, group, i, mode, budget):
    n=len(row["steps"])
    err=next((i for i,x in enumerate(labels[:n]) if x=="incorrect"),None)
    if err is None and len(labels)>=n:
        err=-1
    elif err is None:
        err=None
    out_index=group.get("v_critique_output_lengths",[])
    length=out_index[i] if i<len(out_index) else None
    flags=group.get("v_native_finish",[])
    natural=mode in ("natural","concise")
    cap=(flags[i]=="length" if natural and i<len(flags) else (
        length is not None and mode in ("legacy_forced","aligned_forced") and length>=budget-10))
    eos=natural and i<len(flags) and flags[i]=="stop" and group.get("v_native_stop_reasons",[None]*len(flags))[i] is None
    # ProcessBench guarantees that the prefix before the first error is
    # correct. The correctness of later steps is not provided.
    gold=[True]*n if row["label"]==-1 else [True]*row["label"]+[False]
    known=list(zip(labels,gold))
    return dict(id=row["id"],problem_sha256=row["question_sha256"],label=row["label"],first_error=err,
                exact=err==row["label"],valid_verdict=p>=0,error_score=1-p if p>=0 else None,
                output_tokens=length,cap=cap,native_eos=eos,labels=labels,
                step_prefix_evaluated=len(known),step_prefix_correct=sum((s=="correct")==g for s,g in known))


async def bench(args,rows,lane,tok):
    settings=SimpleNamespace(verifier=args.verifier,think_mode=args.mode,v_context=args.context,
                             v_max_tokens=args.budget,think_forced_decision=args.mode.endswith("forced"))
    requests=[]
    results=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=args.timeout)) as http:
        for i in range(0,len(rows),args.batch):
            part=rows[i:i+args.batch]
            receipt={}
            t=monotonic()
            for r in part:
                if not r["steps"] or r["label"]>=len(r["steps"]):
                    raise ValueError("A declared fixed verification trajectory has invalid labels.")
            # Every raw output is retained even when the model failed to
            # produce a verdict at this registered short budget.
            try:
                if args.verifier=="prm":
                    vals=await score(http,lane,[encode(tok,r["question"],r["steps"]) for r in part],
                                     [len(r["steps"]) for r in part],receipt)
                    pair=[(min(ps),["correct" if p>=.5 else "incorrect" for p in ps])
                          for ps in ([x[1] for x in group] for group in vals)]
                else:
                    inputs=[steps_prompt(tok,r["question"],r["steps"],concise=args.mode=="concise")
                            for r in part]
                    if args.mode=="legacy_forced":
                        from ..pdv_feedback_aware_placement.verifiers import think_input
                        inputs=[think_input(tok,dict(r,task="math"),"\n\n".join(r["steps"])) for r in part]
                    if args.mode in ("natural","concise"):
                        ps=await natural_verify(http,lane,tok,settings,receipt,inputs,
                                                [len(r["steps"]) for r in part])
                    else:
                        ps=await verify(http,lane,tok,part[0],["\n\n".join(r["steps"]) for r in part],
                                        receipt,settings,dict(inputs=inputs))
                    pair=list(zip(ps,receipt["v_labels"],strict=True))
                for j,(r,(p,labels)) in enumerate(zip(part,pair,strict=True)):
                    results.append(result(r,p,labels,receipt,j,args.mode,args.budget))
            except (ValueError,TimeoutError,aiohttp.ClientError,RuntimeError) as e:
                receipt["error"]=f"{type(e).__name__}: {str(e)[:400]}"
                results.extend(result(r,-1.,[],{},0,args.mode,args.budget) for r in part)
            requests.append(dict(receipt,first_index=i,count=len(part),wall_s=monotonic()-t))
    return results,requests


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("ready","prm","manifest","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--mode",choices=MODES,default="natural")
    p.add_argument("--verifier",choices=("think","prm"),required=True)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--budget",type=int,default=4096)
    p.add_argument("--context",type=int,default=8192)
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--timeout",type=float,default=180.)
    a=p.parse_args()
    rows=json.loads(a.manifest.read_text())["rows"][:a.count]
    if len(rows)!=a.count or not 0<a.batch<=32 or not 10<a.budget<=a.context:
        p.error("Invalid declared bench count or budget.")
    ready=json.loads(a.ready.read_text())
    lane=next(k for k in ready["lanes"] if k["role"]=="v")
    tok=AutoTokenizer.from_pretrained(a.prm,local_files_only=True)
    results,requests=asyncio.run(bench(a,rows,lane,tok))
    summary=summarize(results)
    with gzip.open(a.out,"xt") as f:
        json.dump(dict(scope="NATIVE_FIXED_PROCESSBENCH_QUALITY_ONLY",summary=summary,rows=results,groups=requests,
                       mode=a.mode,budget=a.budget,revision=a.prm.name,verifier=a.verifier,
                       manifest_sha256=sha(a.manifest),ready_sha256=sha(a.ready)),f,allow_nan=False)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
