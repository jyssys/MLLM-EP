"""Replay real first-step inputs to test native Batch Invariance in isolation."""

import argparse
import asyncio
import gzip
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import aiohttp

from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import Runner
from .probe import load
from .run import parser


def first_inputs(data, limit):
    cases = []
    for r in data["rows"]:
        if r["status"] != "OK":
            continue
        roots = [g for g in r["generations"] if g["round"]==0 and g["parent_branch"]=="root"]
        if len(roots)!=1 or len(roots[0]["branches"])!=2:
            raise ValueError(f"Expected one n=2 first expansion for {r['id']}.")
        g = roots[0]
        cases.append(dict(id=r["id"],prompt=g["prompt"],seed=g["seed"],
                          max_tokens=min(data["settings"]["step_tokens"], data["settings"]["context"]-len(g["prompt"])-1),
                          temperature=data["settings"]["temperature"]))
        if len(cases)==limit:
            return cases
    raise ValueError("Not enough completed source inputs.")


async def run(a, lane, cohorts):
    tag = uuid4().hex
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as http:
        runner=Runner(a,[lane],http,None)

        async def execute(case, label, i):
            ident=f"{tag}-{label}-{i}"
            body={k:case[k] for k in ("prompt","seed","max_tokens","temperature")}
            body.update(model="poc", n=2, top_p=.95, top_k=20, stream=True, return_token_ids=True,
                        stream_options={"include_usage":True}, cache_salt=ident,
                        stop=["\n\n"], include_stop_str_in_output=True)
            trace={}
            try:
                start=monotonic()
                branches=await runner.emit(lane,body,0,start,ident,trace)
                if len(branches)!=2:
                    raise ValueError("Incomplete n=2 native response.")
                return dict(id=case["id"],branches=[{k:b[k] for k in ("seed","token_ids","finish_reason","stop_reason")}
                                                  for b in branches],emission=trace)
            except (ValueError, RuntimeError, TimeoutError, aiohttp.ClientError) as exc:
                return dict(id=case["id"],error=f"{type(exc).__name__}: {exc}",emission=trace)

        async def wave(xs, label, width):
            rows=[]
            for start in range(0,len(xs),width):
                rows.extend(await asyncio.gather(*(execute(c,label,i) for i,c in
                             enumerate(xs[start:start+width],start=start))))
            return rows

        warm=await wave([c for _,xs in cohorts for c in xs[:4]],"warm",8)
        if any("error" in r for r in warm):
            raise RuntimeError(f"Warm probe failed: {[r['error'] for r in warm if 'error' in r]}.")
        results=[]
        for label,xs in cohorts:
            modes={}
            for width in ([8,1] if a.reverse_waves else [1,8]):
                modes[width]=await wave(xs,f"{label}-{width}",width)
            pairs=list(zip(modes[1],modes[8],strict=True))
            complete=[(x,y) for x,y in pairs if "branches" in x and "branches" in y]
            matches=sum(xb==yb for x,y in complete for xb,yb in zip(x["branches"],y["branches"],strict=True))
            results.append(dict(cohort=label,planned=len(xs),complete_pairs=len(complete),
                                exact_branches=matches,matched_branch_denominator=2*len(complete),
                                native_submissions=modes,cases=xs))
    return results


def main():
    p=parser()
    p.description=__doc__
    p.add_argument("--old-source",type=Path,required=True)
    p.add_argument("--new-source",type=Path,required=True)
    p.add_argument("--reverse-waves",action="store_true")
    a=p.parse_args()
    ready=json.loads(a.ready.read_text())
    lanes=ready["lanes"]
    if len(lanes)!=1 or lanes[0]["role"]!="agg":
        p.error("Use a single native aggregated generator without a verifier.")
    lane=lanes[0]
    proc_env=Path(f"/proc/{lane['pid']}/environ").read_bytes().split(b"\0")
    if b"VLLM_BATCH_INVARIANT=1" not in proc_env:
        p.error("The recorded native generator process did not inherit Batch Invariance.")
    sources=[("three_gpu_source",a.old_source),("four_gpu_source",a.new_source)]
    cohorts=[(label,first_inputs(load(path),32)) for label,path in sources]
    report=dict(evidence="CORRECTNESS_ONLY", device=lane["gpu"], ready_sha256=sha(a.ready),
                batch_invariant_process_env=True,
                kernel_mode="eager" if "--enforce-eager" in lane["cmd"] else "default",
                sources={k:dict(path=str(v),sha256=sha(v)) for k,v in sources},
                cases=asyncio.run(run(a,lane,cohorts)),
                limitation="Actual first-step inputs and n=2 sampling. One generator and no V or mixed search rounds. "
                           "These wave comparisons are not online final performance or physical batch size.")
    with gzip.open(a.out,"xt") as f:
        json.dump(report,f,separators=(",",":"),allow_nan=False)


if __name__=="__main__":
    main()
