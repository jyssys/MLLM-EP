"""Hold real one-call generative verifier work fixed while changing feedback edges."""

import argparse
import asyncio
import gzip
import json
from pathlib import Path
from time import monotonic, time

from ..pdv_capacity_aware_placement.optimizer import sha
from ..pdv_feedback_aware_placement import replay as prior


def eligible(row):
    groups=row["verifications"]
    return (row["status"]=="OK" and row["verified"] and sum(v["blocking"] for v in groups)>=2
            and all(g["output_lengths"] and min(g["output_lengths"])>0 for g in row["generations"])
            and all(v.get("v_critique_lengths_include_natural_verdict")
                    and len(v["inputs"])==len(v["v_output_lengths"]) and min(v["v_output_lengths"])>0
                    for v in groups))


async def fixed(s,out,item,ordinal):
    # Replay exactly the observed one-call candidate lengths. Scores and
    # future branch choices are not used to establish live quality.
    x=prior.event(out,item["id"],item["parents"],phase="verification",round=item["round"],
                  branches=item["branches"],blocking=False,v_type="think")
    out["verifications"].append(x)
    l=s.choose(s.v,ordinal)
    inputs=item["inputs"]
    lengths=item["v_output_lengths"]
    x.update(inputs=inputs,input_tokens=list(map(len,inputs)),num_inputs=len(inputs),step_counts=item["step_counts"],
             v_critique_output_lengths=lengths,v_critique_lengths_include_natural_verdict=True,
             v_prepare=monotonic(),v_gpu=l["gpu"],verifier_index=l["index"],v_physical_http_calls=len(inputs),
             v_request_bytes=0,v_response_bytes=0)

    async def run(inp,n):
        payload=dict(model="prm",prompt=inp,max_tokens=n,ignore_eos=True,temperature=0.,
                     cache_salt=out["tag"],return_token_ids=True)
        x["v_request_bytes"]+=len(json.dumps(payload).encode())
        async with s.http.post(l["url"]+"/v1/completions",json=payload) as response:
            response.raise_for_status()
            raw=await response.read()
        x["v_response_bytes"]+=len(raw)
        result=json.loads(raw)
        if result["usage"]["completion_tokens"]!=n or len(result["choices"][0]["token_ids"])!=n:
            raise ValueError("Native V did not execute the identical frozen token budget.")
        return n

    s.active[l["index"]]+=len(inputs)
    try:
        x["v_submit"]=monotonic()
        async with asyncio.TaskGroup() as group:
            jobs=[group.create_task(run(p,n)) for p,n in zip(inputs,lengths,strict=True)]
        x.update(v_ready=monotonic(),ended=monotonic(),v_output_tokens=sum(j.result() for j in jobs))
    finally:
        s.active[l["index"]]-=len(inputs)


def main():
    p=prior.parser()
    p.description=__doc__
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--edges",choices=("blocking","g-overlap-only"),required=True)
    a=p.parse_args()
    with gzip.open(a.source,"rt") as f:
        rows=[r for r in json.load(f)["rows"] if eligible(r)]
    if a.verifier!="think" or a.count+a.warm>len(rows) or a.warm<6:
        p.error(f"Need disjoint replay + warm cohorts from {len(rows)} qualified source traces.")
    begin=time()
    prior.frozen_think=fixed
    ready=json.loads(a.ready.read_text())
    data=asyncio.run(prior.replay(a,ready,rows[:a.count],rows[a.count:a.count+a.warm]))
    data.update(scope="MEASURED_NATIVE_CONTROLLED_REPLAY_NATURAL_VERIFIER",start_epoch=begin,end_epoch=time(),
                source_sha256=sha(a.source),ready_sha256=sha(a.ready),
                settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                observed_work_only=True,caveat="Ignores EOS to reproduce recorded lengths in both arms. "
                  "Uses the same known future candidates. No live quality, capacity, or scheduler claim.")
    with gzip.open(a.out,"xt") as f:
        json.dump(data,f,separators=(",",":"),allow_nan=False)
    print(json.dumps(data["summary"]),flush=True)


if __name__=="__main__":
    main()
