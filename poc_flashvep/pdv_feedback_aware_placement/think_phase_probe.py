"""Time isolated Native ThinkPRM critique and verdict shapes from a live receipt."""
import asyncio
import gzip
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import aiohttp

from ..pd_tts_salience_workload_reduction.bench import metric_snapshot
from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import Runner, qstats
from .native_counters import summarize as native_stats
from .replay import completed_searches
from .run import parser
from .probe import load
from .summarize import metrics_delta


def shapes(source, limit):
    pairs={}
    for r in completed_searches(source,"think"):
        for e in r["verifications"]:
            for c,v,o in zip(e["inputs"],e["v_verdict_inputs"],e["v_critique_output_lengths"],strict=True):
                if len(c)+min(o,limit)<8192 and len(v)+1<8192:
                    pairs.setdefault(tuple(c),dict(critique=c,verdict=v,critique_length=min(o,limit),
                                                   allowed_ids=e["v_verdict_allowed_ids"]))
    return list(pairs.values())


async def probe(a,lane,rows):
    tag=uuid4().hex
    out=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=a.request_timeout),
                                     connector=aiohttp.TCPConnector(limit=0)) as http:
        runner=Runner(a,[lane],http,None)
        endpoint=[("v",lane["url"])]

        async def emit(item,phase,length,key):
            req=dict(model="prm",prompt=item[phase],max_tokens=length,n=1,seed=109325,
                     temperature=0.,ignore_eos=True,return_token_ids=True,stream=True,
                     stream_options={"include_usage":True})
            if phase=="verdict":
                req["allowed_token_ids"]=item["allowed_ids"]
            trace={}
            start=monotonic()
            branches=await runner.emit(lane,req,0,start,key,trace)
            t=branches[0]["times"]
            if len(t)!=length:
                raise ValueError("Unexpected native output length.")
            return dict(input_tokens=len(item[phase]),output_tokens=length,arrival=start,
                        token_delivery_ms=t,rpc_ready_s=trace["d_ready"])

        await emit(rows[-1],"critique",64,tag+"-warm-c")
        await emit(rows[-1],"verdict",1,tag+"-warm-v")
        cases=[(phase,b) for phase in ("critique","verdict") for b in (1,4)]
        if a.reverse_order:
            cases.reverse()
        for phase,batch in cases:
            before=await metric_snapshot(http,endpoint)
            at=monotonic()
            waves=[]
            for i in range(0,8,batch):
                waves.append(await asyncio.gather(*(emit(rows[j],phase,
                    rows[j]["critique_length"] if phase=="critique" else 1,f"{tag}-{phase}-{batch}-{j}")
                    for j in range(i,i+batch))))
            after=await metric_snapshot(http,endpoint)
            samples=[x for wave in waves for x in wave]
            counts=metrics_delta(dict(metrics_before=before,metrics_after=after))
            out.append(dict(phase=phase,submitted_width=batch,candidates=len(samples),
                            observation_s=monotonic()-at,metrics_before=before,metrics_after=after,
                            samples=samples,engine=native_stats(dict(native_counter_delta=counts))["v"],
                            ttft_ms=qstats([x["token_delivery_ms"][0] for x in samples]),
                            continuation_ms=qstats([x["token_delivery_ms"][-1]-x["token_delivery_ms"][0]
                                                   for x in samples]),
                            tpot_ms=qstats([(z[-1]-z[0])/(len(z)-1) for x in samples
                                          if len(z:=x["token_delivery_ms"])>1])))
    return out


def main():
    p=parser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--cap",type=int,default=1024)
    p.add_argument("--reverse-order",action="store_true")
    a=p.parse_args()
    ready=json.loads(a.ready.read_text())
    lanes=[r for r in ready["lanes"] if r["role"]=="v"]
    if len(lanes)!=1 or len(ready["lanes"])!=1 or "--no-enable-prefix-caching" not in lanes[0]["cmd"]:
        p.error("Use one isolated Native verifier with APC disabled.")
    rows=shapes(load(a.source),a.cap)
    if a.cap<64 or len(rows)<9:
        p.error("Use at least nine distinct paired shapes and a valid critique output cap.")
    result=dict(evidence="MEASURED_MICROBENCHMARK",source_sha256=sha(a.source),
                ready_sha256=sha(a.ready),device=lanes[0]["gpu"],cap=a.cap,
                cases=asyncio.run(probe(a,lanes[0],rows)),
                limitation="First-token delivery includes queue, prefill and first token. Native wall histograms include batching; no physical GPU-service attribution. Fixed shortened critique outputs are not live quality evidence.")
    with gzip.open(a.out,"xt") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)


if __name__=="__main__":
    main()
