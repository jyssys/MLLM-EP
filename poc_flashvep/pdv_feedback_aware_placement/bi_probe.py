"""Measure fixed-shape Native generation with or without Batch Invariance."""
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
from .probe import load
from .run import parser
from .summarize import metrics_delta


async def measure(a,lane,prompts):
    tag=uuid4().hex
    out=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90),
                                     connector=aiohttp.TCPConnector(limit=0)) as http:
        runner=Runner(a,[lane],http,None)
        endpoint=[("agg",lane["url"])]

        async def wave(indices,ident):
            async def make(i):
                body=dict(model="poc",prompt=prompts[i],n=1,max_tokens=64,ignore_eos=True,seed=902888+i,
                          temperature=.6,top_p=.95,top_k=20,stream=True,return_token_ids=True,
                          stream_options={"include_usage":True})
                trace={}
                row,=await runner.emit(lane,body,0,monotonic(),f"{tag}-{ident}-{i}",trace)
                if len(row["token_ids"])!=64:
                    raise ValueError("Incomplete fixed length.")
                return dict(input_tokens=len(prompts[i]),token_ms=row["times"],out_ids=row["token_ids"])
            return await asyncio.gather(*(make(i) for i in indices))

        for width in (1,4,16):
            await wave(range(width),f"warm-{width}")
        for width in (1,4,16):
            before=await metric_snapshot(http,endpoint)
            rows=[]
            for i in range(0,16,width):
                rows.extend(await wave(range(i,i+width),f"measure-{width}-{i}"))
            after=await metric_snapshot(http,endpoint)
            times=[r["token_ms"] for r in rows]
            positive=[y-x for seq in times for x,y in zip(seq,seq[1:]) if y>x]
            counters=metrics_delta(dict(metrics_before=before,metrics_after=after))
            out.append(dict(submitted_width=width,samples=rows,metrics_before=before,metrics_after=after,
                            ttft_ms=qstats([t[0] for t in times]),tpot_ms=qstats([(t[-1]-t[0])/63 for t in times]),
                            positive_gap_ms=qstats(positive),positive_gaps=len(positive),
                            positive_gaps_gt_34=sum(x>34 for x in positive),
                            engine=native_stats(dict(native_counter_delta=counters))["agg"]))
    return out


def main():
    p=parser()
    p.description=__doc__
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--mode",choices=("native","invariant"),required=True)
    a=p.parse_args()
    ready=json.loads(a.ready.read_text())
    lanes=ready["lanes"]
    if len(lanes)!=1 or lanes[0]["role"]!="agg" or "--no-enable-prefix-caching" not in lanes[0]["cmd"]:
        p.error("Use one Native generator with APC disabled.")
    source=load(a.source)
    all_prompts=sorted({tuple(g["prompt"]) for r in source["rows"] if r["status"]=="OK"
                        for g in r["generations"]},key=lambda x:(len(x),x))
    lo=len(all_prompts)//2
    if len(all_prompts)<32:
        p.error("Require distinct real generation prompts.")
    result=dict(evidence="MEASURED_MICROBENCHMARK",mode=a.mode,device=lanes[0]["gpu"],
                source_sha256=sha(a.source),ready_sha256=sha(a.ready),
                cases=asyncio.run(measure(a,lanes[0],all_prompts[lo:lo+16])),
                limitation="Native single worker, fixed token lengths, APC off and no NIXL. Runtime-mode intervention, not a kernel attribution or live search result.")
    with gzip.open(a.out,"xt") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)


if __name__=="__main__":
    main()
