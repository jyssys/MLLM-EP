"""Measure equal fixed ThinkPRM work at widths 4, 8 and 16 on one Native V worker."""

import argparse
import asyncio
import gzip
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from types import SimpleNamespace

import aiohttp

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ...pdv_feedback_aware_placement.think_phase_probe import load, shapes
from ...pd_verification_disaggregation.run import Runner


async def measure(a, lane, rows):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as http:
        runner=Runner(SimpleNamespace(lazy_v_token_budget=0),[lane],http,None)

        async def emit(row, length, tag):
            req=dict(model="prm", prompt=row["critique"], max_tokens=length, n=1, seed=109325,
                     temperature=0., ignore_eos=True, return_token_ids=True, stream=True,
                     stream_options={"include_usage":True})
            start=monotonic()
            timings={}
            branches=await runner.emit(lane,req,0,start,tag,timings)
            out=branches[0]["times"]
            if len(out)!=length:
                raise ValueError("Native critique did not preserve the fixed work.")
            return dict(input_tokens=len(row["critique"]),output_tokens=length,
                        arrival=start,token_delivery_ms=out,rpc_ready_s=timings["d_ready"])

        await emit(rows[-1],64,"think-width-warm-first")
        await asyncio.gather(*(emit(row,64,f"think-width-warm-{i}") for i,row in enumerate(rows[:16])))
        samples=[]
        for start,order in enumerate(((4,8,16),(16,8,4)),1):
            for width in order:
                for begin in range(0,16,width):
                    batch=rows[begin:begin+width]
                    wave=await asyncio.gather(*(emit(r,r["critique_length"],f"think-{start}-{width}-{begin+i}")
                                               for i,r in enumerate(batch)))
                    first=min(b["arrival"] for b in wave)
                    last_first=max(b["arrival"]+b["token_delivery_ms"][0]/1000 for b in wave)
                    last=max(b["rpc_ready_s"] for b in wave)
                    samples.append(dict(start=start,width=width,offset=begin,candidates=len(batch),
                        prefill_plus_first_s=last_first-first,remaining_host_span_s=last-last_first,
                        wall_s=last-first,samples=wave))
        return samples


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","source","model","prm"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--gpu",type=int,choices=range(8),required=True)
    p.add_argument("--port",type=int,required=True)
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=False)
    rows=shapes(load(a.source),1024)[:16]
    if len(rows)!=16:
        p.error("Use 16 distinct paired calibration shapes.")
    server=a.root/"server"
    cmd=[sys.executable,"-B","-m","poc_flashvep.pdv_feedback_aware_placement.launch",
         "--out",str(server),"--gpus",str(a.gpu),"--port",str(a.port),"--layout","v",
         "--verifier","think","--model",str(a.model),"--prm",str(a.prm),
         "--v-context","8192","--v-batch","8192","--v-kv","12","--v-seqs","40"]
    ready=server/"ready.json"
    with (a.root/"controller.log").open("xb") as f:
        child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
    try:
        deadline=monotonic()+420
        while not ready.is_file() and child.poll() is None and monotonic()<deadline:
            sleep(.5)
        if not ready.is_file():
            raise RuntimeError("The isolated ThinkPRM server did not become ready.")
        lanes=json.loads(ready.read_text())["lanes"]
        if (len(lanes)!=1 or lanes[0]["role"]!="v" or lanes[0]["gpu"]!=[a.gpu] or
                "--no-enable-prefix-caching" not in lanes[0]["cmd"]):
            raise ValueError("Require the registered one-GPU Native V worker.")
        traces=asyncio.run(measure(a,lanes[0],rows))
        summary=[]
        for start in (1,2):
            for width in (4,8,16):
                waves=[r for r in traces if (r["start"],r["width"])==(start,width)]
                tokens=sum(r["output_tokens"] for w in waves for r in w["samples"])
                wall=sum(w["wall_s"] for w in waves)
                summary.append(dict(order_repeat=start,submitted_width=width,candidates=16,
                    fixed_output_tokens=tokens,merged_wave_wall_s=wall,output_tokens_per_s=tokens/wall,
                    maximum_wave_s=max(w["wall_s"] for w in waves)))
        with gzip.open(a.root/"fixed_width_traces.json.gz","xt") as f:
            json.dump(traces,f,separators=(",",":"),allow_nan=False)
        save(a.root/"fixed_width_receipt.json",dict(scope="MEASURED_MICROBENCHMARK_FIXED_CRITIQUE",
             source=str(a.source),source_sha256=sha(a.source),ready_sha256=sha(ready),
             worker_cmd=cmd,scope_gpu=a.gpu,output_cap=1024,summary=summary,
             caveat="Native client-clock rates, not kernel time or maximum live capacity. "
                    "Fixed shortened outputs do not establish verification quality. "
                    "The two orders use the same cold server and the same 16 candidates."))
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=65)


if __name__=="__main__":
    main()
