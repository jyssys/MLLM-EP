"""Measure active/inactive P, D, and V on one native, fixed-residency GPU."""

import argparse
import asyncio
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic, sleep, time
from uuid import uuid4

import aiohttp

from ..pd_tts_salience_workload_reduction.bench import metric_snapshot
from ..pd_tts_salience_workload_reduction.serve import sha
from ..pd_verification_disaggregation.run import Runner
from ..pd_verification_disaggregation.verify import score
from ..pdv_feedback_aware_placement import generator_probe, probe, run, summarize


ARMS = ("p", "d", "v", "pd", "pv", "dv", "pdv")


def shapes(data, size):
    p = generator_probe.pools(data["rows"], "p")["long"]
    dm = generator_probe.pools(data["rows"], "d")
    k = min(dm, key=lambda name: abs(int(name)-513))
    # P and D have separate salt namespaces. D operates on a warmed prefix.
    return dict(p=p, d=dm[k], v=probe.trace_pools(data)["long"], size=size)


async def matrix(a, ready, pools):
    g = next(l for l in ready["lanes"] if l["role"] == "agg")
    v = next(l for l in ready["lanes"] if l["role"] == "v")
    endpoints = [(l["role"], l["url"]) for l in (g, v)]
    tag = uuid4().hex
    rng = Random(a.seed)
    jobs = []
    for i in range(a.repeats):
        by_phase = {role:rng.sample(pools[role], pools["size"]) for role in "pdv"}
        order = list(ARMS)
        rng.shuffle(order)
        jobs.extend((arm,i,by_phase) for arm in order)
    trials = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90),
                                     connector=aiohttp.TCPConnector(limit=0)) as http:
        runner = Runner(run.parser().parse_args([
            f"--ready={a.root/'server/ready.json'}", f"--manifest={a.source}",
            f"--model={a.model}", f"--prm={a.prm}", f"--out={a.root/'unused'}"
        ]), [g,v], http, None)
        # GET requests and all Native worker shapes execute before collection.
        for start in range(0,len(pools["d"]),a.batch):
            await generator_probe.batch(g["url"],http,pools["d"][start:start+a.batch],1,tag)

        async def do(role, rows, key):
            if role == "p":
                lo,hi = await generator_probe.batch(g["url"],http,rows,1,f"{tag}-cold-{key}")
                return dict(role=role, started=lo, ended=hi, input_tokens=list(map(len,rows)))
            if role == "v":
                log = {}
                await score(http,v,[r[0] for r in rows],[r[1] for r in rows],log)
                return dict(role=role,started=log["v_submit"],ended=log["v_ready"],**log)
            async def stream(i, row):
                now=monotonic()
                trace={}
                outs = await runner.emit(g,dict(
                    model="poc",prompt=row,max_tokens=a.decode_tokens,n=1,seed=23017+i,
                    temperature=0.,ignore_eos=True,return_token_ids=True,stream=True,
                    stream_options={"include_usage":True},cache_salt=tag,
                ),0,now,f"{tag}-d-{key}-{i}",trace)
                return dict(trace, delivery_ms=outs[0]["times"])

            streams=await asyncio.gather(*(stream(i,row) for i,row in enumerate(rows)))
            return dict(role=role,started=min(s["d_submit"] for s in streams),
                        ended=max(s["d_ready"] for s in streams),streams=streams)

        for j, (arm, _, by_phase) in enumerate(jobs[:14]):
            await asyncio.gather(*(do(phase,by_phase[phase],f"warm-{j}") for phase in arm))
        before = await metric_snapshot(http,endpoints)
        for j,(arm,block,by_phase) in enumerate(jobs):
            spans = await asyncio.gather(*(do(phase,by_phase[phase],str(j)) for phase in arm))
            trials.append(dict(arm=arm, block=block, spans=spans))
        after = await metric_snapshot(http,endpoints)
    return dict(trials=trials,metrics_before=before,metrics_after=after)


def report(data):
    trials = data["trials"]
    controls = {}
    for phase in "pdv":
        controls[phase] = {x["block"]: x["spans"][0] for x in trials if x["arm"] == phase}
    rows = []
    for arm in ARMS:
        for phase in arm:
            selected = [(x["block"], next(s for s in x["spans"] if s["role"] == phase))
                        for x in trials if x["arm"] == arm]
            timed=lambda span:(span["ended"]-span["started"])*1000
            prev = summarize.stats([timed(controls[phase][bid]) for bid,_ in selected])
            now = summarize.stats([timed(span) for _,span in selected])
            ratios = summarize.stats([timed(span)/timed(controls[phase][bid]) for bid,span in selected])
            gaps = [b-a for _,span in selected for s in span.get("streams",[])
                    for a,b in zip(s["delivery_ms"],s["delivery_ms"][1:]) if b>a]
            rows.append(dict(victim=phase, total_active=arm,
                             host_ms=now, isolated_host_ms=prev, paired_ratio=ratios,
                             host_p95_ratio=now["p95"]/prev["p95"], decode_gap_ms=summarize.stats(gaps),
                             observations=len(selected)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","model","prm","source"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--repeats",type=int,default=32)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--decode-tokens",type=int,default=32)
    p.add_argument("--seed",type=int,default=906312)
    a=p.parse_args()
    data=probe.load(a.source)
    pools=shapes(data,a.batch)
    a.root.mkdir(parents=True,exist_ok=False)
    server=a.root/"server"
    ready=server/"ready.json"
    command=[sys.executable,"-B","-m",run.__package__+".launch","--out",str(server),
             "--gpus",str(a.gpu),"--layout","pdv","--model",str(a.model),"--prm",str(a.prm),
             "--port",str(a.port),"--gen-kv","12","--v-kv","8","--gen-seqs","48","--v-seqs","48"]
    began=time()
    with (a.root/"controller.log").open("xb") as f:
        native=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
    try:
        deadline=monotonic()+450
        while not ready.is_file() and native.poll() is None and monotonic()<deadline:
            sleep(.5)
        if not ready.is_file():
            raise RuntimeError("Resident G/V did not start.")
        data=asyncio.run(matrix(a,json.loads(ready.read_text()),pools))
        data.update(source_sha256=sha(a.source), settings=vars(a), native_command=command,
                    evidence="MEASURED_NATIVE_MICROBENCHMARK",
                    limitation="P and D share the generator. D has a warmed prefix and a short suffix. "
                    "No NIXL. Reported slowdown includes host and native queueing, not just GPU kernels.",
                    effects=report(data))
        with (a.root/"interference.json").open("x") as f:
            json.dump(data,f,default=str)
    finally:
        if native.poll() is None:
            native.terminate()
        status=native.wait(timeout=60)
        with (a.root/"receipt.json").open("x") as f:
            json.dump(dict(began=began,ended=time(),command=command,server_exit=status),f)


if __name__=="__main__":
    main()
