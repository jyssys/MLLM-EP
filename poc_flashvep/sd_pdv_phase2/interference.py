"""Run standalone/colocated/standalone trials with fixed Native speculative work."""

import argparse
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import aiohttp

from ..pd_prefill_acceleration_composability import benchmark as bench
from ..pd_prefill_acceleration_composability.pcp.run_native import available, ready, save, stop
from ..sd_pdv_motivation_discovery.config import DRAFTS, MODEL_ALIAS, TARGET_REPO, snapshot


async def request(session, port, row, limit, id_):
    payload = bench.completion_body(MODEL_ALIAS, row)
    payload.update(max_tokens=limit, stream=False)
    payload.pop("stream_options",None)
    async with session.post(f"http://127.0.0.1:{port}/v1/completions", json=payload,
                            headers={"x-request-id": id_}) as response:
        response.raise_for_status()
        return await response.json()


async def read_ready(path, timeout):
    deadline = monotonic()+timeout
    while monotonic() < deadline:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                pass
        await asyncio.sleep(.05)
    raise TimeoutError(str(path))


async def run(a, phases, input_prompts):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=260)) as session:
        ports = {role:a.port+i for i,role in enumerate(a.roles)}
        for role, port in ports.items():
            l = await request(session,port,input_prompts[1],24,"prime-"+role)
            if not l.get("choices"):
                raise ValueError("Native warmup did not complete")
        (a.out/"armed").touch(exist_ok=False)
        tasks = [asyncio.create_task(request(
            session, ports[role], input_prompts[1], 1 if role=="P" else 48, "trial-"+role
        )) for role in a.roles]
        if a.roles == ["MIX"]:
            # Do not reopen the initial request. Admit a separate actual prompt.
            await asyncio.sleep(a.mix_delay_s)
            tasks.append(asyncio.create_task(request(
                session,ports["MIX"],input_prompts[2],16,"trial-P-mixed")))
        try:
            logs = await asyncio.gather(*(read_ready(a.out/f"{r}.ready.json", 90) for r in a.roles))
            save(a.out/"phase_shapes.json", dict(zip(a.roles,logs,strict=True)))
            save(a.out/"phases.json", phases)
            for i, (_, roles) in enumerate(phases):
                begin = monotonic()+.35
                save(a.out/f"{i}.go.json",dict(start=begin,record_after=begin+a.settle_s,
                                              finish=begin+a.settle_s+a.seconds))
                await asyncio.gather(*(read_ready(a.out/f"{i}.{r}.done.json",35+a.settle_s+a.seconds)
                                       for r in a.roles))
            await asyncio.gather(*tasks)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
    return {r:json.loads((a.out/f"{r}.result.json").read_text()) for r in a.roles}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pool",type=Path,required=True)
    p.add_argument("--gpu",required=True)
    p.add_argument("--roles",choices=("P,D","D,V","P,V","MIX"),required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--seconds",type=float,default=6.)
    p.add_argument("--settle-s",type=float,default=0.,
                   help="Run the same active work but discard this start of each arm.")
    p.add_argument("--context",type=int,default=6144)
    p.add_argument("--kv",type=int,default=6)
    p.add_argument("--k",type=int,default=5)
    p.add_argument("--method",choices=("draft_model","eagle3","dflash"),default="draft_model")
    p.add_argument("--mix-delay-s",type=float,default=.16)
    a=p.parse_args()
    a.roles=a.roles.split(",")
    a.out.mkdir(parents=True)
    physical=available([a.gpu])[a.gpu]
    values=json.loads(a.pool.read_text())["rows"]
    phases=([] if len(a.roles)==1 else [(r+"0",[r]) for r in a.roles])
    phases.append(("co",a.roles))
    if len(a.roles)>1:
        phases.extend((r+"1",[r]) for r in reversed(a.roles))
    procs={}
    try:
        with ExitStack() as stack:
            for i,role in enumerate(a.roles):
                port=a.port+i
                flags=["--max-model-len",str(a.context),"--max-num-batched-tokens",str(a.context),
                       "--max-num-seqs","8","--kv-cache-memory-bytes",str(a.kv<<30),
                       "--no-enable-prefix-caching","--enforce-eager","--enable-request-id-headers",
                       "--worker-cls",__package__+".replay_worker.Worker","--gpu-memory-utilization","0.35"]
                cmd=[sys.executable,"-B","-m","vllm.entrypoints.cli.main","serve",str(snapshot(TARGET_REPO)),
                     "--host","127.0.0.1","--port",str(port),"--served-model-name",MODEL_ALIAS,
                     "--dtype","bfloat16","--speculative-config",json.dumps({
                         "method":a.method,"model":str(snapshot(DRAFTS[a.method])),
                         "num_speculative_tokens":a.k}),*flags]
                env=dict(CUDA_VISIBLE_DEVICES=physical,VLLM_USE_V2_MODEL_RUNNER="1",HF_HUB_OFFLINE="1",
                         VLLM_NO_USAGE_STATS="1",VLLM_BATCH_INVARIANT="1",OMP_NUM_THREADS="2",
                         SD2_REPLAY_ROOT=str(a.out),SD2_REPLAY_ROLE=role)
                save(a.out/f"plan_{role}.json",dict(role=role,gpu=a.gpu,env=env,cmd=cmd))
                log=stack.enter_context((a.out/f"{role}.log").open("xb"))
                procs[f"http://127.0.0.1:{port}"]=subprocess.Popen(
                    cmd,env=os.environ|env,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
            ready(procs,monotonic()+300)
            raw=asyncio.run(run(a,phases,values))
            summary={}
            for role,row in raw.items():
                m=row["measurements"]
                q={key:bench.quantiles([r[2] for r in xs]) for key,xs in m.items()}
                common=dict(n={key:len(xs) for key,xs in m.items()},cuda_event_ms=q,
                            exact_replay=row["exact_replay"])
                if len(a.roles)>1 and all(len(m[key])>=32 for key in ("co",role+"0",role+"1")) and row["exact_replay"]:
                    base=(q[role+"0"]["p95"]+q[role+"1"]["p95"])/2
                    common.update(p95_ratio=q["co"]["p95"]/base,
                                  clean_drift=abs(q[role+"0"]["p95"]-q[role+"1"]["p95"])/base)
                summary[role]=common
            save(a.out/"result.json",dict(evidence="OFFLINE_REPLAY",method=a.method,k=a.k,gpu=a.gpu,
                                          sample_window_s=a.seconds,settle_s=a.settle_s,
                                          summary=summary,raw=raw))
    finally:
        stop(list(procs.values()))


if __name__=="__main__":
    main()
