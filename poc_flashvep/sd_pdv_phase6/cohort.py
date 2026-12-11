"""Run a matched full-request host observer cohort without changing arrivals."""

import asyncio
import random
import re
from time import monotonic, time

import aiohttp

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_motivation_discovery.config import MODEL_ALIAS, SLO
from ..sd_pdv_phase2 import cancel


PLAIN_CANCEL = cancel.cohort


async def cancellation(a,plan,src,seed,qps,n,warm,profile=False,offset=0):
    if not profile:
        return await PLAIN_CANCEL(a,plan,src,seed,qps,n,warm,False,offset)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=a.timeout)) as session:
        async def switch(stage, worker):
            async with session.post(worker["url"]+f"/{stage}_profile") as response:
                response.raise_for_status()
        await asyncio.gather(*(switch("start",w) for w in plan))
        try:
            return await PLAIN_CANCEL(a,plan,src,seed,qps,n,warm,False,offset)
        finally:
            await asyncio.gather(*(switch("stop",w) for w in plan))


async def cohort(a, plan, src, seed, qps, n, warm, profile=False, offset=0):
    pools = {role: [worker["url"] for worker in plan if worker["role"] == role]
             for role in ("agg", "p", "d")}
    tag = f"sd6-{time():.6f}".replace(".", "-")
    warm_rows = src["rows"][:warm]
    rows = src["rows"][warm+offset:warm+offset+n]
    if len(rows) != n or len(warm_rows) != warm:
        raise ValueError("The manifest does not contain this cohort.")
    rng = random.Random(seed)
    arrivals = [0.]
    for _ in range(n-1):
        arrivals.append(arrivals[-1] + (rng.expovariate(qps) if a.arrival == "poisson" else 1/qps))
    queue, controls = [], []
    gauge = re.compile(r"(num_requests_(waiting|running)|kv_cache_usage_perc)")
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=a.timeout)) as session:
        async def issue(row, i, stamp, suffix=""):
            tap = native.DetailedReceipt(session) if a.detailed_spec else session
            result = await native.bench.timed_request(tap, MODEL_ALIAS, row, i, stamp,
                                                      pools["agg"], pools["p"], pools["d"], tag+suffix)
            if isinstance(tap, native.DetailedReceipt):
                result.update(speculative_decoding=tap.stats, domain=row.get("domain"))
            return result

        async def monitor():
            while True:
                queue.append(await native.metrics(session, plan, gauge))
                await asyncio.sleep(2)

        async def switch_one(stage, worker):
            before = monotonic()
            async with session.post(worker["url"] + f"/{stage}_profile") as response:
                response.raise_for_status()
            controls.append(dict(stage=stage, gpu=worker["gpu"], start=before,end=monotonic()))

        async def switch(stage):
            await asyncio.gather(*(switch_one(stage, worker) for worker in plan))

        stamp = monotonic() + .15
        warmed = await asyncio.gather(*(issue(
            {**row,"output_tokens":min(64,row["output_tokens"])},i,stamp+.15*(i//2),"-warm")
            for i,row in enumerate(warm_rows)))
        if any(row["status"]!="OK" for row in warmed):
            return dict(status="BLOCKED_WARMUP",warmups=warmed,rows=[],summary=None)
        before = await native.metrics(session, plan)
        if profile:
            await switch("start")
        zero = monotonic()+.25
        task = asyncio.create_task(monitor())
        try:
            rows = await asyncio.gather(*(issue(row,i,zero+arrivals[i]) for i,row in enumerate(rows)))
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
            if profile:
                await switch("stop")
        after = await native.metrics(session, plan)
    custom = any("draft_physical_gpu" in worker for worker in plan)
    return dict(status="HOST_OBSERVER_COHORT", runtime="split_device_v2" if custom else "native",
                workload=src["workload"],split=src["split"],zero=zero,arrival_seed=seed,qps=qps,
                source=src["dataset"],arrival=a.arrival,profile=profile,
                host_observer=True,clock="CLOCK_MONOTONIC",capture_rpc=controls,
                offset=offset,slo=SLO,warmups=warmed,rows=rows,queue=queue,
                summary=native.summarize(rows,zero),metrics_before=before,metrics_after=after)
