"""Collect one fixed steady-state CUPTI window in a paired online cohort."""

import asyncio
import random
import re
from time import monotonic, time
import os

import aiohttp

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_motivation_discovery.config import MODEL_ALIAS, SLO


async def cohort(a, plan, src, seed, qps, n, warm, profile=False, offset=0):
    capture_offset = float(os.environ.get("SD2_WINDOW_OFFSET", "12"))
    capture_length = float(os.environ.get("SD2_WINDOW_LENGTH", "25"))
    warm_cap=int(os.environ.get("SD2_WARM_MAX_TOKENS","64"))
    pools = {role: [p["url"] for p in plan if p["role"] == role]
             for role in ("agg", "p", "d")}
    tag = f"sd2-{time():.6f}".replace(".", "-")
    warm_rows = src["rows"][:warm]
    rows = src["rows"][warm + offset:warm + offset + n]
    if len(rows) != n or len(warm_rows) != warm:
        raise ValueError("The manifest does not contain this cohort")
    rng = random.Random(seed)
    arrivals = [0.]
    for _ in range(n-1):
        arrivals.append(arrivals[-1] + (rng.expovariate(qps) if a.arrival == "poisson" else 1/qps))
    if n < 2 or arrivals[-1] < capture_offset + capture_length:
        raise ValueError("The capture window must end before the last arrival")
    queue, capture_rpc = [], []
    gauge = re.compile(r"(num_requests_(waiting|running)|kv_cache_usage_perc)")
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=a.timeout)) as session:
        async def issue(row, i, at, suffix=""):
            tap = native.DetailedReceipt(session) if a.detailed_spec else session
            result = await native.bench.timed_request(tap, MODEL_ALIAS, row, i, at,
                                                      pools["agg"], pools["p"], pools["d"], tag+suffix)
            if isinstance(tap, native.DetailedReceipt):
                result.update(speculative_decoding=tap.stats, domain=row.get("domain"))
            return result

        async def monitor():
            while True:
                queue.append(await native.metrics(session, plan, gauge))
                await asyncio.sleep(2)

        async def switch(stage, server):
            start = monotonic()
            async with session.post(server["url"] + f"/{stage}_profile") as response:
                response.raise_for_status()
            capture_rpc.append(dict(gpu=server["gpu"], stage=stage, start=start, end=monotonic()))

        async def capture(lo, hi):
            await asyncio.sleep(max(0., lo - monotonic()))
            await asyncio.gather(*(switch("start", s) for s in plan))
            try:
                await asyncio.sleep(max(0., hi - monotonic()))
            finally:
                await asyncio.gather(*(switch("stop", s) for s in plan))

        warmed = await asyncio.gather(*(issue(
            {**row, "output_tokens": min(warm_cap, row["output_tokens"])}, i,
            monotonic()+.15+.15*(i//2), "-warm") for i, row in enumerate(warm_rows)))
        if any(row["status"] != "OK" for row in warmed):
            return dict(status="BLOCKED_WARMUP", warmups=warmed, rows=[], summary=None)
        before = await native.metrics(session, plan)
        zero = monotonic()+.25
        window = [zero+capture_offset, zero+capture_offset+capture_length]
        # Precompute identical member indices before any execution.
        indices = [i for i, at in enumerate(arrivals) if capture_offset <= at < capture_offset+capture_length]
        monitor_task = asyncio.create_task(monitor())
        capture_task = asyncio.create_task(capture(*window)) if profile else None
        try:
            rows = await asyncio.gather(*(issue(row, i, zero+arrivals[i]) for i, row in enumerate(rows)))
            if capture_task is not None:
                await capture_task
                if getattr(a,"collector","full")=="callbacks":
                    await asyncio.gather(*(switch("stop",s) for s in plan))
        finally:
            monitor_task.cancel()
            await asyncio.gather(monitor_task, return_exceptions=True)
            if capture_task is not None and not capture_task.done():
                capture_task.cancel()
                await asyncio.gather(capture_task, return_exceptions=True)
        after = await native.metrics(session, plan)
    split_runtime = any("draft_physical_gpu" in p for p in plan)
    return dict(status="PROFILE_COHORT" if split_runtime else "NATIVE_ONLINE_MEASURED",
                runtime="split_device_v2" if split_runtime else "native",
                workload=src["workload"], split=src["split"],
                zero=zero, arrival_seed=seed, qps=qps, source=src["dataset"], arrival=a.arrival,
                profile=profile, capture_includes_warmup=False, offset=offset, slo=SLO,
                epoch_minus_monotonic=time()-monotonic(),
                window=window, window_request_indices=indices, capture_rpc=capture_rpc,
                warm_output_cap=warm_cap,
                warmups=warmed, rows=rows, queue=queue, summary=native.summarize(rows, zero),
                metrics_before=before, metrics_after=after)


def main():
    native.cohort = cohort
    native.main()


if __name__ == "__main__":
    main()
