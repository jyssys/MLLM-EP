"""Run native vLLM Search with fixed offered traces and optional counter sampling."""

import asyncio
from copy import copy
import json
from math import isfinite
from random import Random
import re
from time import monotonic

from ..pdv_dense_motivation import run as dense
from ..pdv_feedback_aware_placement import run as native


KEEP = re.compile(
    r"^vllm:(?:num_requests_(?:running|waiting)|kv_cache_usage_perc|"
    r"prompt_tokens_total|generation_tokens_total|request_success_total|"
    r"request_queue_time_seconds_(?:sum|count)|num_preemptions_total|"
    r"prefix_cache_(?:hits|queries)_total)(?:[ {]|$)"
)


def arrivals(kind, count, qps, seed, *, burst=.65, period=16):
    if count < 1 or qps <= 0:
        raise ValueError("Use a positive arrival count and offered rate.")
    if kind == "constant":
        return [i/qps for i in range(count)]
    if kind not in ("poisson","bursty") or not 0 <= burst < 1 or period <= 0:
        raise ValueError("Invalid arrival model.")
    rng = Random(seed)
    offsets = [0.]
    hazard = 0.
    half = period/2
    for _ in range(count-1):
        hazard += rng.expovariate(qps)
        if kind == "poisson":
            offsets.append(hazard)
        else:
            cycles, within = divmod(hazard, period)
            high = half*(1+burst)
            delta = within/(1+burst) if within < high else half+(within-high)/(1-burst)
            offsets.append(cycles*period+delta)
    return offsets


def parser():
    p = dense.parser()
    p.add_argument("--arrival-kind", choices=("poisson", "constant", "bursty"), default="poisson")
    p.add_argument("--arrival-file", type=native.Path)
    p.add_argument("--counter-period", type=float, default=0.)
    p.add_argument("--bon-fraction", type=float, default=0.)
    p.add_argument("--warm-open-loop", action="store_true",
                   help="Use burst warm-up then the declared arrival model, on warm-up prompts only.")
    p.add_argument("--active-gen-gpu", type=int,
                   help="Route generation through one already resident, aggregated worker for a control.")
    return p


def offsets(a, n):
    if a.arrival_file is None:
        return arrivals(a.arrival_kind, n, a.qps, a.arrival_seed)
    value = json.loads(a.arrival_file.read_text())["offsets_s"]
    if (len(value)!=n or value[0]!=0 or any(not isfinite(x) or x<0 for x in value)
            or any(x>y for x,y in zip(value,value[1:]))):
        raise ValueError("A supplied trace needs one monotone offset per request and must begin at zero.")
    return value


async def sample(http, lanes, period, end, output):
    async def one(lane):
        result = dict(role=lane["role"], worker=lane["index"], time=monotonic())
        try:
            async with http.get(lane["url"]+"/metrics",timeout=2.) as reply:
                reply.raise_for_status()
                result["lines"] = [line for line in (await reply.text()).splitlines() if KEEP.match(line)]
        except (TimeoutError, native.aiohttp.ClientError) as e:
            result["error"] = type(e).__name__
        return result

    while not end.is_set():
        now = monotonic()
        output.append(dict(time=now, workers=await asyncio.gather(*(one(lane) for lane in lanes))))
        try:
            await asyncio.wait_for(end.wait(),timeout=max(.02,period-(monotonic()-now)))
        except TimeoutError:
            pass


def mix_indices(n, share, seed):
    return frozenset(Random(seed).sample(range(n), round(n*share)))


def warm_schedule(a, count):
    initial=min(16,count//2) if a.warm_open_loop else count
    width=min(a.warm_wave,8) if a.warm_open_loop else a.warm_wave
    groups=[(start,[i*a.warm_gap for i in range(min(initial-start,width))])
            for start in range(0,initial,width)]
    if initial<count:
        groups.append((initial,arrivals(a.arrival_kind,count-initial,a.qps,a.arrival_seed+913)))
    return groups


async def serve(a, ready, rows, verifier, warm_rows):
    # Use the original live implementation for exact no-instrumentation controls.
    if (a.arrival_kind=="poisson" and a.arrival_file is None and not a.counter_period
            and not a.bon_fraction and a.active_gen_gpu is None and not a.warm_open_loop):
        out = await dense.serve(a,ready,rows,verifier,warm_rows)
        out["capacity_client"] = dict(counter_period=0., expected_policy=a.algorithm,
                                     client_source_sha256=native.sha(__file__))
        return out
    when = offsets(a, len(rows))
    lanes = ready["lanes"]
    native_urls = [(x["role"],x["url"]) for x in lanes]
    routed=lanes
    if a.active_gen_gpu is not None:
        valid=[x for x in lanes if x["role"]=="agg" and a.active_gen_gpu in x["gpu"]]
        if len(valid)!=1 or sum(x["role"]=="agg" for x in lanes)<2 or any(
                x["role"] in ("p","d") for x in lanes):
            raise ValueError("The generator-activity control needs at least two resident aggregated lanes.")
        routed=[x for x in lanes if x["role"]!="agg" or x is valid[0]]
    measured_mix = mix_indices(len(rows),a.bon_fraction,a.arrival_seed+911)
    warm_mix = mix_indices(len(warm_rows),a.bon_fraction,a.arrival_seed+912)
    gauges = []
    async with native.aiohttp.ClientSession(timeout=native.aiohttp.ClientTimeout(total=a.request_timeout),
                                           connector=native.aiohttp.TCPConnector(limit=0)) as http:
        main = dense.DenseSearch(a,routed,http,verifier)
        auxiliary = main
        if a.bon_fraction:
            bon = copy(a)
            bon.algorithm, bon.terminal_every = "bon", 0
            auxiliary = dense.DenseSearch(bon,routed,http,verifier)
            # Route both policies using the same active native streams.
            auxiliary.active = main.active
        cold = await native.metric_snapshot(http,native_urls)
        warm = []
        tag = native.uuid4().hex[:12]
        warm_groups=warm_schedule(a,len(warm_rows))
        for start,group in warm_groups:
            zero = monotonic()
            warm.extend(await asyncio.gather(*(
                (auxiliary if j in warm_mix else main).request(warm_rows[j],
                    zero+offset,j,tag+"-warm")
                for j,offset in enumerate(group,start)
            )))
        before = await native.metric_snapshot(http,native_urls)
        zero = monotonic()+.35
        stop = asyncio.Event()
        observer = asyncio.create_task(sample(http,lanes,a.counter_period,stop,gauges)) if a.counter_period else None
        try:
            answers = await asyncio.gather(*(
                (auxiliary if j in measured_mix else main).request(r,zero+when[j],j,tag)
                for j,r in enumerate(rows)
            ))
        finally:
            stop.set()
            if observer:
                await observer
        after = await native.metric_snapshot(http,native_urls)
    return dict(zero=zero, offsets_s=when, summary=native.remeasure(answers,zero,len(ready["requested_gpus"])),
                rows=answers, metrics_cold=cold, metrics_before=before, metrics_after=after,
                dense_client_sha256=native.sha(dense.__file__),
                capacity_client=dict(counter_period=a.counter_period, active_gen_gpu=a.active_gen_gpu,
                    client_source_sha256=native.sha(__file__),
                    warm_open_loop=a.warm_open_loop,warm_groups=warm_groups,
                    search_by_arrival=[
                    "bon" if i in measured_mix else a.algorithm for i in range(len(rows))],
                    arrival_file_sha256=native.sha(a.arrival_file) if a.arrival_file else None),
                capacity_counters=gauges, warm=[
                    dict(id=x["id"], status=x["status"], error=x.get("error"), verified=x["verified"],
                         generator_worker_pairs=[[g.get("p_worker"),g.get("d_worker")]
                                                 for g in x["generations"] if g.get("ended")],
                         verification_workers=[g.get("verifier_index")
                                               for g in x["verifications"] if g.get("ended")])
                    for x in warm])


def main():
    # Validate additions before the inherited runner can start native calls.
    p = parser()
    a = p.parse_args()
    if (a.counter_period!=0 and a.counter_period<2) or not 0<=a.bon_fraction<1:
        p.error("Use a counter period of at least two seconds, and a mixed share in [0,1).")
    if a.bon_fraction and (a.algorithm!="beam" or a.terminal_every):
        p.error("Mix Native Semantic Beam with terminal Best-of-N without changing either policy.")
    if a.warm_wave<1 or a.warm_gap<0 or (a.warm_open_loop and a.warm<24):
        p.error("Invalid warm-up configuration.")
    native.parser, native.serve = parser, serve
    native.main()


if __name__ == "__main__":
    main()
