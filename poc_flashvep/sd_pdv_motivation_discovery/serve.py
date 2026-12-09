"""Run matched two-GPU native vLLM arms. Never terminate a foreign process."""

import argparse
import asyncio
from contextlib import ExitStack, asynccontextmanager
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
import signal
import statistics
import subprocess
import sys
from time import monotonic, time

import aiohttp

from ..pd_prefill_acceleration_composability import benchmark as bench
from ..pd_prefill_acceleration_composability.pcp.run_native import available, ready, save, stop
from .config import ALLOWED_K, DEFAULT_K, DRAFTS, MODEL_ALIAS, SLO, TARGET_REPO, WORKLOADS, snapshot


METRICS = re.compile(r"spec_decode|kv_transfer|nixl|prefix_cache|request_(queue|prefill|decode|inference)|"
                     r"num_requests_|num_preemptions|kv_cache_usage|time_to_first|inter_token_latency")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def servers(a, layout, physical, port):
    roles = ["agg", "agg"] if layout == "agg" else ["p", "d"]
    plan = []
    for i, (gpu, role) in enumerate(zip(a.gpus, roles)):
        http = f"http://127.0.0.1:{port + i}"
        cmd = [
            sys.executable, "-B", "-m", "vllm.entrypoints.cli.main", "serve", str(snapshot(TARGET_REPO)),
            "--host", "127.0.0.1", "--port", str(port + i), "--served-model-name", MODEL_ALIAS,
            "--dtype", "bfloat16", "--tensor-parallel-size", "1", "--max-model-len", str(a.context),
            "--max-num-batched-tokens", str(a.batch), "--max-num-seqs", str(a.seqs),
            "--kv-cache-memory-bytes", str(a.kv << 30), "--block-size", "16",
            "--enable-chunked-prefill", "--enable-prefix-caching" if a.apc else "--no-enable-prefix-caching",
            "--compilation-config", json.dumps({"cudagraph_mode": a.graph}),
            "--enable-request-id-headers",
        ]
        if a.attention:
            cmd.extend(["--attention-backend", a.attention])
        if a.detailed_spec:
            cmd.extend(["--per-request-spec-decode-metrics", "detailed"])
        if role in ("p", "d"):
            cmd.extend(["--kv-transfer-config", json.dumps({
                "kv_connector": "NixlConnector", "kv_role": "kv_producer" if role == "p" else "kv_consumer",
                "kv_load_failure_policy": "fail",
            })])
        if (role != "p" or a.producer_spec) and a.method != "ar":
            cfg = {"method": a.method, "model": str(snapshot(DRAFTS[a.method])),
                   "num_speculative_tokens": a.k}
            cmd.extend(["--speculative-config", json.dumps(cfg)])
        if a.profile != "none":
            cmd.extend(["--profiler-config", '{"profiler":"cuda"}',
                        "--worker-cls", __package__ + ".stages.Worker"])
        env = {
            "CUDA_VISIBLE_DEVICES": physical[gpu], "VLLM_USE_V2_MODEL_RUNNER": str(a.runner == "v2" and 1 or 0),
            "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "OMP_NUM_THREADS": "2",
            "TORCHINDUCTOR_COMPILE_THREADS": "2", "MAX_JOBS": "2",
            "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
            "VLLM_NIXL_SIDE_CHANNEL_PORT": str(port + 20 + i),
            "VLLM_CACHE_ROOT": str(a.cache),
            "VLLM_BATCH_INVARIANT": str(int(a.batch_invariant)),
            "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        }
        plan.append(dict(role=role, gpu=int(gpu), uuid=physical[gpu], url=http, cmd=cmd, env=env))
    return plan


async def metrics(session, plan, keep=METRICS):
    async def one(server):
        try:
            async with session.get(server["url"] + "/metrics", timeout=5) as res:
                res.raise_for_status()
                return dict(role=server["role"], gpu=server["gpu"], time=monotonic(), lines=[
                    line for line in (await res.text()).splitlines()
                    if not line.startswith("#") and keep.search(line)
                ])
        except (aiohttp.ClientError, TimeoutError) as e:
            return dict(gpu=server["gpu"], error=str(e), time=monotonic())
    return await asyncio.gather(*(one(server) for server in plan))


class DetailedReceipt:
    """Tap the terminal SSE metrics without changing request or token handling."""

    def __init__(self, session):
        self.session = session
        self.stats = None

    @asynccontextmanager
    async def post(self, url, **kwargs):
        async with self.session.post(url, **kwargs) as response:
            if not kwargs.get("json", {}).get("stream"):
                yield response
                return
            outer = self

            class Stream:
                def __getattr__(self, key):
                    return getattr(response, key)

                @property
                def content(self):
                    return self.lines()

                async def lines(self):
                    async for line in response.content:
                        if line.startswith(b"data:") and b'"speculative_decoding"' in line:
                            outer.stats = (json.loads(line[5:]).get("metrics") or {}).get("speculative_decoding")
                        yield line

            yield Stream()


def summarize(rows, zero):
    data = bench.summarize(rows, zero)
    paired = [(row, bench.request_metrics(row)) for row in rows if row["status"] == "OK"]
    all_gaps = []
    bursts = [len for row, _ in paired for len in row["delivery_chunks"]]
    per_request_burst_q95 = []
    attain, token_good = 0, 0
    for row, stat in paired:
        gaps = stat["positive_delivery_gaps_ms"]
        all_gaps.extend(gaps)
        burst = bench.percentile(gaps, .95)
        if burst is not None:
            per_request_burst_q95.append(burst)
        e2e_ms = SLO["e2e_fixed_s_slack"] * 1000 + row["expected_output_tokens"] * SLO["tpot_ms"]
        passed = (stat["ttft_ms"] <= SLO["ttft_ms"] and stat["e2e_ms"] <= e2e_ms
                  and stat["tpot_ms"] is not None and stat["tpot_ms"] <= SLO["tpot_ms"]
                  and burst is not None and burst <= SLO["burst_gap_ms"])
        if passed:
            attain += 1
            token_good += len(row["output_ids"])
    span = data["first_arrival_to_drain_s"]
    data.update(slo_count=attain, slo_attainment=attain / len(rows), slo_req_s=attain / span,
                slo_tok_s=token_good / span, error_rate=1 - len(paired) / len(rows),
                committed_tokens=sum(len(row["output_ids"]) for row, _ in paired),
                emitted_tokens_all=sum(len(row["output_ids"]) for row in rows),
                mean_tokens_per_emission=statistics.mean(bursts) if bursts else None,
                inter_emission_ms=bench.quantiles(all_gaps),
                request_burst_p95_ms=bench.quantiles(per_request_burst_q95))
    return data


async def cohort(a, plan, src, seed, qps, n, warm, profile=False, offset=0):
    pools = {key: [s["url"] for s in plan if s["role"] == key] for key in ("agg", "p", "d")}
    cohort_tag = f"sdp-{time():.6f}".replace(".", "-")
    original = src["rows"]
    warm_rows, rest = original[:warm], original[warm + offset:warm + offset + n]
    if len(rest) != n or len(warm_rows) != warm:
        raise ValueError("Prompt pool does not contain the declared cohort")
    arrivals = [0.]
    rng = random.Random(seed)
    for _ in range(1, n):
        arrivals.append(arrivals[-1] + (rng.expovariate(qps) if a.arrival == "poisson" else 1 / qps))
    queue = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=a.timeout)) as session:
        async def issue(row, i, at, tag=cohort_tag):
            stream = DetailedReceipt(session) if getattr(a, "detailed_spec", False) else session
            result = await bench.timed_request(stream, MODEL_ALIAS, row, i, at,
                                               pools["agg"], pools["p"], pools["d"], tag)
            if isinstance(stream, DetailedReceipt):
                result["speculative_decoding"] = stream.stats
                result["domain"] = row.get("domain")
            return result

        async def monitor():
            gauge = re.compile(r"(num_requests_(waiting|running)|kv_cache_usage_perc)")
            while True:
                queue.append(await metrics(session, plan, gauge))
                await asyncio.sleep(2)

        async def switch(path):
            for server in plan:
                async with session.post(server["url"] + path) as response:
                    response.raise_for_status()

        if profile:
            await switch("/start_profile")
        gauge_task = None
        try:
            warm_at = monotonic() + .15
            warmed = await asyncio.gather(*(issue(
                {**row, "output_tokens": min(64, row["output_tokens"])}, i,
                warm_at + .15 * (i // 2), cohort_tag + "-warm") for i, row in enumerate(warm_rows)))
            if any(row["status"] != "OK" for row in warmed):
                return dict(status="BLOCKED_WARMUP", warmups=warmed, rows=[], summary=None)
            before = await metrics(session, plan)
            gauge_task = asyncio.create_task(monitor())
            zero = monotonic() + .2
            rows = await asyncio.gather(*(issue(row, i, zero + arrivals[i]) for i, row in enumerate(rest)))
        finally:
            if gauge_task is not None:
                gauge_task.cancel()
                await asyncio.gather(gauge_task, return_exceptions=True)
            if profile:
                await switch("/stop_profile")
        after = await metrics(session, plan)
    return dict(status="NATIVE_ONLINE_MEASURED", workload=src["workload"], split=src["split"],
                zero=zero, arrival_seed=seed, qps=qps, source=src["dataset"],
                arrival=a.arrival, profile=profile, capture_includes_warmup=profile, offset=offset, slo=SLO,
                warmups=warmed, rows=rows, queue=queue, summary=summarize(rows, zero),
                metrics_before=before, metrics_after=after)


def run_layout(a, layout, port):
    out = a.out / layout
    out.mkdir(parents=True)
    start = monotonic()
    processes = {}
    result = "BLOCKED"
    try:
        plan = servers(a, layout, available(a.gpus), port)
        save(out / "plan.json", dict(
            method=a.method, k=a.k, layout=layout, start_epoch=time(), servers=plan,
            target=TARGET_REPO, draft=DRAFTS.get(a.method), runner=a.runner,
            versions={pkg: version(pkg) for pkg in ("vllm", "torch", "nixl", "transformers")},
            affinity=sorted(os.sched_getaffinity(0)), run_source_sha256=sha(Path(__file__)),
            producer_spec=a.producer_spec,
            pool=[str(a.pools / f"{name}.{a.split}.json") for name, _ in a.workloads],
            sequence_cap=a.seqs, batch_tokens=a.batch, kv_gib=a.kv, graph=a.graph, apc=a.apc,
        ))
        with ExitStack() as stack:
            for s in plan:
                log = stack.enter_context((out / f"{s['role']}-{s['gpu']}.log").open("xb"))
                cmd = s["cmd"]
                if a.profile == "nsys":
                    cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                           "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
                           "--capture-range-end=stop", "--force-overwrite=false",
                           "-o", str(out / f"gpu{s['gpu']}"), *cmd]
                trace_env = {"SD_PDV_CUPTI": str(a.activity_lib),
                             "SD_PDV_ACTIVITY_OUT": str(out / f"gpu{s['gpu']}")}
                processes[s["url"]] = subprocess.Popen(
                    cmd, env=os.environ | s["env"] | (trace_env if a.profile == "cupti" else {}), stdout=log,
                                                       stderr=subprocess.STDOUT, start_new_session=True)
            save(out / "owned_processes.json", {url: proc.pid for url, proc in processes.items()})
            ready(processes, start + a.startup)
            print(a.method, a.k, layout, "READY", round(monotonic() - start, 2), flush=True)
            for index, (name, qps) in enumerate(a.workloads):
                path = a.pools / f"{name}.{a.split}.json"
                src = json.loads(path.read_text())
                if a.cap:
                    for row in src["rows"]:
                        row["output_tokens"] = min(row["output_tokens"], a.cap)
                modes = (False, True, False) if a.profile != "none" else (False,)
                for part, prof in enumerate(modes):
                    # Keep the input and arrival identical for the observer gate. APC must be off.
                    data = asyncio.run(cohort(a, plan, src, a.seed, qps, a.n, a.warm, prof, a.offset))
                    data.update(k=a.k, method=a.method, layout=layout, manifest_sha256=sha(path), part=part)
                    if a.cap and data["summary"]:
                        data.update(status="CORRECTNESS_ONLY", output_cap=a.cap,
                                    batch_invariant=a.batch_invariant)
                    save(out / f"{index:02d}_{name}_{part}.json", data)
                    summary = data["summary"]
                    if summary is None:
                        print(a.method, layout, name, data["status"], flush=True)
                    else:
                        print(a.method, a.k, layout, name, qps, part, summary["completed"], a.n,
                              "TTFT", summary["ttft_ms"]["p95"], "TPOT", summary["tpot_ms"]["p95"],
                              "SLO", summary["slo_count"], flush=True)
            result = "COLLECTED"
    finally:
        stop(list(processes.values()))
        save(out / "cleanup.json", dict(status=result, wall_s=monotonic() - start, ended_epoch=time(),
                                       exit_codes={url: proc.returncode for url, proc in processes.items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", required=True)
    p.add_argument("--method", choices=DEFAULT_K, required=True)
    p.add_argument("--k", type=int)
    p.add_argument("--layouts", default="agg,pd")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pools", type=Path, required=True)
    p.add_argument("--workloads", default="w1,w3")
    p.add_argument("--split", choices=("screen", "holdout"), default="screen")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--cap", type=int, default=0, help="Short correctness-only output cap")
    p.add_argument("--warm", type=int, default=8)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=762198)
    p.add_argument("--arrival", choices=("poisson", "constant"), default="poisson")
    p.add_argument("--kv", type=int, default=24)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--seqs", type=int, default=32)
    p.add_argument("--context", type=int, default=18432)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--startup", type=int, default=360)
    p.add_argument("--cache", type=Path, default=Path(sys.prefix) / "vllm-cache")
    p.add_argument("--graph", default="FULL_AND_PIECEWISE")
    p.add_argument("--apc", action="store_true")
    p.add_argument("--producer-spec", action="store_true",
                   help="Use matching speculative and target KV configurations on both PD roles")
    p.add_argument("--attention")
    p.add_argument("--batch-invariant", action="store_true")
    p.add_argument("--detailed-spec", action="store_true", help="Collect actual per-request verify-round counts")
    p.add_argument("--runner", choices=("v1", "v2"), default="v2")
    p.add_argument("--profile", choices=("none", "nsys", "cupti"), default="none")
    p.add_argument("--activity-lib", type=Path)
    a = p.parse_args()
    a.gpus = a.gpus.split(",")
    a.layouts = a.layouts.split(",")
    if (len(a.gpus) != 2 or len(set(a.gpus)) != 2 or
            not set(a.gpus) <= set(map(str, range(8))) or not set(a.layouts) <= {"agg", "pd"}):
        p.error("use exactly two leased GPUs and supported native layouts")
    a.k = DEFAULT_K[a.method] if a.k is None else a.k
    if a.k not in ALLOWED_K[a.method]:
        p.error("unsupported K for selected checkpoint")
    a.workloads = [arg.split(":", 1) for arg in a.workloads.split(",")]
    a.workloads = [(name, float(qps[0]) if qps else WORKLOADS[name][2])
                   for name, *qps in a.workloads]
    if a.profile != "none" and (len(a.workloads) != 1 or a.apc or a.runner != "v2"):
        p.error("use one workload, V2, and APC disabled for the observer gate")
    if a.profile == "cupti" and not (a.activity_lib and a.activity_lib.is_file()):
        p.error("CUPTI profiling requires a compiled activity collector")
    a.out.mkdir(parents=True)

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    failures = []
    for i, layout in enumerate(a.layouts):
        try:
            run_layout(a, layout, a.port + 100 * i)
        except (RuntimeError, OSError, TimeoutError) as e:
            failures.append(dict(layout=layout, type=type(e).__name__, detail=str(e)))
            print(a.method, layout, failures[-1], flush=True)
    save(a.out / "receipt.json", dict(failures=failures, finished_epoch=time()))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
