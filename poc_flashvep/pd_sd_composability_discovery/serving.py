"""Replay paired open-loop requests through the native Agg and PD engines."""

import argparse
import asyncio
from contextlib import AsyncExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import aiohttp

from ..pd_resource_complementary_parallelism import native
from ..pd_resource_complementary_parallelism.decode_stream import IsolatedDecodeClient
from .decode_capacity import resident_budget


WORKER = "poc_flashvep.pd_sd_composability_discovery.worker.ComposabilityWorker"


async def rpc(session, servers, method):
    replies = {}
    for role, port, _ in servers:
        async with session.post(native.URL(port, "collective_rpc"), json={"method": method}, timeout=180) as response:
            response.raise_for_status()
            replies[role] = (await response.json())["results"]
    return replies


async def delivery_rpc(session, servers, start):
    from ..sd_phase_straggler_discovery.delivery import START_PATH, STOP_PATH

    async def call(role, port, _):
        async with session.post(f"http://127.0.0.1:{port}{START_PATH if start else STOP_PATH}") as response:
            response.raise_for_status()
            return role, await response.json()

    decoders = [server for server in servers if server[0].startswith(("R", "D"))]
    return dict(await asyncio.gather(*(call(*server) for server in decoders)))


async def independent_decode(args, session, servers, prefill, decode, case, layouts):
    """Stage real remote KV outside each measured Decode period."""
    name, source, originals, _ = case
    for count in args.decode_burst:
        rows = originals[:count]
        if len(rows) != count:
            raise ValueError("Decode burst exceeds the frozen sample")
        key = f"{name}-b{count}"
        inputs = [len(row["prompt_token_ids"]) for row in rows]
        outputs = [row["output_tokens"] for row in rows]
        spec = getattr(args, "d_speculative_config", {}) or {}
        budget = resident_budget(layouts, inputs, outputs, spec.get("num_speculative_tokens", 0))
        if not budget["resident"]:
            native.write(args.out / f"{key}-capacity-skipped.json", {
                "kind": "independent_decode", "n": count, "evidence": "NOT_RUN",
                "reason": "Source and destination must both hold all staged requests", **budget,
            })
            continue

        async def export(index, row):
            rid = f"pdsd-{key}-{index}"
            common = {"model": native.MODEL, "prompt": row["prompt_token_ids"],
                      "temperature": 0.0, "ignore_eos": True, "return_token_ids": True}
            request = common | {"max_tokens": 1, "stream": False, "kv_transfer_params": {
                "do_remote_decode": True, "do_remote_prefill": False, "remote_engine_id": None,
                "remote_block_ids": None, "remote_host": None, "remote_port": None,
            }}
            async with session.post(native.URL(prefill, "v1/completions"), json=request,
                                    headers={"x-request-id": rid + ":P"}) as response:
                response.raise_for_status()
                result = await response.json()
            handoff = result["kv_transfer_params"]
            if not handoff["remote_block_ids"]:
                raise ValueError("Native independent Decode requires exported original KV blocks")
            return rid, common | {"max_tokens": row["output_tokens"], "stream": True, "kv_transfer_params": handoff}

        metrics_dir = args.out / f"{key}-decode-metrics"
        metrics_dir.mkdir()
        await native.snapshot(session, servers, metrics_dir, "before")
        setup = time.monotonic()
        prepared = await asyncio.gather(*(export(i, row) for i, row in enumerate(rows)))
        start = time.monotonic()
        replies = await asyncio.gather(*(args.decode_client.stream(decode, payload, rid + ":D")
                                         for rid, payload in prepared))
        finish = max(r.stream_finish for r in replies)
        await native.snapshot(session, servers, metrics_dir, "after")
        records = [{"id": row["request_id"], "input_tokens": len(row["prompt_token_ids"]),
                    "output_tokens": row["output_tokens"], "tokens": result.tokens,
                    "times": result.stamps, "sse_groups": result.groups, "error": result.error,
                    "d_submit": result.d_submit, "d_finish": result.stream_finish}
                   for row, result in zip(rows, replies, strict=True)]
        native.write(args.out / f"{key}-decode-capacity.json", {
            "kind": "independent_decode", "n": count, "elapsed_s": finish - start, "prefill_staging_s": start - setup,
            "source_sha256": sha256(source.read_bytes()).hexdigest(), "requests": records, "residency": budget,
        })
        if any(r["error"] or len(r["tokens"]) != r["output_tokens"] for r in records):
            raise RuntimeError(f"Decode burst {key} has failed requests")


def load_cases(args):
    cases = []
    for spec in args.case:
        name, file, offered = spec.split(":", 2)
        path = Path(file).resolve(strict=True)
        rows = json.loads(path.read_text())["requests"][:args.limit]
        qps = float(offered)
        if (not name or not rows or qps <= 0 or
                any(r["output_tokens"] < 16 or len(r["prompt_token_ids"]) + r["output_tokens"] > args.max_model_len
                    for r in rows)):
            raise ValueError(f"Invalid workload or context contract for {name}")
        cases.append((name, path, rows, qps))
    if len({c[0] for c in cases}) != len(cases):
        raise ValueError("Use unique workload names within an epoch")
    return cases


async def run(args, servers, cases):
    async with AsyncExitStack() as stack, aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=420),
        connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=120), trust_env=False,
    ) as session:
        args.decode_client = await stack.enter_async_context(IsolatedDecodeClient(args.reader_cpus, args.delivery_clock))
        await asyncio.gather(*(native.ready(session, server) for server in servers))
        layouts = await rpc(session, servers, "composability_layout")
        native.write(args.out / "kv_layout.json", layouts)
        if args.target_blocks and any(rank["cache_num_blocks"] != args.target_blocks
                                      for ranks in layouts.values() for rank in ranks):
            raise RuntimeError("The allocated Target cache differs from the registered control")
        prefill = [port for role, port, _ in servers if role.startswith("P")]
        decode = [port for role, port, _ in servers if not role.startswith("P")]
        if args.replica_routing == "least-tokens":
            args.replica_outstanding_tokens = dict.fromkeys(decode, 0)
        if args.omit_p_dflash_query:
            producers = [server for server in servers if server[0].startswith("P")]
            receipt = await rpc(session, producers, "composability_omit_dflash_query")
            native.write(args.out / "dflash_producer_intervention.json", receipt)
        if args.skip_unused_dflash_queries:
            replicas = [server for server in servers if server[0].startswith("R")]
            receipt = await rpc(session, replicas, "composability_skip_unused_dflash_queries")
            native.write(args.out / "dflash_query_intervention.json", receipt)
        if args.mode == "hybrid":
            from ..speculation_aware_elastic_serving.hybrid import static_router

            args.cohort_dispatch = static_router(args, servers)
        dispatch = getattr(args, "cohort_dispatch", native.generate)
        outstanding = dict.fromkeys(prefill + decode, 0)
        for case in cases:
            name, _, rows, _ = case
            args.natural = name in args.natural_case
            if args.service_costs is not None:
                from ..sd_phase_straggler_discovery.routing import ServiceRouter

                args.service_router = ServiceRouter(args.service_costs, args.natural, args.replica_routing)
            if args.placement_table is not None:
                args.fixed_placement = [i % len(decode) for i in range(args.warm)]
            warm = await asyncio.gather(*(dispatch(session, args, row, time.monotonic(), i,
                                                 prefill, decode, outstanding)
                                          for i, row in enumerate(rows[:args.warm])))
            native.write(args.out / f"{name}-warmup.json", warm)
            if not all(r["status"] == "OK" for r in warm):
                raise RuntimeError(f"Serving warmup failed for {name}")
            if args.placement_table is not None:
                args.fixed_placement = args.placement_table["routes"][args.replica_routing]
            if args.decode_burst:
                await independent_decode(args, session, servers, prefill[0], decode[0], case, layouts)
            elif args.temporal_counters or args.retirement_counters:
                suffix = "retirements" if args.retirement_counters else "temporal"
                await native.cohort(session, args, servers, case)
                await rpc(session, servers, f"composability_start_{suffix}")
                await native.cohort(session, args, servers, case, "_observer")
                native.write(args.out / f"{name}-observer.json", await rpc(session, servers, f"composability_stop_{suffix}"))
            elif args.observe or args.observe_v2_draft or args.geometry_counters or args.phase_pressure:
                suffix = ""
                if args.observe_v2_draft:
                    suffix = "_v2_draft"
                elif args.engine_only:
                    suffix = "_light_engine"
                elif args.geometry_counters:
                    suffix = "_geometry"
                elif args.phase_pressure:
                    suffix = "_phase_pressure"
                await native.cohort(session, args, servers, case, "_clean_before")
                await rpc(session, servers, "composability_start" + suffix)
                if args.delivery_clock:
                    await delivery_rpc(session, servers, start=True)
                    args.decode_client.observe_transport = True
                args.latency_only = not args.poll_gpu
                await native.cohort(session, args, servers, case, "_observer")
                if args.delivery_clock:
                    args.decode_client.observe_transport = False
                    native.write(args.out / f"{name}-delivery.json", await delivery_rpc(session, servers, start=False))
                native.write(args.out / f"{name}-observer.json", await rpc(session, servers, "composability_stop" + suffix))
                args.latency_only = True
                await native.cohort(session, args, servers, case, "_clean_after")
            else:
                await native.cohort(session, args, servers, case)
        if args.skip_unused_dflash_queries:
            replicas = [server for server in servers if server[0].startswith("R")]
            native.write(args.out / "dflash_query_counts.json",
                         await rpc(session, replicas, "composability_context_only_counts"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=("dp", "pd", "prefill", "hybrid"), required=True)
    cli.add_argument("--prefill-workers", type=int, default=1)
    cli.add_argument("--decode-workers", type=int, default=1)
    cli.add_argument("--replicas", type=int, default=2)
    cli.add_argument("--method", choices=("ar", "eagle3", "dflash"), required=True)
    cli.add_argument("--draft", type=Path)
    cli.add_argument("--draft-tokens", type=int)
    cli.add_argument("--case", action="append", required=True)
    cli.add_argument("--natural-case", action="append", default=[])
    cli.add_argument("--decode-burst", nargs="+", type=int, default=[])
    cli.add_argument("--observe", action="store_true")
    cli.add_argument("--observe-v2-draft", action="store_true")
    cli.add_argument("--engine-only", action="store_true")
    cli.add_argument("--geometry-counters", action="store_true")
    cli.add_argument("--phase-pressure", action="store_true",
                     help="Bracket a replay recording unscheduled prefill and exact retirements")
    cli.add_argument("--delivery-clock", action="store_true",
                     help="Join the scheduler replay to frontend, ASGI and reader clocks")
    cli.add_argument("--phase-scope-stride", type=int,
                     help="Also sample target, sampler and drafter CUDA scopes every N steps")
    cli.add_argument("--phase-control", choices=("deadline", "bounded-drain"))
    cli.add_argument("--phase-cost-table", type=Path)
    cli.add_argument("--decode-no-log-stats", action="store_true",
                     help="Use vLLM's statistics-disabled path only for packed PD decode workers")
    cli.add_argument("--aggregate-no-log-stats", action="store_true",
                     help="Use vLLM's statistics-disabled path for aggregate workers")
    cli.add_argument("--delivery-loop-clock", action="store_true",
                     help="Time the first event-loop callback after observed collector puts")
    cli.add_argument("--temporal-counters", action="store_true")
    cli.add_argument("--retirement-counters", action="store_true",
                     help="Replay with exact commits, phase rows, and sampled engine queues without CUDA events")
    cli.add_argument("--sample-scope-stride", type=int)
    cli.add_argument("--hybrid-pd-pct", type=int)
    cli.add_argument("--transition-count", type=int, default=0)
    cli.add_argument("--resident-transition", action="store_true")
    cli.add_argument("--poll-gpu", action="store_true")
    cli.add_argument("--unpacked", action="store_true")
    cli.add_argument("--batch-tokens", type=int, default=8192)
    cli.add_argument("--independent-d-batch-tokens", type=int)
    cli.add_argument("--max-seqs", type=int, default=128)
    cli.add_argument("--max-model-len", type=int, default=33024)
    cli.add_argument("--cache-gib", type=float, default=48)
    cli.add_argument("--target-blocks", type=int, default=0)
    cli.add_argument("--gpu-memory-utilization", type=float)
    cli.add_argument("--port", type=int, default=28941)
    cli.add_argument("--limit", type=int, default=128)
    cli.add_argument("--warm", type=int, default=4)
    cli.add_argument("--apc", action="store_true")
    cli.add_argument("--attention", default="FLASH_ATTN")
    cli.add_argument("--draft-attention")
    cli.add_argument("--prefill-context-only", action="store_true")
    cli.add_argument("--omit-p-dflash-query", action="store_true")
    cli.add_argument("--skip-unused-dflash-queries", action="store_true")
    cli.add_argument("--prefill-budget", type=int)
    cli.add_argument("--kernel-activity", type=Path)
    cli.add_argument("--mixed-chunk-cap", type=int)
    cli.add_argument("--adaptive-width", action="store_true")
    cli.add_argument("--native-adaptive-verification", action="store_true")
    cli.add_argument("--scheduled-target-cap", type=int)
    cli.add_argument("--replica-routing", choices=("least-requests", "round-robin", "least-tokens",
                                                   "static-service", "service-time", "service-slo",
                                                   "spread", "paired-completion"),
                     default="least-requests")
    cli.add_argument("--service-cost-table", type=Path)
    cli.add_argument("--placement-table", type=Path)
    args = cli.parse_args()
    if min(args.prefill_workers, args.decode_workers, args.replicas) < 1:
        cli.error("Each participating role needs at least one worker")
    if args.decode_burst and (args.mode != "pd" or args.observe or args.natural_case
                              or args.prefill_workers != 1 or args.decode_workers != 1
                              or not all(1 <= n <= args.limit for n in args.decode_burst)):
        cli.error("Decode calibration uses paired fixed-output P/D and legal burst sizes")
    if (args.method != "ar") != bool(args.draft):
        cli.error("Use the fixed compatible drafter for each speculative method")
    if args.prefill_context_only and (args.method != "dflash" or args.mode != "pd"):
        cli.error("Native context-only preparation is a DFlash Prefill role control")
    if args.decode_no_log_stats and args.mode != "pd":
        cli.error("The decode-only statistics control requires packed PD")
    if args.aggregate_no_log_stats and args.mode != "dp":
        cli.error("The aggregate statistics control requires independent replicas")
    if args.delivery_loop_clock and not args.delivery_clock:
        cli.error("Collector loop timing requires the bracketed delivery observer")
    if args.delivery_loop_clock:
        os.environ["PHASE_DELIVERY_LOOP_CLOCK"] = "1"
    if args.omit_p_dflash_query and (args.method != "dflash" or args.mode not in {"pd", "hybrid", "prefill"}
                                    or args.apc or args.prefill_context_only or args.decode_burst):
        cli.error("The producer-only diagnostic requires DFlash and fixed native handoff")
    if args.prefill_budget is not None and (args.method != "eagle3" or args.mode != "pd" or args.prefill_budget < 1):
        cli.error("Prefill budget is a supported native EAGLE3 role-specific control")
    if args.kernel_activity and (not args.observe or len(args.case) != 1):
        cli.error("Collect one CUDA activity window per server process")
    if args.mixed_chunk_cap is not None and (args.mode not in {"dp", "hybrid"} or args.mixed_chunk_cap < 1):
        cli.error("Mixed prefill budget applies only to aggregated inference")
    if args.adaptive_width and (args.method != "eagle3" or args.mode != "dp"):
        cli.error("Native dynamic width reference uses independent EAGLE3 replicas")
    latest = os.environ.get("COEXEC_MRV2") == "1"
    if args.native_adaptive_verification and (not latest or args.method == "ar"):
        cli.error("This reference needs Model Runner V2 and a supported speculator")
    if latest and (args.observe or args.omit_p_dflash_query):
        cli.error("The asynchronous V1 worker hooks apply only to the original runtime")
    if args.observe_v2_draft and (not latest or args.method == "ar" or args.mode != "dp" or args.decode_burst):
        cli.error("The V2 draft observer requires an aggregated model-based speculator")
    if args.engine_only and not args.observe:
        cli.error("Engine-only profiling is a bracketed observer control")
    if args.sample_scope_stride is not None:
        if not args.observe or args.engine_only or args.sample_scope_stride < 2:
            cli.error("Sampled CUDA scopes require the V1 CUDA observer")
        os.environ["ELASTIC_SCOPE_STRIDE"] = str(args.sample_scope_stride)
    if args.geometry_counters and (latest or args.observe or args.observe_v2_draft or args.decode_burst):
        cli.error("Geometry counters use the independent bracketed V1 observer")
    if args.phase_pressure and (latest or args.observe or args.observe_v2_draft or args.geometry_counters
                                or args.temporal_counters or args.retirement_counters or args.decode_burst
                                or args.mode not in {"dp", "pd"} or args.apc):
        cli.error("Phase pressure uses one V1 observer and APC disabled for exact unscheduled rows")
    if args.delivery_clock and not args.phase_pressure:
        cli.error("The delivery clocks join the bracketed phase-pressure replay")
    if args.phase_scope_stride is not None:
        if not args.phase_pressure or args.delivery_clock or args.phase_scope_stride < 4:
            cli.error("Sample CUDA scopes with one phase-pressure observer and a stride of at least four")
        os.environ["ELASTIC_SCOPE_STRIDE"] = os.environ["PHASE_SCOPE_STRIDE"] = str(args.phase_scope_stride)
    if args.phase_control:
        if latest or args.mode != "dp" or not args.mixed_chunk_cap:
            cli.error("Prefill controls use the phase-aware aggregated V1 baseline")
        os.environ["PHASE_CONTROL"] = args.phase_control
    if (args.phase_control == "deadline") != bool(args.phase_cost_table):
        cli.error("Supply independent native calibration for the deadline control")
    if args.phase_cost_table:
        file = args.phase_cost_table.resolve(strict=True)
        table = json.loads(file.read_text())
        if table["method"] != args.method or not table["bands"]:
            cli.error("The protected execution geometry must match the serving configuration")
        os.environ["PHASE_COST_TABLE"] = str(file)
    if args.temporal_counters and args.retirement_counters:
        cli.error("Select one temporal observer")
    if (args.temporal_counters or args.retirement_counters) and (
            latest or args.observe or args.observe_v2_draft or args.geometry_counters
            or args.decode_burst or args.mode not in {"dp", "pd"} or args.method == "ar"):
        cli.error("Temporal counters use the pinned native speculator and V1 observer")
    if args.skip_unused_dflash_queries and (latest or args.method != "dflash" or args.mode not in {"dp", "hybrid"}):
        cli.error("The intervention tests the older native aggregated DFlash runner")
    if args.replica_routing != "least-requests" and args.mode != "dp":
        cli.error("Replica routing applies only to aggregated inference")
    if (args.replica_routing in {"static-service", "service-time", "service-slo"}) != bool(args.service_cost_table):
        cli.error("Service-time routing requires measured, independent calibration")
    if (args.replica_routing in {"spread", "paired-completion"}) != bool(args.placement_table):
        cli.error("The matched placement control requires frozen assignments")
    if args.placement_table:
        args.placement_table = json.loads(args.placement_table.resolve(strict=True).read_text())
        ranks = args.placement_table["routes"][args.replica_routing]
        if (args.placement_table["replicas"] != args.replicas or args.placement_table["n"] != args.limit
                or len(ranks) != args.limit or any(not 0 <= rank < args.replicas for rank in ranks)
                or args.natural_case):
            cli.error("Match frozen fixed-output placement assignments to the complete offered cohort")
    args.service_costs = None
    if args.service_cost_table:
        args.service_costs = json.loads(args.service_cost_table.resolve(strict=True).read_text())
        if args.service_costs["method"] != args.method:
            cli.error("Calibrate service time for the fixed decoder in this epoch")
        if args.replica_routing == "service-slo" and not args.service_costs.get("decode_miss_rate"):
            cli.error("Supply measured decode SLO risk for the SLO comparator")
    if args.mode == "hybrid":
        if not (args.hybrid_pd_pct is not None and 0 < args.hybrid_pd_pct < 100):
            cli.error("Static hybrid requires an explicit share of requests sent to PD")
        if (args.prefill_workers, args.decode_workers, args.replicas) != (1, 1, 2):
            cli.error("Static hybrid uses 1P1D and DP2")
        if latest or args.observe or args.geometry_counters:
            cli.error("The initial hybrid control uses clean V1 measurements")
    elif args.hybrid_pd_pct is not None:
        cli.error("A hybrid share requires --mode hybrid")
    if args.transition_count and (args.mode != "dp" or args.method not in {"eagle3", "dflash"} or args.replicas != 2
                                  or args.natural_case or args.geometry_counters or args.observe or latest
                                  or not 2 <= args.transition_count <= 6 or len(args.case) != 1):
        cli.error("The drained restart probe starts from DP2 with a pinned speculator and a single fixed-output case")
    if args.resident_transition and (not args.transition_count or not args.mixed_chunk_cap):
        cli.error("The resident probe requires the same cap on both existing connector workers")
    args.model = str(args.model.resolve(strict=True))
    args.out.mkdir(parents=True)
    args.capture_launch_environment = True
    args.no_chunk = args.deflect_at = False
    args.natural = False
    args.cross_layer_blocks = (args.mode in {"pd", "hybrid"} or args.omit_p_dflash_query) and not args.unpacked
    args.force_hnd = not latest
    args.profile_case = args.shape_case = None
    args.activity_library = args.kernel_activity
    args.worker_extension = WORKER
    args.additional_server_flags = []
    if latest:
        args.additional_server_flags += ["--disable-extensible-kv-cache"]
    if args.scheduled_target_cap:
        if not latest or not 0 < args.scheduled_target_cap <= args.batch_tokens:
            cli.error("The V2 target cap must fit the native allocation")
        args.additional_server_flags += ["--max-num-scheduled-tokens", str(args.scheduled_target_cap)]
    if args.observe:
        args.additional_server_flags = [
            "--scheduler-cls", "poc_flashvep.pd_sd_composability_discovery.engine_observer.NativeObserver",
        ]
    if args.mixed_chunk_cap is not None:
        os.environ["COEXEC_MIXED_CAP"] = str(args.mixed_chunk_cap)
    if args.temporal_counters:
        os.environ["ELASTIC_SCOPE_STRIDE"] = "32"
    if args.phase_pressure or args.phase_control:
        module = "poc_flashvep.sd_phase_straggler_discovery.observer"
        args.worker_extension = f"{module}.PhaseWorker"
        args.additional_server_flags += ["--scheduler-cls", f"{module}.PhaseScheduler"]
        if args.delivery_clock:
            args.additional_server_flags += ["--middleware", "poc_flashvep.sd_phase_straggler_discovery.delivery.Middleware"]
    elif args.geometry_counters or args.temporal_counters or args.retirement_counters:
        module = "poc_flashvep.speculation_aware_elastic_serving.observer"
        args.worker_extension = f"{module}.CounterWorker"
        args.additional_server_flags += ["--scheduler-cls", f"{module}.CounterScheduler"]
    elif args.mixed_chunk_cap is not None:
        args.aggregate_server_flags = [
            "--scheduler-cls", "poc_flashvep.chunked_prefill_sd_coexecution.controls.AdaptiveChunkScheduler",
        ]
    if args.aggregate_no_log_stats:
        args.aggregate_server_flags = [*getattr(args, "aggregate_server_flags", []), "--disable-log-stats"]
    args.latency_only = True
    args.skip_http_queue_poll = args.phase_pressure
    args.p_tp = 1
    args.p_cpus, args.d_cpus, args.reader_cpus = "1,3,5,7,9,11,13,15", "17,19,21,23,25,27,29,31", "41,43"
    if args.gpu_memory_utilization:
        args.cache_gib = None
    if args.draft:
        draft = args.draft.resolve(strict=True)
        config = json.loads((draft / "config.json").read_text())
        if args.method == "dflash":
            tokens = config["block_size"] - 1
            if args.draft_tokens and args.draft_tokens != tokens:
                cli.error("DFlash proposal width must match the trained block")
        else:
            tokens = args.draft_tokens or 3
        spec = {"method": args.method, "num_speculative_tokens": tokens, "model": str(draft)}
        if args.native_adaptive_verification:
            spec["enable_adaptive_verification"] = True
        if args.adaptive_width:
            spec["num_speculative_tokens_per_batch_size"] = [
                (1, 4, tokens), (5, 8, min(tokens, 2)), (9, args.max_seqs, 1),
            ]
        if args.draft_attention:
            spec["attention_backend"] = args.draft_attention
        args.r_speculative_config = args.d_speculative_config = args.pref_speculative_config = spec
        args.p_speculative_config = spec.copy()
        if args.native_adaptive_verification:
            args.p_speculative_config["enable_adaptive_verification"] = False
        # V2 already marks non-final prefill and the final output step as
        # discardable for the producer's native one-token probe.
        if args.prefill_context_only and not latest:
            args.p_speculative_config["prefill_context_kv_only"] = True
        if args.prefill_budget:
            args.p_speculative_config = spec | {"num_speculative_tokens": args.prefill_budget}
    roles = {"dp": ("R",) * args.replicas, "pd": ("P",) * args.prefill_workers + ("D",) * args.decode_workers,
             "hybrid": ("P", "D", "R", "R"),
             "prefill": ("PREF",)}[args.mode]
    if len(roles) != len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) or len(roles) not in (1, 2, 4, 8):
        cli.error("Assign exactly one runtime worker to each leased H200")
    if len(roles) >= 4:
        node1 = (1, 13, 25, 37)
        starts = (0, 12, 24, 36, *node1) if len(roles) == 8 else node1
        args.independent_worker_cpus = [",".join(map(str, range(i, i + 12, 2))) for i in starts]
        args.reader_cpus = "57,59"
    native.write(args.out / "controller.json", {"argv": [sys.executable, *sys.argv], "mode": args.mode,
                 "method": args.method, "runtime": "vllm-0.34.0" if latest else "vllm",
                 "loaded_spec": getattr(args, "d_speculative_config", None),
                 "mixed_chunk_cap": args.mixed_chunk_cap, "replica_routing": args.replica_routing,
                 "phase_control": args.phase_control,
                 "hybrid_pd_pct": args.hybrid_pd_pct,
                 "driver_checkout": str(Path(__file__).resolve().parents[2]),
                 "observer": "phase_pressure" if args.phase_pressure else "retirements" if args.retirement_counters
                 else "cuda_scopes" if args.temporal_counters else None})
    cases = load_cases(args)
    if args.placement_table and any(
            len(rows) != args.limit or sha256(path.read_bytes()).hexdigest() != args.placement_table["trace_sha256"]
            for _, path, rows, _ in cases):
        cli.error("The placement assignment trace differs from the frozen offered trace")
    if args.transition_count:
        from ..speculation_aware_elastic_serving.switch_probe import measure

        asyncio.run(measure(args, cases[0]))
        return
    servers = []
    try:
        members = dict.fromkeys(roles, 0)
        for offset, role in enumerate(roles):
            servers.append(native.launch(args, role, members[role], offset, 1, args.port + offset))
            members[role] += 1
        asyncio.run(run(args, servers, cases))
    finally:
        for _, _, process in servers:
            if process.poll() is None:
                process.terminate()
        for _, _, process in servers:
            try:
                process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
