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
        args.decode_client = await stack.enter_async_context(IsolatedDecodeClient(args.reader_cpus))
        await asyncio.gather(*(native.ready(session, server) for server in servers))
        layouts = await rpc(session, servers, "composability_layout")
        native.write(args.out / "kv_layout.json", layouts)
        if args.target_blocks and any(rank["cache_num_blocks"] != args.target_blocks
                                      for ranks in layouts.values() for rank in ranks):
            raise RuntimeError("The allocated Target cache differs from the registered control")
        prefill = [port for role, port, _ in servers if role.startswith("P")]
        decode = [port for role, port, _ in servers if not role.startswith("P")]
        if args.omit_p_dflash_query:
            producers = [server for server in servers if server[0] == "P0"]
            receipt = await rpc(session, producers, "composability_omit_dflash_query")
            native.write(args.out / "dflash_producer_intervention.json", receipt)
        outstanding = dict.fromkeys(prefill + decode, 0)
        for case in cases:
            name, _, rows, _ = case
            args.natural = name in args.natural_case
            warm = await asyncio.gather(*(native.generate(session, args, row, time.monotonic(), i,
                                                          prefill, decode, outstanding)
                                          for i, row in enumerate(rows[:args.warm])))
            native.write(args.out / f"{name}-warmup.json", warm)
            if not all(r["status"] == "OK" for r in warm):
                raise RuntimeError(f"Serving warmup failed for {name}")
            if args.decode_burst:
                await independent_decode(args, session, servers, prefill[0], decode[0], case, layouts)
            elif args.observe:
                await native.cohort(session, args, servers, case, "_clean_before")
                await rpc(session, servers, "composability_start")
                args.latency_only = not args.poll_gpu
                await native.cohort(session, args, servers, case, "_observer")
                native.write(args.out / f"{name}-observer.json", await rpc(session, servers, "composability_stop"))
                args.latency_only = True
                await native.cohort(session, args, servers, case, "_clean_after")
            else:
                await native.cohort(session, args, servers, case)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=("dp", "pd", "prefill"), required=True)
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
    cli.add_argument("--prefill-budget", type=int)
    cli.add_argument("--kernel-activity", type=Path)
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
    if args.omit_p_dflash_query and (args.method != "dflash" or args.mode != "pd" or args.prefill_workers != 1
                                    or args.apc or args.prefill_context_only or args.decode_burst):
        cli.error("The producer-only diagnostic uses a single DFlash P worker and fixed native handoff")
    if args.prefill_budget is not None and (args.method != "eagle3" or args.mode != "pd" or args.prefill_budget < 1):
        cli.error("Prefill budget is a supported native EAGLE3 role-specific control")
    if args.kernel_activity and (not args.observe or len(args.case) != 1):
        cli.error("Collect one CUDA activity window per server process")
    args.model = str(args.model.resolve(strict=True))
    args.out.mkdir(parents=True)
    args.capture_launch_environment = True
    args.no_chunk = args.deflect_at = False
    args.natural = False
    args.cross_layer_blocks = args.mode == "pd" and not args.unpacked
    args.force_hnd = True
    args.profile_case = args.shape_case = None
    args.activity_library = args.kernel_activity
    args.worker_extension = WORKER
    if args.observe:
        args.additional_server_flags = [
            "--scheduler-cls", "poc_flashvep.pd_sd_composability_discovery.engine_observer.NativeObserver",
        ]
    args.latency_only = True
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
        if args.draft_attention:
            spec["attention_backend"] = args.draft_attention
        args.r_speculative_config = args.d_speculative_config = args.pref_speculative_config = spec
        args.p_speculative_config = spec | {"prefill_context_kv_only": True} if args.prefill_context_only else spec
        if args.prefill_budget:
            args.p_speculative_config = spec | {"num_speculative_tokens": args.prefill_budget}
    roles = {"dp": ("R",) * args.replicas, "pd": ("P",) * args.prefill_workers + ("D",) * args.decode_workers,
             "prefill": ("PREF",)}[args.mode]
    if len(roles) != len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) or len(roles) not in (1, 2, 4):
        cli.error("Assign exactly one runtime worker to each leased H200")
    if len(roles) == 4:
        args.independent_worker_cpus = [",".join(map(str, range(i, i + 12, 2))) for i in (1, 13, 25, 37)]
        args.reader_cpus = "57,59"
    native.write(args.out / "controller.json", {"argv": [sys.executable, *sys.argv], "mode": args.mode,
                 "method": args.method, "loaded_spec": getattr(args, "d_speculative_config", None)})
    cases = load_cases(args)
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
