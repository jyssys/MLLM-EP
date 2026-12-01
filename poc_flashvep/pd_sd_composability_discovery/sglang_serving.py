"""Replay the paired traces through native SGLang engines and the published SMG router."""

import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import time

import aiohttp

from ..pd_resource_complementary_parallelism import native
from .serving import load_cases


HOST = "127.0.0.1"
BASE_PORT = 29241
BOOTSTRAP_PORT = 29243
GATEWAY_PORT = 29244
METRICS_PORT = 29245
CPU = ("1,3,5,7,9,11,13,15", "17,19,21,23,25,27,29,31")


def spawn(out, name, port, command, env, affinity):
    launch = ["taskset", "--cpu-list", affinity, *map(str, command)]
    selected = ("CC", "CXX", "NVCC_CCBIN", "CUDA_HOME",
                "SGLANG_ENABLE_JIT_DEEPGEMM", "SGLANG_DISAGGREGATION_NIXL_BACKEND")
    native.write(out / f"{name}_command.json", {"argv": launch, "device": env["CUDA_VISIBLE_DEVICES"],
                                              "environment": {key: env.get(key) for key in selected}})
    with (out / f"{name}.log").open("x") as log:
        child = subprocess.Popen(launch, env=env, stdout=log, stderr=subprocess.STDOUT)
    return name, port, child


def role_command(args, role, port):
    cmd = [
        args.python, "-m", "sglang.launch_server", "--host", HOST, "--port", port,
        "--model-path", args.model, "--served-model-name", native.MODEL, "--tp-size", 1,
        "--dtype", "bfloat16", "--max-running-requests", 128, "--max-total-tokens", args.cache_tokens,
        "--chunked-prefill-size", args.chunk_tokens, "--page-size", 16, "--context-length", args.max_model_len,
        "--disable-radix-cache", "--attention-backend", "fa3", "--skip-server-warmup",
        "--stream-interval", 1, "--enable-metrics",
    ]
    if role in ("P0", "D0"):
        cmd.extend(["--disaggregation-mode", "prefill" if role == "P0" else "decode",
                    "--disaggregation-transfer-backend", "nixl", "--disaggregation-bootstrap-port", BOOTSTRAP_PORT])
    if args.mixed_chunk:
        cmd.append("--enable-mixed-chunk")
    if args.draft:
        cmd.extend(["--speculative-algorithm", args.method.upper(), "--speculative-draft-model-path", args.draft])
        if args.method == "eagle3":
            cmd.extend(["--speculative-num-steps", 3, "--speculative-eagle-topk", 1,
                        "--speculative-num-draft-tokens", 4])
            if args.adaptive_speculation:
                cmd.append("--speculative-adaptive")
        else:
            block = json.loads((args.draft / "config.json").read_text())["block_size"]
            cmd.extend(["--speculative-num-draft-tokens", block, "--speculative-draft-attention-backend", "fa3"])
    return cmd


async def request(session, args, row, index, deadline):
    await asyncio.sleep(max(0, deadline - time.monotonic()))
    start = time.monotonic()
    output = row["output_tokens"]
    prompt = row["prompt_token_ids"]
    body = {"model": native.MODEL, "input_ids": prompt, "rid": f"pdsd-sglang-{index}",
            "stream": True, "sampling_params": {"temperature": 0.0, "max_new_tokens": output, "ignore_eos": True}}
    measured = {"id": row["request_id"], "study_request_index": index, "arrival": deadline, "start": start,
                "input": len(prompt), "expected_output": output, "d_submit": start, "D_port": GATEWAY_PORT,
                "execution": "SGLang_gateway"}
    tokens, stamps, sizes = [], [], []
    meta = {}
    try:
        async with session.post(native.URL(GATEWAY_PORT, "generate"), json=body) as response:
            if not response.ok:
                raise ValueError(f"SMG returned {response.status}: {(await response.text())[:800]}")
            async for line in response.content:
                if not line.startswith(b"data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == b"[DONE]":
                    break
                received = time.monotonic()
                event = json.loads(chunk)
                meta = event.get("meta_info") or meta
                current = event.get("output_ids")
                if current is None:
                    continue
                if current[:len(tokens)] != tokens:
                    raise ValueError("Native cumulative SSE replaced earlier Target tokens")
                new = len(current) - len(tokens)
                if new:
                    tokens.extend(current[-new:])
                    stamps.extend([received] * new)
                    sizes.append(new)
        if len(tokens) != output:
            raise ValueError(f"Expected {output} tokens, got {len(tokens)}")
        if args.method != "ar" and not meta.get("spec_verify_ct", 0):
            raise ValueError("The native engine did not report any speculative verification")
        gaps = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
        measured.update(status="OK", first_token=stamps[0], tpot_ms=mean(gaps),
                        ttft_ms=(stamps[0] - start) * 1000,
                        arrival_ttft_ms=(stamps[0] - deadline) * 1000, itl_ms=gaps)
    except (ValueError, TimeoutError, aiohttp.ClientError) as error:
        measured.update(status="FAILED", error=str(error))
    return measured | {"tokens": tokens, "token_times": stamps, "sse_groups": sizes, "finish": time.monotonic(),
                       "native_meta": meta}


async def router_ready(session, out, gateway):
    await native.ready(session, gateway)
    until = time.monotonic() + 100
    while time.monotonic() < until:
        if gateway[2].poll() is not None:
            raise RuntimeError("SMG exited while registering its two native workers")
        async with session.get(native.URL(GATEWAY_PORT, "readiness"), timeout=5) as readiness:
            if readiness.ok:
                async with session.get(native.URL(GATEWAY_PORT, "workers"), timeout=5) as response:
                    response.raise_for_status()
                    workers = await response.json()
                if all(f"{HOST}:{port}" in json.dumps(workers) for port in (BASE_PORT, BASE_PORT + 1)):
                    native.write(out / "router_workers.json", workers)
                    return
        await asyncio.sleep(.5)
    raise RuntimeError("SMG did not qualify both intended worker registrations")


async def execute(args, servers, cases):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300),
                                     connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=120),
                                     trust_env=False, read_bufsize=2**20) as session:
        await asyncio.gather(*(native.ready(session, lane) for lane in servers))
        for role, port, _ in servers:
            async with session.get(native.URL(port, "server_info")) as response:
                response.raise_for_status()
                native.write(args.out / f"{role}_server_info.json", await response.json())
            log = (args.out / f"{role}.log").read_text(errors="replace")
            actual = re.findall(r"max_total_num_tokens=(\d+)", log)
            if not actual or int(actual[-1]) != args.cache_tokens:
                raise ValueError(f"{role} did not report the controlled Target KV-token capacity")
        ports = [native.URL(port, "").rstrip("/") for _, port, _ in servers]
        router = [args.python, "-m", "smg.launch_router", "--host", HOST, "--port", GATEWAY_PORT,
                  "--policy", "least_load", "--request-timeout-secs", 240, "--prometheus-host", HOST,
                  "--prometheus-port", METRICS_PORT, "--worker-startup-timeout-secs", 90,
                  "--worker-startup-check-interval", 2]
        if args.mode == "pd":
            router.extend(["--pd-disaggregation", "--prefill", ports[0], BOOTSTRAP_PORT, "--decode", ports[1]])
        else:
            router.extend(["--worker-urls", *ports])
        servers.append(spawn(args.out, "router", GATEWAY_PORT, router, os.environ | {"CUDA_VISIBLE_DEVICES": ""},
                             "35,37,39"))
        await router_ready(session, args.out, servers[-1])
        for case, source, rows, qps in cases:
            warm = await asyncio.gather(*(request(session, args, row, index, time.monotonic())
                                         for index, row in enumerate(rows[:4], 1000000)))
            native.write(args.out / f"{case}-warmup.json", warm)
            if any(r["status"] != "OK" for r in warm):
                raise ValueError(f"Native SGLang warmup failed on {case}")
            out = args.out / case
            out.mkdir()
            await native.snapshot(session, servers[:-1], out, "before")
            start = time.monotonic() + .2
            jobs = [asyncio.create_task(request(session, args, row, index, start + row["arrival_unit_s"] / qps))
                    for index, row in enumerate(rows)]
            failed = 0
            with (out / "requests.jsonl").open("w", buffering=1) as stream:
                for job in asyncio.as_completed(jobs):
                    row = await job
                    failed += row["status"] != "OK"
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            native.write(out / "run.json", {"mode": args.mode, "case": case, "qps": qps, "start": start,
                         "trace_sha256": sha256(source.read_bytes()).hexdigest(), "count": len(rows),
                         "natural": False, "apc": False, "target_capacity_tokens": args.cache_tokens,
                         "runtime": "sglang+smg", "batch_tokens": args.chunk_tokens,
                         "mixed_chunk_requested": args.mixed_chunk, "chunked": True,
                         "prefill_workers": int(args.mode == "pd"),
                         "decode_workers": 1 if args.mode == "pd" else 2})
            await native.snapshot(session, servers[:-1], out, "after")
            if case == "smoke" and failed:
                raise ValueError(f"Native SGLang streaming failed for {failed}/{len(rows)} smoke requests")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("python", "model", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--mode", choices=("dp", "pd"), required=True)
    cli.add_argument("--method", choices=("ar", "eagle3", "dflash"), required=True)
    cli.add_argument("--draft", type=Path)
    cli.add_argument("--cache-tokens", type=int, default=306896)
    cli.add_argument("--case", action="append", required=True)
    cli.add_argument("--limit", type=int, default=64)
    cli.add_argument("--max-model-len", type=int, default=33024)
    cli.add_argument("--chunk-tokens", type=int, default=8192)
    cli.add_argument("--mixed-chunk", action="store_true")
    cli.add_argument("--adaptive-speculation", action="store_true")
    args = cli.parse_args()
    if (args.method != "ar") != bool(args.draft):
        cli.error("The selected native speculation mode requires its pinned drafter")
    if args.chunk_tokens < 16 or args.chunk_tokens % 16 or (args.mixed_chunk and args.mode != "dp"):
        cli.error("Use a page-aligned chunk and a native aggregated mixed arm")
    if args.adaptive_speculation and args.method != "eagle3":
        cli.error("Adaptive speculation is enabled only for the supported EAGLE3 comparison")
    args.out.mkdir(parents=True)
    native.write(args.out / "controller.json", {"mode": args.mode, "method": args.method, "runtime": "sglang+smg"})
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 2:
        cli.error("Use the matched two-H200 lease")
    cases = load_cases(args)
    servers = []
    selected_roles = ("P0", "D0") if args.mode == "pd" else ("R0", "R1")
    try:
        for index, (role, device) in enumerate(zip(selected_roles, devices, strict=True)):
            port = BASE_PORT + index
            env = os.environ | {"CUDA_VISIBLE_DEVICES": device, "OMP_NUM_THREADS": "2"}
            servers.append(spawn(args.out, role, port, role_command(args, role, port), env, CPU[index]))
        asyncio.run(execute(args, servers, cases))
    finally:
        for _, _, child in reversed(servers):
            if child.poll() is None:
                child.terminate()
        for _, _, child in reversed(servers):
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)


if __name__ == "__main__":
    main()
