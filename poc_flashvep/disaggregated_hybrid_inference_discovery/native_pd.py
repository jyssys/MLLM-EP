"""Measure ordinary speculative decoding with the existing exact NIXL PD route."""

import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import aiohttp

from ..moe_pd_prefill_heavy_idle_compute_discovery.backlog_dispatch import BacklogDispatch
from ..pd_resource_complementary_parallelism import native
from ..pd_resource_complementary_parallelism.decode_stream import IsolatedDecodeClient


async def run(args, servers, cases, sidecar=None):
    async with AsyncExitStack() as stack, aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=480),
        connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=120),
        trust_env=False,
    ) as session:
        args.decode_client = await stack.enter_async_context(IsolatedDecodeClient(args.decode_io_cpus))
        await asyncio.gather(*(native.ready(session, server) for server in servers))
        if sidecar:
            from .early_online import EarlyAdmission, prompt_key, wait_ready, worker_session

            draft_session = await stack.enter_async_context(worker_session(args.draft_socket))
            native.write(args.out / "draft-worker.json", await wait_ready(draft_session, sidecar))
            args.early_admission = EarlyAdmission(draft_session, args.draft_store,
                                                  args.out / "draft_admission.jsonl", args.draft_tokens)
        prefill = [port for role, port, _ in servers if role == "P0"]
        decode = [port for role, port, _ in servers if role != "P0"]
        counts = dict.fromkeys(prefill + decode, 0)
        warm = []
        for _, _, rows, _ in cases:
            warm.extend(
                await asyncio.gather(*(
                    native.generate(session, args, row, time.monotonic(), index, prefill, decode, counts)
                    for index, row in enumerate(rows[:4])
                ))
            )
        native.write(args.out / "warmup.json", warm)
        if not all(row["status"] == "OK" for row in warm):
            raise RuntimeError("Native serving warmup failed")
        if sidecar:
            eligible = [row for _, _, inputs, _ in cases for row in inputs
                        if 4096 <= len(row["prompt_token_ids"]) <= 24576]
            representatives = {}
            if eligible:
                by_size = sorted(eligible, key=lambda row: len(row["prompt_token_ids"]))
                representatives = {len(row["prompt_token_ids"]): row for row in (by_size[0], by_size[-1])}
            args.early_admission.mode = "early"
            for row in representatives.values():
                if not args.early_admission.maybe_start(row["prompt_token_ids"], row["output_tokens"], 0, 0):
                    raise RuntimeError("Early drafter warmup did not acquire its exclusive window")
                await args.early_admission.drain()
            args.early_admission.mode = None
        if args.cross_layer_blocks:
            layouts = {}
            for label, port, _ in servers:
                async with session.post(
                    native.URL(port, "collective_rpc"), json={"method": "study_cache_layout"}
                ) as response:
                    layouts[label] = {"status": response.status, "body": await response.text()}
            native.write(args.out / "kv_layout.json", layouts)
        for case in cases:
            name = case[0]
            args.natural = name in args.natural_case
            if name in args.fifo_case or name in args.cap_control or name in args.adaptive_case:
                args.backlog_dispatch = BacklogDispatch(1, 2 if name not in args.cap_control else 0,
                                                        1, args.max_helper_tokens)
            else:
                args.backlog_dispatch = None
            if sidecar:
                args.early_admission.mode = ("adaptive" if name in args.adaptive_case else
                                             "early" if name in args.early_case else None)
                args.early_admission.receipts = args.out / f"{name}_draft_admission.jsonl"
                args.early_admission.reasons.clear()
                keys = Counter(prompt_key(row["prompt_token_ids"]) for row in case[2])
                args.early_admission.repeated_prompts = {key for key, count in keys.items() if count > 1}
            if name == args.profile_case:
                await native.cohort(session, args, servers, case, "_clean_before")
                await native.cohort(session, args, servers, case, "_profile", profiled=True)
                await native.cohort(session, args, servers, case, "_clean_after")
            else:
                await native.cohort(session, args, servers, case)
            if sidecar:
                await args.early_admission.drain()
                native.write(args.out / f"{name}_draft_reasons.json", args.early_admission.reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--draft-method", choices=("draft_model", "eagle3"), default="draft_model")
    parser.add_argument("--draft-tokens", type=int, default=4)
    parser.add_argument("--spec-placement", choices=("decode", "both"), default="decode")
    parser.add_argument("--ngram", action="store_true")
    parser.add_argument("--early-draft", type=Path)
    parser.add_argument("--early-case", action="append", default=[])
    parser.add_argument("--adaptive-case", action="append", default=[])
    parser.add_argument("--cap-control", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--fifo-case", action="append", default=[])
    parser.add_argument("--natural-case", action="append", default=[])
    parser.add_argument("--port", type=int, default=28741)
    parser.add_argument("--mode", choices=("pd", "dp", "prefill"), default="pd")
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--independent-d-batch-tokens", type=int)
    parser.add_argument("--max-seqs", type=int, default=128)
    parser.add_argument("--max-helper-tokens", type=int, default=24_576)
    parser.add_argument("--max-model-len", type=int, default=32_768)
    parser.add_argument("--cache-gib", type=float, default=48)
    parser.add_argument("--p-cpus", default="1,3,5,7,9,11,13,15")
    parser.add_argument("--d-cpus", default="17,19,21,23,25,27,29,31")
    parser.add_argument("--decode-io-cpus", default="41,43")
    parser.add_argument("--cross-layer-blocks", action="store_true")
    parser.add_argument("--apc", action="store_true")
    parser.add_argument("--latency-only", action="store_true")
    parser.add_argument("--profile-case")
    parser.add_argument("--activity-library", type=Path)
    args = parser.parse_args()
    args.model = str(args.model.resolve(strict=True))
    if sum(bool(value) for value in (args.draft, args.ngram, args.early_draft)) > 1:
        parser.error("Select one speculative decoding backend")
    if args.draft or args.ngram:
        if args.mode != "pd" or args.draft_tokens < 1:
            parser.error("Ordinary speculation requires a D engine and positive draft length")
        args.d_speculative_config = {
            "method": "ngram" if args.ngram else args.draft_method,
            "num_speculative_tokens": args.draft_tokens,
        }
        if args.draft:
            args.d_speculative_config["model"] = str(args.draft.resolve(strict=True))
        else:
            args.d_speculative_config.update(prompt_lookup_min=2, prompt_lookup_max=5)
        if args.spec_placement == "both":
            args.p_speculative_config = args.d_speculative_config
    cases = [native.parse_case(case) for case in args.case]
    labels = {name for name, *_ in cases}
    chosen_modes = args.fifo_case + args.natural_case + args.early_case + args.adaptive_case + args.cap_control
    if len(labels) != len(cases) or (set(chosen_modes) - labels):
        parser.error("Use unique cohort names and list each selected mode in --case")
    if (args.early_case or args.adaptive_case) and (not args.early_draft or args.mode != "pd"):
        parser.error("Early drafting requires a resident sidecar and both Native Target workers")
    if args.early_draft and (args.mode != "pd" or not 1 <= args.draft_tokens <= 16):
        parser.error("The sidecar supports PD and a draft block of one to 16 tokens")
    if args.profile_case and (args.profile_case not in labels or not args.activity_library or
                              not args.activity_library.is_file()):
        parser.error("Profiling requires one named cohort and a built CUPTI activity library")
    if (args.fifo_case or args.cap_control) and args.mode != "pd":
        parser.error("FIFO and cap1 controls require both P and D engines")
    if set(args.cap_control) & set(args.fifo_case + args.adaptive_case):
        parser.error("Choose cap1 without assistance or FIFO for each cohort")
    for _, _, rows, qps in cases:
        if qps <= 0 or not rows or any(
            row["output_tokens"] < 16 or len(row["prompt_token_ids"]) + row["output_tokens"] > args.max_model_len
            for row in rows
        ):
            parser.error("Use a positive QPS and an admissible input with an output budget of at least 16 tokens")
    args.attention = "FLASH_ATTN"
    args.capture_launch_environment = True
    args.force_hnd = args.cross_layer_blocks
    args.no_chunk = args.natural = False
    args.p_tp = 1
    args.deflect_at = 0
    args.shape_case = None
    args.out.mkdir(parents=True)
    native.write(args.out / "controller.json", {"argv": [sys.executable, *sys.argv]})
    placement = {"pd": ("P", "D"), "dp": ("R", "R"), "prefill": ("PREF",)}[args.mode]
    servers = []
    draft_temp = None
    sidecar = None
    try:
        if args.early_draft:
            args.early_draft = args.early_draft.resolve(strict=True)
            draft_temp = TemporaryDirectory(prefix="hybrid-draft-")
            args.draft_store = Path(draft_temp.name)
            args.draft_socket = str(args.draft_store / "worker.sock")
            lengths = {len(row["prompt_token_ids"]) for _, _, requests, _ in cases for row in requests}
            os.environ["HYBRID_DRAFT_STORE"] = str(args.draft_store)
            os.environ["HYBRID_DRAFT_LENGTHS"] = ",".join(map(str, sorted(lengths)))
            args.d_speculative_config = {
                "method": "custom_class",
                "model": "poc_flashvep.disaggregated_hybrid_inference_discovery.early_online.FirstBlockProposer",
                "num_speculative_tokens": args.draft_tokens,
            }
            env = os.environ | {"CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"].split(",")[1]}
            command = ["taskset", "--cpu-list", "45,47,49,51", sys.executable, "-m",
                       "poc_flashvep.disaggregated_hybrid_inference_discovery.early_online",
                       "--draft", str(args.early_draft), "--store", str(args.draft_store),
                       "--socket", args.draft_socket]
            native.write(args.out / "draft_launch.json", {"argv": command, "physical": env["CUDA_VISIBLE_DEVICES"]})
            with (args.out / "draft_worker.log").open("x") as log:
                sidecar = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        for device, role in enumerate(placement):
            member = device if role == "R" else 0
            servers.append(native.launch(args, role, member, device, 1, args.port + device))
        asyncio.run(run(args, servers, cases, sidecar))
    finally:
        processes = [process for _, _, process in servers] + ([sidecar] if sidecar is not None else [])
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        if draft_temp is not None:
            ledger = args.draft_store / "verified-inputs.jsonl"
            if ledger.exists():
                shutil.copyfile(ledger, args.out / "draft_verified_inputs.jsonl")
            draft_temp.cleanup()


if __name__ == "__main__":
    main()
