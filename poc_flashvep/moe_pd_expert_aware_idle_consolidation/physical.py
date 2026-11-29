"""Measure true model forwards with original KV and matched Decode groups."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from ..moe_pd_prefill_heavy_idle_compute_discovery.study import MODEL_REVISION


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def inputs(root, length, count):
    path = root / f"{length}x64-n128.json"
    data = json.loads(path.read_text())
    unique = {}
    for row in data["requests"]:
        unique.setdefault(row["source_id"], row)
    # Select before observing timing or routing.
    rows = sorted(unique.values(), key=lambda row: hashlib.sha256(
        ("expert-aware:" + row["source_id"]).encode()).digest())[:count]
    if len(rows) != count or any(len(row["prompt_token_ids"]) != length for row in rows):
        raise ValueError(f"Expected {count} distinct exact-length prompts from {path}")
    return rows


class ForwardClock:
    """Time EngineCore launches on the GPU stream. Read events after each group."""

    def __init__(self, executor, scheduler, torch):
        self.torch = torch
        self.scheduler = scheduler
        self.execute = executor.execute_model
        self.records = []
        executor.execute_model = self.measure

    def measure(self, schedule, *args, **kwargs):
        if not schedule.total_num_scheduled_tokens:
            return self.execute(schedule, *args, **kwargs)
        prompt_tokens = 0
        output_rows = 0
        cached = schedule.scheduled_cached_reqs
        previously_computed = dict(zip(cached.req_ids, cached.num_computed_tokens))
        for request_id, scheduled in schedule.num_scheduled_tokens.items():
            request = self.scheduler.requests[request_id]
            remaining = max(0, request.num_prompt_tokens - previously_computed.get(request_id, 0))
            prompt_tokens += min(remaining, scheduled)
            output_rows += max(0, scheduled - remaining)
        first = self.torch.cuda.Event(enable_timing=True)
        last = self.torch.cuda.Event(enable_timing=True)
        first.record()
        result = self.execute(schedule, *args, **kwargs)
        last.record()
        self.records.append((prompt_tokens, output_rows, first, last))
        return result

    def drain(self):
        self.torch.cuda.synchronize()
        rows = [{"prompt_rows": p, "decode_rows": d, "forward_ms": start.elapsed_time(end)}
                for p, d, start, end in self.records]
        self.records.clear()
        return rows


class NativeRunner:
    def __init__(self, model, route_capture):
        import torch
        from vllm import EngineArgs, LLMEngine
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        self.output_kind = RequestOutputKind.FINAL_ONLY
        self.sampling_params = SamplingParams
        self.engine = LLMEngine.from_engine_args(EngineArgs(
            model=str(model), dtype="bfloat16", max_model_len=32768,
            block_size=16, max_num_batched_tokens=16384, max_num_seqs=128,
            kv_cache_memory_bytes=48 * 1024 ** 3, tensor_parallel_size=1,
            attention_backend="FLASH_ATTN", generation_config="vllm",
            enable_prefix_caching=False, enable_chunked_prefill=True,
            enable_return_routed_experts=route_capture, async_scheduling=False,
            disable_log_stats=True,
            skip_tokenizer_init=True,
        ))
        self.core = self.engine.engine_core.engine_core
        self.scheduler = self.core.scheduler
        self.clock = ForwardClock(self.core.model_executor, self.scheduler, torch)
        self.sequence = 0

    def run(self, rows, output_tokens, retention, keep_prompt_routes=False):
        """Prepare one real prefix at a time; then release all first sampled tokens."""
        params = self.sampling_params(
            temperature=0, max_tokens=output_tokens, ignore_eos=True,
            detokenize=False, output_kind=self.output_kind,
            routed_experts_prompt_start=0 if keep_prompt_routes else len(rows[0]["prompt_token_ids"]) - 1,
        )
        held = []
        request_ids = {}
        started = time.monotonic()
        try:
            for position, row in enumerate(rows):
                self.sequence += 1
                external_id = f"locality-{self.sequence}"
                request_id = self.engine.add_request(external_id, {
                    "prompt_token_ids": row["prompt_token_ids"],
                }, params)
                request_ids[external_id] = position
                route_request = self.scheduler.requests[request_id]
                while not route_request.num_output_tokens:
                    if self.engine.step():
                        raise RuntimeError("A request ended while preparing its prefix")
                if self.scheduler.running != [route_request] or route_request.num_output_tokens != 1:
                    raise RuntimeError("Separated KV preparation did not yield exactly one sample")
                # Native GPUModelRunner retains all unscheduled request state and Paged KV.
                # Temporary removal is confined to the offline physical control.
                held.append(self.scheduler.running.pop())
        finally:
            self.scheduler.running.extend(held)
        prefix_ms = (time.monotonic() - started) * 1000
        prefix = self.clock.drain()
        prefix_span = [started, time.monotonic()]
        decoded = {}
        started = time.monotonic()
        while self.engine.has_unfinished_requests():
            for request in self.engine.step():
                if request.finished:
                    decoded[request_ids[request.request_id]] = request.outputs[0]
        decode_ms = (time.monotonic() - started) * 1000
        steps = self.clock.drain()
        if len(steps) != output_tokens - 1 or any(
            step["decode_rows"] != len(rows) or step["prompt_rows"] for step in steps
        ):
            raise RuntimeError(f"Decode-only geometry changed: {len(steps)} steps for B{len(rows)}/O{output_tokens}")
        if sum(step["prompt_rows"] for step in prefix) != sum(len(row["prompt_token_ids"]) for row in rows):
            raise RuntimeError("Prefix was not fully computed")
        if len(decoded) != len(rows) or any(len(out.token_ids) != output_tokens for out in decoded.values()):
            raise RuntimeError("Missing Native samples")
        if len(self.scheduler.running) or self.scheduler.get_num_unfinished_requests():
            raise RuntimeError("Native scheduler did not retire the group")
        result = {
            "prefix": prefix, "steps": [step["forward_ms"] for step in steps],
            "prefix_wall_ms": prefix_ms, "decode_wall_ms": decode_ms,
            "prefix_span": prefix_span, "decode_span": [started, time.monotonic()],
        }
        if retention:
            result["tokens"] = [list(decoded[i].token_ids) for i in range(len(rows))]
        routes = [decoded[i].routed_experts for i in range(len(rows))]
        if not keep_prompt_routes:
            # The runtime always returns at least the last prompt row. The
            # remainder is one actual router record per decode input token.
            routes = [route[1:] if route is not None else None for route in routes]
        return result, routes


def route_stats(routes):
    # Layout: token, actual MoE layer, the Native Router's Top-K IDs.
    layers = routes.shape[1]
    return np.stack([np.bincount(routes[:, layer, :].reshape(-1), minlength=128)
                     for layer in range(layers)]).astype(np.int32)


def validate_routes(routes, tokens):
    if routes is None or routes.shape != (tokens, 48, 8):
        raise RuntimeError(f"Unexpected route geometry {getattr(routes, 'shape', None)} for {tokens} tokens")
    if routes.min() < 0 or routes.max() > 127 or np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0):
        raise RuntimeError("Expected distinct router-selected Expert IDs in every Top-8 row")


def union_by_step(route_arrays):
    routed = np.stack(route_arrays)
    words = np.zeros(routed.shape[:-1], dtype=np.uint64)
    upper = np.zeros_like(words)
    for slot in range(routed.shape[-1]):
        ids = routed[..., slot].astype(np.uint64)
        bits = np.left_shift(np.uint64(1), ids % 64)
        words |= np.where(ids < 64, bits, 0)
        upper |= np.where(ids >= 64, bits, 0)
    return (
        np.bitwise_count(np.bitwise_or.reduce(words, axis=0))
        + np.bitwise_count(np.bitwise_or.reduce(upper, axis=0))
    ).mean(axis=-1).tolist()


def save_row(file, obj):
    file.write(json.dumps(obj, separators=(",", ":")) + "\n")
    file.flush()


def run_profiles(args, runner, all_rows):
    records = args.out / "prefill_and_single_decode.jsonl"
    archive = {}
    with records.open("x") as file:
        for length, rows in all_rows.items():
            runner.run(rows[:1], args.output, False)
            for repeat in range(args.repeats):
                order = list(range(len(rows)))
                random.Random(10889 + repeat).shuffle(order)
                for i in order:
                    result, observed = runner.run([rows[i]], args.output, True, args.capture)
                    result.update(length=length, index=i, repeat=repeat, source=rows[i]["source_id"])
                    if args.capture:
                        routes = observed[0]
                        validate_routes(routes, length + args.output - 1)
                        if repeat == 0:
                            prefix = routes[:length]
                            archive[f"full_{length}_{i}"] = route_stats(prefix)
                            archive[f"last_{length}_{i}"] = route_stats(prefix[-128:])
                            archive[f"one_{length}_{i}"] = route_stats(prefix[-1:])
                            archive[f"decode_{length}_{i}"] = routes[length:].astype(np.uint8)
                    save_row(file, result)
                print(f"Profiles {length} repeat {repeat + 1}/{args.repeats}", flush=True)
    if args.capture:
        np.savez_compressed(args.out / "route_signatures.npz", **archive)


def run_matched(args, runner, all_rows):
    groups = json.loads(args.groups.read_text())
    with (args.out / "matched_decode.jsonl").open("x") as file:
        for key, variants in groups.items():
            length, size = map(int, key.split("/"))
            rows = all_rows[length]
            policy = list(variants)
            if len(policy) != 3 or any(
                sorted(i for group in grouped for i in group) != list(range(len(rows)))
                or any(len(group) != size for group in grouped) for grouped in variants.values()
            ):
                raise ValueError("Each group policy must run the same request roster and batch shape")
            reference = list(range(size))
            runner.run([rows[i] for i in reference], args.output, False)
            for repeat in range(args.repeats):
                order = policy if repeat % 2 == 0 else [policy[1], policy[0], policy[2]]
                for name in order:
                    group_sequence = list(enumerate(variants[name]))
                    random.Random(5788 + repeat).shuffle(group_sequence)
                    for group_number, group in group_sequence:
                        keep_tokens = repeat == 0
                        result, observed = runner.run([rows[i] for i in group], args.output, keep_tokens)
                        result.update(length=length, batch_size=size, grouping=name, repeat=repeat,
                                      group_number=group_number, prompt_indices=group)
                        if args.capture:
                            for routes in observed:
                                validate_routes(routes, args.output - 1)
                            result["active_union_by_step"] = union_by_step(observed)
                        save_row(file, result)
                print(f"Matched {key} repeat {repeat + 1}/{args.repeats}", flush=True)


def run_operator_audit(args, runner, all_rows):
    from ..pd_resource_complementary_parallelism.kernel_worker import KernelActivityWorker

    groups = json.loads(args.groups.read_text())
    os.environ["PD_ACTIVITY_LIBRARY"] = str(args.activity_library.resolve(strict=True))
    os.environ["PD_ACTIVITY_OUTPUT"] = str(args.out.resolve() / "activity")
    os.environ.setdefault("PD_ACTIVITY_BUFFER_MIB", "1024")
    worker = KernelActivityWorker()
    for rows in all_rows.values():
        runner.run(rows[:1], args.output, False)
    for size in (4, 8):
        runner.run(all_rows[16384][:size], args.output, False)

    worker.study_activity_start()
    try:
        with (args.out / "operator_ranges.jsonl").open("x") as file:
            for length, rows in all_rows.items():
                for index, row in enumerate(rows[:3]):
                    result, _ = runner.run([row], args.output, False)
                    save_row(file, result | {"kind": "single", "length": length, "index": index, "batch_size": 1})
            for size in (4, 8):
                for group_id in range(len(groups[f"16384/{size}"]["high"])):
                    for name in ("high", "low", "random"):
                        group = groups[f"16384/{size}"][name][group_id]
                        result, _ = runner.run([all_rows[16384][index] for index in group],
                                               args.output, False)
                        save_row(file, result | {"kind": "grouped", "length": 16384, "batch_size": size,
                                                "grouping": name, "prompt_indices": group})
    finally:
        write(args.out / "activity_status.json", worker.study_activity_stop())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--mode", choices=("profile", "matched", "operator"), required=True)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--activity-library", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 24576])
    parser.add_argument("--primary-n", type=int, default=32)
    parser.add_argument("--secondary-n", type=int, default=16)
    parser.add_argument("--output", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    revision = (args.model / ".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    if revision != MODEL_REVISION:
        parser.error("Unexpected model revision")
    if args.output < 16 or max(args.lengths) + args.output > 32768:
        parser.error("The Fixed output and context must stay inside the study contract")
    if args.mode != "profile" and not args.groups:
        parser.error("Supply the fixed precomputed group manifest")
    if args.mode == "operator" and (args.activity_library is None or args.capture or 16384 not in args.lengths):
        parser.error("Use the kernel-only collector with 16K and routing export disabled for the operator audit")
    args.out.mkdir(parents=True, exist_ok=False)
    all_rows = {length: inputs(args.corpus, length, args.primary_n if length == 16384 else args.secondary_n)
                for length in args.lengths}
    write(args.out / "contract.json", {
        "arguments": vars(args) | {"model": str(args.model), "corpus": str(args.corpus), "out": str(args.out),
                                   "groups": str(args.groups) if args.groups else None,
                                   "activity_library": str(args.activity_library) if args.activity_library else None},
        "model_revision": revision,
        "operator_activity_buffer_mib": int(os.environ.get("PD_ACTIVITY_BUFFER_MIB", "1024"))
        if args.mode == "operator" else None,
        "input_receipts": {length: [{"source_id": row["source_id"], "prompt_sha256": row["input_sha256"]}
                                    for row in rows] for length, rows in all_rows.items()},
    })
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    runner = NativeRunner(args.model, args.capture)
    if args.mode == "profile":
        first_rows = next(iter(all_rows.values()))
        runner.run(first_rows[:2], args.output, True)
        run_profiles(args, runner, all_rows)
    elif args.mode == "matched":
        run_matched(args, runner, all_rows)
    else:
        run_operator_audit(args, runner, all_rows)


if __name__ == "__main__":
    main()
