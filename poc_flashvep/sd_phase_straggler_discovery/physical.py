"""Replay one native iteration after reconstructing the same real serving state."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from time import monotonic_ns

from .campaign import WIDTH


MODULE = "poc_flashvep.sd_phase_straggler_discovery.observer"


def fingerprint(values):
    return sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def decode_work(scheduler, decoder_ids):
    return sum(max(0, req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens)
               for rid in decoder_ids if (req := scheduler.requests.get(rid)) is not None)


def request_state(scheduler, ids):
    return [(req.num_computed_tokens, req.num_output_tokens, fingerprint(list(req.output_token_ids)),
             list(req.spec_token_ids)) for rid in ids if (req := scheduler.requests.get(rid)) is not None]


def step_at_budget(engine, scheduler, cap):
    from torch import cuda

    normal = scheduler.max_num_scheduled_tokens
    scheduler.max_num_scheduled_tokens = cap
    try:
        started = monotonic_ns()
        results = engine.step()
        cuda.synchronize()
        return results, (monotonic_ns() - started) / 1e6
    finally:
        scheduler.max_num_scheduled_tokens = normal


def trial(llm, args, prompts, p_prompt, key, arm, chunk, traced):
    from vllm import SamplingParams

    engine = llm.llm_engine
    scheduler = engine.engine_core.engine_core.scheduler
    decode = [engine.add_request(f"decode-{key}-{i}", {"prompt_token_ids": tokens},
                                 SamplingParams(temperature=0, max_tokens=128, ignore_eos=True))
              for i, tokens in enumerate(prompts)]
    prefill = None
    try:
        for _ in range(64):
            engine.step()
            if all(scheduler.requests[rid].num_output_tokens >= 8 for rid in decode):
                break
        else:
            raise RuntimeError("Could not prime the native drafter with real output tokens")
        prefill = engine.add_request(f"prefill-{key}", {"prompt_token_ids": p_prompt},
                                     SamplingParams(temperature=0, max_tokens=16, ignore_eos=True))
        warm_decode = decode_work(scheduler, decode)
        step_at_budget(engine, scheduler, args.prefill_cursor + warm_decode)
        prompt_state = request_state(scheduler, [prefill])
        if not prompt_state or prompt_state[0][0] != args.prefill_cursor or prompt_state[0][1]:
            raise RuntimeError(f"Different prefill state during physical calibration: {prompt_state}")
        decoder_state = request_state(scheduler, decode)
        prior_output = [list(scheduler.requests[rid].output_token_ids) for rid in decode] if args.capture_output else []
        expected = (WIDTH[args.method] + 1) * len(decode)
        work = decode_work(scheduler, decode)
        if work != expected:
            raise RuntimeError(f"Draft width mismatch before replay: {work} vs {expected}")
        if arm == "pure":
            engine.abort_request(decode, internal=True)
            work = 0
        if traced:
            llm.collective_rpc("composability_start_phase_pressure")
        try:
            outputs, wall = step_at_budget(engine, scheduler, work + chunk)
        finally:
            if traced:
                capture, = llm.collective_rpc("composability_stop_phase_pressure")
        processed_prompt = scheduler.requests[prefill].num_computed_tokens - args.prefill_cursor
        if processed_prompt != chunk:
            raise RuntimeError(f"Native scheduler delivered {processed_prompt} of {chunk} prefill rows")
        output = {request.request_id: list(request.outputs[0].token_ids) for request in outputs}
        if work and any(rid not in output for rid in decode):
            raise RuntimeError("A native decoder output could not be joined to its original request")
        continuations = [output[rid][before[1]:] for rid, before in zip(decode, decoder_state, strict=True)] if work else []
        counts = [scheduler.requests[rid].num_output_tokens - before[1]
                  for rid, before in zip(decode, decoder_state, strict=True)] if work else []
        if list(map(len, continuations)) != counts:
            raise RuntimeError("Native decoder retirement and output materialization have different counts")
        arm_result = {"wall_ms": wall, "prompt_rows": processed_prompt, "decode_rows": work,
                      "decoder_state": decoder_state, "prefill_state": prompt_state,
                      "decode_outputs_sha256": fingerprint(continuations),
                      "decode_output_counts": counts,
                      "committed": sum(counts)}
        if args.capture_output:
            arm_result["per_decoder_output"] = {"prior": prior_output, "step": continuations}
        if traced:
            arm_result["scope_ms"] = {row["phase"]: row["cuda_ms"] for row in capture["events"]}
            arm_result["scope_shapes"] = [{k: row.get(k) for k in ("phase", "graph", "queries", "padded_queries",
                                                                  "valid_proposals", "verifier_draft_rows")}
                                          for row in capture["events"]]
        return arm_result
    finally:
        engine.abort_request([rid for rid in [*decode, prefill] if rid in scheduler.requests], internal=True)


def run(args):
    # The in-process scheduler permits a one-iteration budget change and pins
    # every quantity observed before that change to the native model state.
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", PHASE_SCOPE_STRIDE="1", ELASTIC_SCOPE_STRIDE="1")
    from vllm import LLM, __version__

    width = WIDTH[args.method]
    spec = {"method": args.method, "model": str(args.draft), "num_speculative_tokens": width} if width else None
    max_seqs = 128
    target_cap = 8192
    reserve = max_seqs * (width - 1) if args.method == "dflash" else 0
    llm = LLM(model=str(args.model), dtype="bfloat16", max_model_len=40960, max_num_seqs=max_seqs,
              block_size=16, max_num_batched_tokens=target_cap + reserve, enable_chunked_prefill=True,
              enable_prefix_caching=False, attention_backend="FLASH_ATTN", async_scheduling=False,
              kv_cache_memory_bytes=int(args.cache_gib * 2**30), speculative_config=spec,
              worker_extension_cls=f"{MODULE}.PhaseWorker", scheduler_cls=f"{MODULE}.PhaseScheduler")
    if args.method == "dflash":
        llm.collective_rpc("composability_skip_unused_dflash_queries")
    layout, = llm.collective_rpc("composability_layout")
    if layout["cache_num_blocks"] != args.target_blocks:
        raise RuntimeError("Physical allocation differs from the serving contract")
    requests = json.loads(args.trace.read_text())["requests"]
    max_chunk = max(args.pure_chunks + args.mixed_chunks)
    p_prompt = requests[0]["prompt_token_ids"][:args.prefill_cursor + max_chunk + 16]
    if len(p_prompt) <= args.prefill_cursor + max_chunk:
        raise ValueError("Choose a trace with a real prefill suffix longer than the measured chunk")
    arms = [("mixed", chunk) for chunk in [0, *args.mixed_chunks]] + [("pure", chunk) for chunk in args.pure_chunks]
    randomizer = Random(583161)
    with args.out.open("x", buffering=1) as out:
        def write(**entry):
            out.write(json.dumps(entry, separators=(",", ":")) + "\n")

        write(kind="contract", options={key: str(value) if isinstance(value, Path) else value
                                       for key, value in vars(args).items()}, runtime=__version__, layout=layout,
              trace_sha256=sha256(args.trace.read_bytes()).hexdigest(), prefill_sha256=fingerprint(p_prompt))
        counter = 0
        for context in args.contexts:
            for count in args.batches:
                shapes = [row["prompt_token_ids"][:context] for row in requests[1:count + 1]]
                if len(shapes) != count or any(len(tokens) != context for tokens in shapes):
                    raise ValueError("Frozen prompts are shorter than the registered decode context")
                for rep in range(args.repeats + 1):
                    for arm, chunk in randomizer.sample(arms, len(arms)):
                        for traced in randomizer.sample([False, True], 2) if rep else [False]:
                            counter += 1
                            measured = trial(llm, args, shapes, p_prompt, counter, arm, chunk, traced)
                            write(kind="iteration", context=context, decoders=count, replicate=rep,
                                  warmup=rep == 0, arm=arm, chunk=chunk, traced=traced, **measured)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--draft", type=Path)
    cli.add_argument("--method", choices=tuple(WIDTH), required=True)
    cli.add_argument("--trace", type=Path, required=True)
    cli.add_argument("--cache-gib", type=float, required=True)
    cli.add_argument("--target-blocks", type=int, required=True)
    cli.add_argument("--contexts", type=int, nargs="+", default=[16384, 32768])
    cli.add_argument("--batches", type=int, nargs="+", default=[1, 2])
    cli.add_argument("--prefill-cursor", type=int, default=4096)
    cli.add_argument("--mixed-chunks", type=int, nargs="+", default=[128, 256, 512, 1024])
    cli.add_argument("--pure-chunks", type=int, nargs="+", default=[8064, 8192])
    cli.add_argument("--repeats", type=int, default=4)
    cli.add_argument("--capture-output", action="store_true", help="Retain full tokens for a focused correctness check")
    args = cli.parse_args()
    if bool(WIDTH[args.method]) != bool(args.draft) or min(args.contexts + args.batches + args.pure_chunks
                                                        + args.mixed_chunks) < 1:
        cli.error("Provide actual frozen contexts and the corresponding drafter")
    if max(args.mixed_chunks) + (WIDTH[args.method] + 1) * max(args.batches) > 8192:
        cli.error("The physical arm exceeds the actual scheduled target budget")
    run(args)


if __name__ == "__main__":
    main()
