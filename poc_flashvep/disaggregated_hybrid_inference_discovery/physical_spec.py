"""Run lossless greedy draft/verify with resident BF16 weights and actual peer KV."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Barrier, Event
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, CacheLayerMixin


class ResidentLayer(CacheLayerMixin):
    """Write each new row once and expose only the valid dense causal prefix."""

    is_sliding = False

    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.cumulative_length = 0

    def lazy_initialization(self, key_states, value_states):
        self.dtype, self.device = key_states.dtype, key_states.device
        shape = (*key_states.shape[:-2], self.capacity, key_states.shape[-1])
        self.keys = key_states.new_empty(shape)
        self.values = value_states.new_empty(shape)
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        stop = self.cumulative_length + key_states.shape[-2]
        if stop > self.capacity:
            raise ValueError(f"KV append would exceed capacity {self.capacity}")
        self.keys[..., self.cumulative_length:stop, :].copy_(key_states)
        self.values[..., self.cumulative_length:stop, :].copy_(value_states)
        self.cumulative_length = stop
        return self.prefix()

    def prefix(self):
        return (self.keys[..., :self.cumulative_length, :], self.values[..., :self.cumulative_length, :])

    def get_mask_sizes(self, query_length):
        return self.cumulative_length + query_length, 0

    def get_seq_length(self):
        return self.cumulative_length

    def get_max_length(self):
        return -1


def cache_for(model, capacity):
    config = model.config.get_text_config(decoder=True)
    types = getattr(config, "layer_types", None)
    if (types and set(types) != {"full_attention"}) or getattr(config, "use_sliding_window", False):
        raise ValueError(f"This physical cache requires all full causal attention layers, received {types}")
    return Cache(layers=[ResidentLayer(capacity) for _ in range(config.num_hidden_layers)])


def rewind(cache, length):
    if not 0 <= length <= cache.get_seq_length():
        raise ValueError("Cannot rewind outside the committed prefix")
    for layer in cache.layers:
        layer.cumulative_length = length


def copy_cache(source, destination, device):
    transferred = 0
    for src, dst in zip(source.layers, destination.layers, strict=True):
        key, value = src.prefix()
        dst.update(key.to(device, non_blocking=True), value.to(device, non_blocking=True))
        transferred += key.nbytes + value.nbytes
    return transferred


def reserved_bytes(cache):
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers if layer.is_initialized)


@torch.inference_mode()
def measured(device, name, function, events):
    with torch.cuda.device(device):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start = time.monotonic_ns()
        begin.record()
        value = function()
        end.record()
        end.synchronize()
        stop = time.monotonic_ns()
        events.append({
            "name": name, "device": device, "start_ns": start, "end_ns": stop,
            "cuda_interval_ms": begin.elapsed_time(end),
        })
    return value


def forward(model, cache, tokens, **inputs):
    ids = tokens if isinstance(tokens, torch.Tensor) else torch.tensor([tokens], device=model.device)
    return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=ids.shape[-1], **inputs).logits


def top_tokens(model, cache, tokens):
    return forward(model, cache, tokens).argmax(dim=-1)[0].tolist()


def prefill(model, cache, ids, **inputs):
    return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1, **inputs).logits[0, -1]


def propose(model, cache, seed, count):
    # Retain the last proposal as an unprocessed token, exactly as for native AR.
    token = torch.tensor([[seed]], device=model.device)
    candidates = []
    for _ in range(count):
        token = forward(model, cache, token).argmax(dim=-1)
        candidates.append(token)
    return torch.cat(candidates, dim=-1)[0].tolist() if candidates else []


def verify(model, cache, seed, proposals):
    tokens = top_tokens(model, cache, [seed, *proposals])
    accepted = 0
    for proposal, reference in zip(proposals, tokens):
        if proposal != reference:
            break
        accepted += 1
    return accepted, tokens[accepted]


def decode(model, cache, first, count, events, eoses=(), draft=None, draft_cache=None, block=0, early=None,
           draft_position_offset=0, first_block_only=False, compatible_ids=None):
    emitted = [first]
    commits = []
    device = model.device.index
    while len(emitted) < count and emitted[-1] not in eoses:
        start = cache.get_seq_length()
        seed = emitted[-1]
        draft_start = start + draft_position_offset
        unsupported_seed = draft is not None and compatible_ids is not None and emitted[-1] not in compatible_ids
        if unsupported_seed:
            draft, early, block = None, None, 0
        max_draft = min(block, count - len(emitted) - 1)
        reused = bool(early is not None and max_draft > 0)
        if reused:
            if not early or len(early) > max_draft:
                raise ValueError("Early proposal is outside the first verification budget")
            candidates, early = early, None
        elif draft is not None and max_draft > 0:
            if draft_cache.get_seq_length() != draft_start:
                raise RuntimeError("Draft and target prefix ownership diverged")
            candidates = measured(
                device, "draft_propose", lambda: propose(draft, draft_cache, seed, max_draft), events
            )
        else:
            candidates = []
        accepted, next_token = measured(
            device, "verify" if candidates else "ar_step", lambda: verify(model, cache, seed, candidates), events
        )
        verified_at = events[-1]["end_ns"]
        chunk = [*candidates[:accepted], next_token]
        for offset, token in enumerate(chunk):
            if token in eoses:
                chunk = chunk[:offset + 1]
                break
        emitted.extend(chunk)
        desired = start + len(chunk)
        rewind(cache, desired)
        if first_block_only:
            draft, block = None, 0
        if draft is not None and candidates and len(emitted) < count and emitted[-1] not in eoses:
            draft_end = desired + draft_position_offset
            if draft_cache.get_seq_length() < draft_end:
                if draft_cache.get_seq_length() != draft_end - 1:
                    raise RuntimeError("Draft repair would skip unprocessed tokens")
                measured(device, "draft_bonus_repair", lambda: top_tokens(draft, draft_cache, [candidates[-1]]), events)
            else:
                rewind(draft_cache, draft_end)
        commits.append({
            "proposed": len(candidates), "accepted": min(accepted, len(chunk)), "committed": len(chunk),
            "verified_at_ns": verified_at, "target_kv_rows": desired, "reused_early": reused,
            "unsupported_draft_seed": unsupported_seed,
            "seed": seed, "candidates": candidates,
        })
    return emitted, commits


@torch.inference_mode()
def once(p, d, draft, ids_p, ids_d, count, block, mode, eoses, executor, draft_chunk=1024):
    events = []
    prompt_count = ids_p.shape[-1]
    capacity = prompt_count + count
    src, dst = cache_for(p, capacity), cache_for(d, capacity)
    small = cache_for(draft, capacity) if mode != "native" else None
    barrier = Barrier(2) if mode in {"early_prefill", "early_tokens", "early_once", "early_bounded"} else None
    ready = Event() if mode == "early_bounded" else None

    def draft_initial():
        if barrier:
            barrier.wait(timeout=30)
        if ready is not None:
            seed = None
            for start_row in range(0, prompt_count, draft_chunk):
                if ready.is_set():
                    return None, None
                ids = ids_d[:, start_row:start_row + draft_chunk]
                if start_row + ids.shape[-1] == prompt_count:
                    seed = measured(1, "draft_prefill", lambda: int(prefill(draft, small, ids).argmax()), events)
                else:
                    measured(1, "draft_prefill", lambda: draft.model(input_ids=ids, past_key_values=small,
                                                                   use_cache=True), events)
            proposals = []
            guess = seed
            for _ in range(min(block, count - 2)):
                if ready.is_set():
                    break
                guess = measured(1, "early_propose", lambda: propose(draft, small, guess, 1)[0], events)
                proposals.append(guess)
            return seed, proposals or None
        seed = measured(1, "draft_prefill", lambda: int(prefill(draft, small, ids_d).argmax()), events)
        if mode not in {"early_tokens", "early_once"}:
            return seed, None
        tokens = measured(1, "early_propose", lambda: propose(draft, small, seed, min(block, count - 2)), events)
        return seed, tokens

    start = time.monotonic_ns()
    future = executor.submit(draft_initial) if barrier else None
    if barrier:
        barrier.wait(timeout=30)
    seed = measured(0, "target_prefill", lambda: int(prefill(p, src, ids_p).argmax()), events)
    if ready is not None:
        ready.set()
    # The early draft owns D's default stream through this finite physical quantum.
    # Waiting here is charged if it overruns the Target prefill.
    predicted, early = future.result() if future else (None, None)
    kv_bytes = measured(1, "peer_target_kv", lambda: copy_cache(src, dst, d.device), events)
    first = time.monotonic_ns()
    if mode == "ordinary":
        predicted, _ = draft_initial()
    early_seed_match = None
    if early is not None:
        early_seed_match = predicted == seed
        if not early_seed_match:
            rewind(small, prompt_count)
            early = None
    one_shot = mode in {"early_once", "early_bounded"}
    use_draft = small is not None and (not one_shot or early is not None)
    tokens, commits = decode(d, dst, seed, count, events, eoses=eoses, draft=draft if use_draft else None,
                             draft_cache=small, block=block if use_draft else 0, early=early,
                             first_block_only=one_shot)
    finish = time.monotonic_ns()
    return {
        "mode": mode, "start_ns": start, "first_ns": first, "end_ns": finish, "tokens": tokens,
        "ttft_ms": (first - start) / 1e6, "e2e_ms": (finish - start) / 1e6,
        "decode_ms": (finish - first) / 1e6, "early_seed_match": early_seed_match, "draft_seed": predicted,
        "target_kv_transfer_bytes": kv_bytes, "target_kv_reserved_bytes": reserved_bytes(dst),
        "draft_kv_reserved_bytes": reserved_bytes(small) if small else 0,
        "events": sorted(events, key=lambda event: event["start_ns"]), "commits": commits,
    }


def register_fa3():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, flash_attention_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    @lru_cache(maxsize=256)
    def offsets(device, size):
        return torch.tensor([0, size], dtype=torch.int32, device=device)

    def attend(module, query, key, value, mask, scaling, dropout=0.0, sliding_window=None, **kwargs):
        if mask is not None or query.shape[0] != 1 or dropout or sliding_window:
            raise ValueError("FA3 physical adapter expects one full, unpadded causal sequence")
        q, k, v = [tensor[0].transpose(0, 1) for tensor in (query, key, value)]
        q_len, k_len = q.shape[0], k.shape[0]
        result = flash_attn_varlen_func(
            q, k, v, max_seqlen_q=q_len, cu_seqlens_q=offsets(q.device, q_len),
            max_seqlen_k=k_len, cu_seqlens_k=offsets(k.device, k_len),
            softmax_scale=scaling, causal=True, fa_version=3,
        )
        return result.unsqueeze(0), None

    ALL_ATTENTION_FUNCTIONS.register("hybrid_fa3", attend)
    ALL_MASK_ATTENTION_FUNCTIONS.register("hybrid_fa3", flash_attention_mask)


def load_model(path, device, cls=AutoModelForCausalLM, attention="sdpa"):
    return cls.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=attention).eval().to(device)


def assert_tokenizer(target_path, draft_path, target, draft):
    a = AutoTokenizer.from_pretrained(target_path)
    b = AutoTokenizer.from_pretrained(draft_path)
    if a.get_vocab() != b.get_vocab() or target.config.vocab_size != draft.config.vocab_size:
        raise ValueError("Target and draft must have identical token ID semantics")
    return {
        "assigned_vocab_size": len(a.get_vocab()), "projection_vocab_size": target.config.vocab_size,
        "target_special_ids": a.all_special_ids, "draft_special_ids": b.all_special_ids,
        "chat_templates_equal": a.chat_template == b.chat_template,
    }


def parameter_bytes(model):
    return sum(parameter.nbytes for parameter in model.parameters())


def capture_once(library, run, prefix):
    from ..pd_resource_complementary_parallelism.kernel_worker import clock

    cupti = ctypes.CDLL(str(library))
    cupti.pd_activity_start.argtypes = [ctypes.c_size_t]
    cupti.pd_activity_timestamp.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    cupti.pd_activity_stop.argtypes = [ctypes.c_char_p]
    for name in ("exported", "dropped", "invalid"):
        getattr(cupti, f"pd_activity_{name}").restype = ctypes.c_uint64
    baseline = run()
    if cupti.pd_activity_start(256):
        raise RuntimeError("Could not initialize kernel-only CUPTI")
    start = clock(cupti)
    try:
        observed = run()
    finally:
        end = clock(cupti)
        status = cupti.pd_activity_stop(os.fsencode(prefix.with_suffix(".csv")))
    follow_up = run()
    values = (baseline, observed, follow_up)
    assessment = {}
    for name in ("ttft_ms", "e2e_ms", "decode_ms"):
        a, b, c = (receipt[name] for receipt in values)
        assessment[name] = [100 * (b / a - 1), 100 * (b / c - 1), 100 * (c / a - 1)]
    # The cohort is one repeated physical prompt. This classification does not qualify online profiling.
    good = status == 0 and (cupti.pd_activity_dropped() + cupti.pd_activity_invalid() == 0) and (
        all(abs(delta) <= 5 for comparisons in assessment.values() for delta in comparisons)
    ) and baseline["tokens"] == observed["tokens"] == follow_up["tokens"]
    return {"evidence": "TRACE_ANALYSIS" if good else "DIAGNOSTIC", "clock_start": start,
            "clock_end": end, "status": status, "kernel_count": cupti.pd_activity_exported(),
            "dropped": cupti.pd_activity_dropped(), "invalid": cupti.pd_activity_invalid(),
            "change_percent": assessment, "clean_before": baseline, "profile": observed, "clean_after": follow_up}


@torch.inference_mode()
def teacher_witness(p, d, ids, candidate, divergent):
    if divergent <= 0 or divergent >= len(candidate["tokens"]):
        return {"witness": "divergence_outside_verification"}
    already_emitted = 1
    for chunk in candidate["commits"]:
        if already_emitted <= divergent < already_emitted + chunk["committed"]:
            break
        already_emitted += chunk["committed"]
    else:
        raise RuntimeError("Missing first divergent commit record")
    block = [chunk["seed"], *chunk["candidates"]]
    offset = divergent - already_emitted
    if offset >= len(block):
        raise RuntimeError("Missing teacher input row")
    capacity = ids.shape[-1] + len(candidate["tokens"]) + len(block)
    src, dst = cache_for(p, capacity), cache_for(d, capacity)
    prefill(p, src, ids)
    torch.cuda.synchronize(p.device)
    copy_cache(src, dst, d.device)
    for token in candidate["tokens"][:already_emitted - 1]:
        forward(d, dst, [token])
    prefix_rows = dst.get_seq_length()
    multi = forward(d, dst, block)[0, offset].float()
    rewind(dst, prefix_rows)
    for token in block[:offset + 1]:
        sequential = forward(d, dst, [token])[0, -1].float()
    def top_and_margin(scores):
        vals, ids = scores.topk(2)
        return {"top1": int(ids[0]), "top2": int(ids[1]), "margin": float(vals[0] - vals[1])}
    return {"witness": "matched_prefix_query_geometry", "prefix_rows": prefix_rows, "multi_query": len(block),
            "single_query": 1, "witness_row": offset, "multi_top": top_and_margin(multi),
            "single_top": top_and_margin(sequential), "bitwise": torch.equal(multi, sequential),
            "logit_max_abs": float((multi - sequential).abs().max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--blocks", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--modes", nargs="+", choices=("ordinary", "early_prefill", "early_tokens", "early_once", "early_bounded"),
                        default=("ordinary", "early_prefill", "early_tokens", "early_once"))
    parser.add_argument("--draft-chunk", type=int, default=1024)
    parser.add_argument("--attention", choices=("sdpa", "fa3"), default="sdpa")
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 2 or not torch.cuda.can_device_access_peer(1, 0):
        parser.error("The physical experiment requires two peer-accessible CUDA devices")
    if args.rows < 1 or min(args.blocks) < 1 or args.draft_chunk < 1:
        parser.error("Choose a positive draft block and row count")
    torch.set_num_threads(2)
    if args.attention == "fa3":
        register_fa3()
    attention = "hybrid_fa3" if args.attention == "fa3" else "sdpa"
    p = load_model(args.target, "cuda:0", attention=attention)
    d = load_model(args.target, "cuda:1", attention=attention)
    draft = load_model(args.draft, "cuda:1", attention=attention)
    tokenizer = assert_tokenizer(args.target, args.draft, p, draft)
    eos = p.generation_config.eos_token_id
    eoses = set(eos if isinstance(eos, (list, tuple)) else (eos,)) if args.natural else set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    modes = ("native", *args.modes)
    with args.out.open("x", buffering=1) as stream, ThreadPoolExecutor(max_workers=1) as executor:
        def put(row):
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")

        put({"kind": "environment", "torch": torch.__version__, "cuda": torch.version.cuda, "tokenizer": tokenizer,
             "physical_devices": [str(torch.cuda.get_device_properties(i).uuid) for i in (0, 1)],
             "model": str(args.target), "draft": str(args.draft), "target_bytes": parameter_bytes(p),
             "draft_bytes": parameter_bytes(draft), "attention": p.config._attn_implementation,
             "natural": args.natural, "blocks": args.blocks, "draft_chunk": args.draft_chunk,
             "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})
        for trial, path in enumerate(args.trace):
            raw = path.read_bytes()
            rows = json.loads(raw)["requests"]
            warm = rows[-1]
            warm_inputs = [torch.tensor([warm["prompt_token_ids"]], device=f"cuda:{i}") for i in (0, 1)]
            for mode in modes:
                once(p, d, draft, *warm_inputs, min(16, warm["output_tokens"]), args.blocks[0], mode, eoses,
                     executor, args.draft_chunk)
            if args.capture and trial == 0:
                capture = lambda: once(p, d, draft, *warm_inputs, min(16, warm["output_tokens"]),
                                       args.blocks[0], "early_once", eoses, executor)
                put({"kind": "kernel_capture", "request_id": warm["request_id"],
                     **capture_once(args.capture, capture, args.out.with_name("physical_kernels.csv"))})
            diagnosed = set()
            for index, row in enumerate(rows[:args.rows]):
                ids = [torch.tensor([row["prompt_token_ids"]], device=f"cuda:{i}") for i in (0, 1)]
                n = row["output_tokens"]
                if n < 16:
                    raise ValueError("Fixed-generation workloads require at least 16 tokens")
                baseline = once(p, d, draft, *ids, n, 0, "native", eoses, executor)
                common = {"kind": "request", "trace": path.name, "trace_sha256": sha256(raw).hexdigest(),
                          "request_id": row["request_id"], "input": ids[0].shape[-1], "output_budget": n}
                put(common | baseline | {"block": 0})
                if index < 2:
                    control = once(p, d, draft, *ids, n, 0, "native", eoses, executor)
                    put(common | control | {"block": 0, "mode": "native_aa",
                                            "exact_output": control["tokens"] == baseline["tokens"]})
                for block in args.blocks:
                    order = modes[1:] if index % 2 == 0 else modes[:0:-1]
                    for mode in order:
                        value = once(p, d, draft, *ids, n, block, mode, eoses, executor, args.draft_chunk)
                        difference = next((i for i, pair in enumerate(zip(value["tokens"], baseline["tokens"], strict=False))
                                           if pair[0] != pair[1]), None)
                        if difference is None and len(value["tokens"]) != len(baseline["tokens"]):
                            difference = min(len(value["tokens"]), len(baseline["tokens"]))
                        put(common | value | {"block": block, "exact_output": difference is None,
                                              "first_divergent_token": difference})
                        if args.diagnose and difference is not None and mode not in diagnosed:
                            diagnosed.add(mode)
                            put(common | teacher_witness(p, d, ids[0], value, difference) | {
                                "kind": "teacher_witness", "mode": mode, "block": block, "offset": difference,
                            })
            print(path, len(rows[:args.rows]), flush=True)


if __name__ == "__main__":
    main()
