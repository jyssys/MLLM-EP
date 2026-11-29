"""Measure exact Huginn loop placement and approximate historical recurrence KV reuse."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import importlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version


REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"


class Planes:
    """Exact current rows. Non-anchor history may borrow from its own GPU segment."""

    def __init__(self, capacity, aliases=None, window=0):
        self.capacity = capacity
        self.window = window
        self.aliases = aliases or {}
        self.full = {}
        self.recent = {}
        self.seen = self.start = 0

    def begin(self, rows):
        self.start, self.seen = self.seen, self.seen + rows
        if self.seen > self.capacity:
            raise ValueError("Exceeded prepared KV capacity")

    def get_seq_length(self, _step=0):
        return self.seen

    def update(self, key, value, step, _lookup_strategy=None):
        step = int(step)
        if key.shape[-2] != self.seen - self.start:
            raise ValueError("Invalid Huginn KV append geometry")
        if step not in self.aliases:
            if step not in self.full:
                shape = (*key.shape[:-2], self.capacity, key.shape[-1])
                self.full[step] = (key.new_empty(shape), value.new_empty(shape))
            buffers = self.full[step]
            for buffer, new in zip(buffers, (key, value), strict=True):
                buffer[..., self.start:self.seen, :].copy_(new)
            return tuple(buffer[..., :self.seen, :] for buffer in buffers)
        old = self.recent.get(step)
        keeping = min(self.window, self.start)
        borrowing = self.start - keeping
        if borrowing:
            anchors = self.full[self.aliases[step]]
            pieces = tuple(part[..., :borrowing, :] for part in anchors)
        else:
            pieces = (None, None)
        joined = []
        for i, new in enumerate((key, value)):
            past = [pieces[i]] if borrowing else []
            if keeping:
                past.append(old[i])
            joined.append(torch.cat([*past, new], dim=-2) if past else new)
        if self.window:
            recent = [torch.cat((old[i], new), dim=-2) if keeping else new
                      for i, new in enumerate((key, value))]
            self.recent[step] = tuple(part[..., -self.window:, :].contiguous().clone() for part in recent)
        return tuple(joined)

    def bytes(self):
        return sum(tensor.nbytes for buffers in (self.full, self.recent) for pair in buffers.values() for tensor in pair)


class Loop:
    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        config = model.config
        self.prelude = config.n_layers_in_prelude
        self.layers = config.n_layers_in_recurrent_block
        if (self.prelude, self.layers, config.n_layers_in_coda, config.test_time_noise) != (2, 4, 2, 0):
            raise ValueError("Unexpected Huginn recurrence architecture")

    def frequencies(self, cache):
        return self.model.freqs_cis[:, cache.start:cache.seen]

    def first(self, ids, cache, end):
        cache.begin(ids.shape[-1])
        freqs = self.frequencies(cache)
        hidden = self.model.transformer.wte(ids) * self.model.emb_scale
        logical = torch.tensor(-1, dtype=torch.long)
        for layer in self.model.transformer.prelude:
            logical += 1
            hidden = layer(hidden, freqs, logical, None, cache)
        init = self.model.initialize_state(hidden)
        return hidden, self.recur(hidden, init, cache, 0, end)

    def recur(self, embedded, hidden, cache, start, end):
        freqs = self.frequencies(cache)
        logical = torch.tensor(self.prelude - 1 + start * self.layers, dtype=torch.long)
        for current in range(start, end):
            hidden, logical = self.model.core_block_forward(hidden, embedded, freqs, None, cache, logical, current)
        return hidden

    def last(self, hidden, cache):
        hidden = self.model.transformer.ln_f(hidden)
        logical = torch.tensor(0, dtype=torch.long)
        for layer in self.model.transformer.coda:
            logical -= 1
            hidden = layer(hidden, self.frequencies(cache), logical, None, cache)
        return self.model.lm_head(self.model.transformer.ln_f(hidden)[:, -1]).float()


def aliases_for(start, stop, prelude, width):
    return {prelude + current * width + offset: prelude + (stop - 1) * width + offset
            for current in range(start, stop - 1) for offset in range(width)}


def timing(device, function):
    with torch.cuda.device(device):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        when = time.monotonic_ns()
        start.record()
        result = function()
        end.record()
        end.synchronize()
        return result, {"wall_ms": (time.monotonic_ns() - when) / 1e6, "cuda_ms": start.elapsed_time(end)}


def probe_planes(cache, depth, runner):
    rows = []
    anchor_start = runner.prelude + (depth - 1) * runner.layers
    for recurrence in (0, depth // 4, depth // 2, depth - 2, depth - 1):
        keys, values = [], []
        exact = 0
        for offset in range(runner.layers):
            left = cache.full[runner.prelude + recurrence * runner.layers + offset]
            right = cache.full[anchor_start + offset]
            for index, (source, target) in enumerate(zip(left, right, strict=True)):
                source = source[..., :min(32, cache.seen), :]
                target = target[..., :min(32, cache.seen), :]
                exact += int(torch.equal(source, target))
                (keys if index == 0 else values).append(float(F.cosine_similarity(source.float(), target.float(), dim=-1).mean()))
        rows.append({"recurrence": recurrence, "anchor_recurrence": depth - 1, "exact_tensors": exact,
                     "key_cosine": sum(keys) / len(keys), "value_cosine": sum(values) / len(values)})
    return rows


@torch.inference_mode()
def experiment(p, d, prompt, answers, depth, steps, seed, arm, window):
    pp = arm in {"L1", "L3"}
    approximate = arm in {"L2", "L3"}
    cut = depth // 2
    left = aliases_for(0, cut, p.prelude, p.layers) if approximate else {}
    right = aliases_for(cut, depth, p.prelude, p.layers) if approximate else {}
    capacity = prompt.shape[-1] + max(steps, len(answers))
    pc = Planes(capacity, left if pp else left | right, window)
    dc = Planes(capacity, right, window) if pp else pc
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    records = []

    def step(ids, phase):
        (embedded, hidden), first = timing(p.device, lambda: p.first(ids, pc, cut))
        handoff = None
        payload = 0
        if pp:
            payload = embedded.nbytes + hidden.nbytes
            (embedded, hidden), handoff = timing(d.device, lambda: tuple(
                tensor.to(d.device, non_blocking=True) for tensor in (embedded, hidden)
            ))
            dc.begin(ids.shape[-1])
        dst = d if pp else p
        logits, second = timing(dst.device, lambda: dst.last(dst.recur(embedded, hidden, dc, cut, depth), dc))
        records.append({"phase": phase, "stage_one": first, "stage_two": second,
                        "hidden_handoff": handoff, "hidden_payload_bytes": payload})
        return logits

    started = time.monotonic_ns()
    scores = step(prompt, "prefill")
    prompt_done = time.monotonic_ns()
    tokens = []
    for _ in range(steps):
        token = int(scores.argmax())
        tokens.append(token)
        if len(tokens) < steps:
            scores = step(torch.tensor([[token]], device=p.device), "decode")
    finish = time.monotonic_ns()
    properties = probe_planes(pc, depth, p) if arm == "L0" else None
    if answers:
        pc = Planes(capacity, left if pp else left | right, window)
        dc = Planes(capacity, right, window) if pp else pc
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        scores = step(prompt, "teacher_prefill")
    nll = []
    teacher_top1 = []
    for i, token in enumerate(answers):
        nll.append(float(-scores.log_softmax(dim=-1)[0, token]))
        teacher_top1.append(int(scores.argmax()))
        if i + 1 < len(answers):
            scores = step(torch.tensor([[token]], device=p.device), "teacher_decode")
    return {"arm": arm, "window": window, "depth": depth, "cut": cut, "tokens": tokens, "nll": nll,
            "teacher_top1": teacher_top1, "ttft_ms": (prompt_done - started) / 1e6,
            "e2e_ms": (finish - started) / 1e6, "planes": properties, "p_kv_reserved_bytes": pc.bytes(),
            "d_kv_reserved_bytes": 0 if pc is dc else dc.bytes(), "phases": records}


@torch.inference_mode()
def aa_native(runner, prompt, depth, seed):
    model = runner.model
    module = importlib.import_module(type(model).__module__)
    official = module.HuginnDynamicCache(lookup_strategy="full")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    reference = model(prompt, past_key_values=official, use_cache=True, num_steps=(depth, 0), output_details={
        "return_logits": True, "return_latents": False, "return_head": False, "return_stats": False
    }).logits[:, -1].float()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cache = Planes(prompt.shape[-1])
    _, latent = runner.first(prompt, cache, depth)
    observed = runner.last(latent, cache)
    return {"official_logits_bitwise": torch.equal(reference, observed),
            "official_logits_max_abs_error": float((reference - observed).abs().max()),
            "official_greedy_match": torch.equal(reference.argmax(-1), observed.argmax(-1))}


@torch.inference_mode()
def prefill_pipeline(p, d, prompts, depth, window, approximate, seed):
    cut = depth // 2
    left = aliases_for(0, cut, p.prelude, p.layers) if approximate else {}
    right = aliases_for(cut, depth, p.prelude, p.layers) if approximate else {}
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    def run_first(ids):
        with torch.inference_mode():
            cache = Planes(ids.shape[-1], left, window)
            started = time.monotonic_ns()
            pending, duration = timing(p.device, lambda: p.first(ids, cache, cut))
            return pending, started, time.monotonic_ns(), duration, cache.bytes()

    stages = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        started = time.monotonic_ns()
        work = worker.submit(run_first, prompts[0])
        for i, ids in enumerate(prompts):
            (embedded, hidden), ps, pe, p_duration, p_bytes = work.result()
            payload = embedded.nbytes + hidden.nbytes
            (embedded, hidden), peer = timing(d.device, lambda: tuple(
                tensor.to(d.device, non_blocking=True) for tensor in (embedded, hidden)
            ))
            if i + 1 < len(prompts):
                work = worker.submit(run_first, prompts[i + 1])
            cache = Planes(ids.shape[-1], right, window)
            cache.begin(ids.shape[-1])
            ds = time.monotonic_ns()
            logits, d_duration = timing(d.device, lambda: d.last(d.recur(embedded, hidden, cache, cut, depth), cache))
            stages.append({"p_start_ns": ps, "p_end_ns": pe, "d_start_ns": ds, "d_end_ns": time.monotonic_ns(),
                           "p_timing": p_duration, "d_timing": d_duration, "peer_timing": peer,
                           "p_kv_bytes": p_bytes, "d_kv_bytes": cache.bytes(), "peer_bytes": payload,
                           "token": int(logits.argmax())})
        elapsed = (time.monotonic_ns() - started) / 1e6
    return {"stages": stages, "prefill_wall_ms": elapsed, "approximate_history_storage": approximate, "window": window}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--depth", type=int, choices=(16, 32), default=32)
    parser.add_argument("--lengths", type=int, nargs="+", default=(256, 1024, 2048))
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--windows", type=int, nargs="+", default=(0, 64))
    args = parser.parse_args()
    if args.model.name != REVISION or not torch.cuda.can_device_access_peer(1, 0):
        parser.error("Use the pinned Huginn revision and two peer-accessible GPUs")
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    p, d = [Loop(AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": f"cuda:{device}"}
    ).eval()) for device in (0, 1)]
    context = p.model.config.block_size
    if not (min(args.lengths) > 128 and max(args.lengths) + max(args.steps, 16) <= context and args.steps >= 16):
        parser.error("Use admissible Huginn context lengths and a fixed output of at least 16")
    raw = args.manifest.read_bytes()
    request_rows = json.loads(raw)["requests"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seed = 20261130
    with args.out.open("x", buffering=1) as stream:
        def put(row):
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")

        with args.manifest.open("rb") as manifest:
            with args.model.joinpath("raven_modeling_minimal.py").open("rb") as source:
                put({"kind": "environment", "model": REVISION, "manifest_sha256": file_digest(manifest, "sha256").hexdigest(),
                     "model_code_sha256": file_digest(source, "sha256").hexdigest(), "torch": str(torch.__version__),
                     "transformers": transformers_version, "cuda": torch.version.cuda, "context_limit": context})
        samples = []
        for row in request_rows:
            real = tokenizer.encode(row["prompt"], add_special_tokens=False)
            if len(real) >= max(args.lengths) and row["reference_answers"]:
                samples.append((row, real))
            if len(samples) == args.count:
                break
        if len(samples) != args.count:
            raise ValueError("Insufficient original LongBench requests with answers")
        warm = torch.tensor([samples[0][1][:64]], device=p.device)
        put({"kind": "official_aa", **aa_native(p, warm, args.depth, seed)})
        for arm in ("L0", "L1", "L2", "L3"):
            experiment(p, d, warm, [], args.depth, 2, seed, arm, 64)
        for length in args.lengths:
            placements = []
            for index, (row, real) in enumerate(samples):
                prompt = torch.tensor([real[:length - 128] + real[-128:]], device=p.device)
                placements.append(prompt)
                answer = tokenizer.encode(str(row["reference_answers"][0]), add_special_tokens=False)[:16]
                conditions = [("L0", 0), ("L1", 0), *((arm, w) for w in args.windows for arm in ("L2", "L3"))]
                for arm, window in conditions:
                    record = experiment(p, d, prompt, answer, args.depth, args.steps, seed + index, arm, window)
                    put(record | {"kind": "request", "input": length, "source_id": row["request_id"],
                                  "dataset": row["source"], "answer_tokens": len(answer)})
            exact = prefill_pipeline(p, d, placements, args.depth, 0, False, seed)
            put({"kind": "prefill_pipeline", "input": length, "arm": "L1", **exact})
            for window in args.windows:
                combined = prefill_pipeline(p, d, placements, args.depth, window, True, seed)
                put({"kind": "prefill_pipeline", "input": length, "arm": "L3", **combined,
                     "first_tokens_match": [left["token"] == right["token"] for left, right in
                                            zip(exact["stages"], combined["stages"], strict=True)]})
            print(length, len(samples), flush=True)


if __name__ == "__main__":
    main()
