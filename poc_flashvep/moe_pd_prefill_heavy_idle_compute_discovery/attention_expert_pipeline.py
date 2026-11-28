"""Replay native-shaped Qwen3 MoE attention/expert dependencies on two H200s."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import torch
import torch.nn.functional as F
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe import fused_experts, fused_topk
from vllm.vllm_flash_attn import flash_attn_varlen_func

from ..pd_resource_complementary_parallelism.moe_ep_pairs import Checkpoint
from ..mllm_epd_h200_prefill_heavy_batch_matched.trace import elapsed, intersect, merged


@dataclass
class State:
    hidden: torch.Tensor
    residual: torch.Tensor | None = None
    ready: torch.cuda.Event | None = None

    def value(self):
        return self.hidden if self.residual is None else self.hidden + self.residual


@dataclass
class Geometry:
    batch: int
    query: int
    past: int

    @classmethod
    def parse(cls, value):
        try:
            batch, query, past = (int(n) for n in value.split("x"))
        except ValueError as exc:
            raise argparse.ArgumentTypeError("Expected REQUESTSxQUERY_ROWSxCACHED_PREFIX_ROWS") from exc
        if batch < 2 or batch % 2 or query < 1 or past < 0:
            raise argparse.ArgumentTypeError("Require an even cohort of independent requests and valid context")
        return cls(batch, query, past)

    def name(self):
        return f"{self.batch}x{self.query}x{self.past}"


@dataclass
class Attention:
    weights: dict
    qkv: torch.Tensor
    config: dict

    def normalize(self, hidden, weight, residual=None):
        if residual is not None:
            ops.fused_add_rms_norm(hidden, residual, weight, self.config["rms_norm_eps"])
            return hidden, residual
        out = torch.empty_like(hidden)
        ops.rms_norm(out, hidden, weight, self.config["rms_norm_eps"])
        return out, hidden

    def __call__(self, state, view, prefix):
        hidden, residual = self.normalize(state.hidden, self.weights["input_layernorm.weight"], state.residual)
        dim = self.config["head_dim"]
        widths = [dim * self.config[key] for key in ("num_attention_heads", "num_key_value_heads")]
        q, k, v = F.linear(hidden, self.qkv).flatten(0, 1).split((widths[0], widths[1], widths[1]), dim=-1)
        q = self.normalize(q.unflatten(-1, (-1, dim)), self.weights["self_attn.q_norm.weight"])[0]
        k = self.normalize(k.unflatten(-1, (-1, dim)), self.weights["self_attn.k_norm.weight"])[0]
        ops.rotary_embedding(view.positions, q.flatten(1), k.flatten(1), dim, view.rope, True)
        k = k.unflatten(0, (view.batch, view.query))
        v = v.contiguous().view(view.batch, view.query, -1, dim)
        keys, values = (k, v) if prefix is None else (
            torch.cat((prefix[0], k), dim=1), torch.cat((prefix[1], v), dim=1))
        result = flash_attn_varlen_func(q, keys.flatten(0, 1), values.flatten(0, 1), view.query,
                                       view.cu_query, view.past + view.query, view.cu_kv,
                                       causal=True, fa_version=3)
        output = F.linear(result.view(view.batch, view.query, -1), self.weights["self_attn.o_proj.weight"])
        ffn, residual = self.normalize(output, self.weights["post_attention_layernorm.weight"], residual)
        return ffn, residual, (k, v)


@dataclass
class Expert:
    gate: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor
    topk: int
    renormalize: bool

    def __call__(self, hidden):
        rows = hidden.flatten(0, 1).contiguous()
        weights, indices, _ = fused_topk(rows, F.linear(rows, self.gate), self.topk, self.renormalize)
        output = fused_experts(rows, self.w1, self.w2, weights, indices, global_num_experts=self.w1.shape[0])
        return output.view_as(hidden)


@dataclass
class AttentionView:
    positions: torch.Tensor
    rope: torch.Tensor
    cu_query: torch.Tensor
    cu_kv: torch.Tensor
    batch: int
    query: int
    past: int


class Replica:
    """A native-kernel control with one copy of the selected ordered model layers."""

    def __init__(self, path, device_index, layers, max_context):
        self.device = torch.device("cuda", device_index)
        self.checkpoint = Checkpoint(path, self.device)
        self.layers = []
        config = self.checkpoint.config
        with ExitStack() as shards:
            files = {}
            load = lambda name: self.checkpoint.load(shards, files, name)
            self.embedding = load("model.embed_tokens.weight")
            required = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.o_proj.weight",
                        "self_attn.q_norm.weight", "self_attn.k_norm.weight")
            for index in range(layers):
                root = f"model.layers.{index}."
                weights = {key: load(root + key) for key in required}
                qkv = torch.cat(tuple(load(root + f"self_attn.{projection}_proj.weight") for projection in "qkv"))
                w1, w2 = self.checkpoint.expert_weights(0, config["num_experts"], layer=index)
                expert = Expert(load(root + "mlp.gate.weight"), w1, w2, config["num_experts_per_tok"],
                                config["norm_topk_prob"])
                self.layers.append((Attention(weights, qkv, config), expert))
        dim = config["head_dim"]
        omega = 1 / (config["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        frequencies = torch.outer(torch.arange(max_context, dtype=torch.float32), omega)
        self.rope = torch.cat((frequencies.cos(), frequencies.sin()), dim=-1).to(self.device, torch.bfloat16)
        self.views = {}

    def view(self, batch, query, past):
        key = batch, query, past
        if key not in self.views:
            positions = torch.arange(past, past + query, device=self.device).repeat(batch)
            request = torch.arange(batch + 1, dtype=torch.int32, device=self.device)
            self.views[key] = AttentionView(positions, self.rope, request * query, request * (query + past), *key)
        return self.views[key]

    def forward(self, tokens, prefixes=None):
        # Triton's grouped-expert launcher resolves its stream from the active CUDA device.
        with torch.cuda.device(self.device):
            batch, query = tokens.shape
            past = 0 if prefixes is None else prefixes[0][0].shape[1]
            view = self.view(batch, query, past)
            state = State(F.embedding(tokens, self.embedding))
            caches = []
            for index, (attention, expert) in enumerate(self.layers):
                hidden, residual, cache = attention(state, view, None if prefixes is None else prefixes[index])
                state = State(expert(hidden), residual)
                caches.append(cache)
            return state.value(), caches


def sliced(caches, index):
    return None if caches is None else [(k[index], v[index]) for k, v in caches]


class PeerPipeline:
    """Keep all attention/KV on A. Each microbatch's own expert return gates its next layer."""

    def __init__(self, attention_replica, expert_replica):
        self.a = attention_replica
        self.x = expert_replica
        self.a_core = torch.cuda.Stream(device=self.a.device)
        self.x_core = torch.cuda.Stream(device=self.x.device)
        self.a_to_x = (torch.cuda.Stream(device=self.a.device), torch.cuda.Stream(device=self.x.device))
        self.x_to_a = (torch.cuda.Stream(device=self.x.device), torch.cuda.Stream(device=self.a.device))

    @staticmethod
    def transfer(source, device, source_ready, streams):
        src, dst = streams
        with torch.cuda.device(src.device), torch.cuda.stream(src):
            src.wait_event(source_ready)
            with torch.cuda.device(dst.device), torch.cuda.stream(dst):
                target = torch.empty_like(source, device=device)
                target.copy_(source, non_blocking=True)
                done = dst.record_event()
            source.record_stream(src)
        return target, done

    def forward(self, tokens, prefixes, microbatches, serial):
        groups = tokens.chunk(microbatches, dim=0)
        past = 0 if prefixes is None else prefixes[0][0].shape[1]
        new_caches = [[] for _ in groups]
        outputs = []
        with torch.cuda.device(self.a.device), torch.cuda.stream(self.a_core):
            views = self.a.view(groups[0].shape[0], groups[0].shape[1], past)
            states = [State(F.embedding(group, self.a.embedding)) for group in groups]
        caches = [sliced(prefixes, slice(i * views.batch, (i + 1) * views.batch)) for i in range(microbatches)]
        previous = None
        for index, ((attention, _), (_, expert)) in enumerate(zip(self.a.layers, self.x.layers, strict=True)):
            for micro, state in enumerate(states):
                with torch.cuda.device(self.a.device), torch.cuda.stream(self.a_core):
                    if previous is not None and serial:
                        self.a_core.wait_event(previous)
                    if state.ready is not None:
                        self.a_core.wait_event(state.ready)
                        state.hidden.record_stream(self.a_core)
                    normalized, residual, cache = attention(state, views, None if caches[micro] is None else caches[micro][index])
                    new_caches[micro].append(cache)
                    attention_ready = self.a_core.record_event()
                remote, remote_ready = self.transfer(normalized, self.x.device, attention_ready, self.a_to_x)
                with torch.cuda.device(self.x.device), torch.cuda.stream(self.x_core):
                    self.x_core.wait_event(remote_ready)
                    remote.record_stream(self.x_core)
                    result = expert(remote)
                    expert_ready = self.x_core.record_event()
                local, previous = self.transfer(result, self.a.device, expert_ready, self.x_to_a)
                states[micro] = State(local, residual, previous)
        with torch.cuda.device(self.a.device), torch.cuda.stream(self.a_core):
            for state, cache in zip(states, new_caches, strict=True):
                self.a_core.wait_event(state.ready)
                state.hidden.record_stream(self.a_core)
                outputs.append((state.value(), cache))
        return outputs


def tensor_difference(reference, actual):
    delta = reference.float() - actual.float()
    norm = reference.float().norm().clamp_min(torch.finfo(torch.float32).tiny)
    return {"bitwise": torch.equal(reference, actual), "relative_l2": (delta.norm() / norm).item(),
            "max_abs": delta.abs().max().item(), "rows": actual.shape[0] * actual.shape[1]}


def unite(pieces, device):
    # Some arms return work enqueued on their own peer/compute streams.
    synchronize()
    hidden = torch.cat([output.to(device) for output, _ in pieces])
    cached = [tuple(torch.cat([item.to(device) for item in same_kind]) for same_kind in zip(*layer, strict=True))
              for layer in zip(*(cache for _, cache in pieces), strict=True)]
    return hidden, cached


def evidence_diff(reference, outputs):
    hidden, cache = unite(outputs, reference[0].device)
    return {"hidden": tensor_difference(reference[0], hidden),
            "kv": [{"keys": tensor_difference(k_ref, k), "values": tensor_difference(v_ref, v)}
                   for (k_ref, v_ref), (k, v) in zip(reference[1], cache, strict=True)]}


def max_relative(error):
    return max(error["hidden"]["relative_l2"], *(value["relative_l2"] for layer in error["kv"] for value in layer.values()))


def synchronize():
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)


def measures(arms, samples, warmup):
    for fn in arms.values():
        for _ in range(warmup):
            fn()
        synchronize()
    data = defaultdict(list)
    rotating = list(arms)
    for trial in range(samples):
        shift = trial % len(rotating)
        for label in rotating[shift:] + rotating[:shift]:
            start = time.perf_counter_ns()
            output = arms[label]()
            synchronize()
            data[label].append((time.perf_counter_ns() - start) / 1e6)
            del output
    return dict(data)


def paired_summary(samples, micro_counts):
    best_dp = min((f"dp2_micro{count}" for count in micro_counts), key=lambda name: median(samples[name]))
    reductions = {}
    for count in micro_counts:
        candidate = samples[f"pipeline{count}"]
        comparisons = {}
        for name in (f"serial{count}", f"native_micro{count}", "native_large", best_dp):
            paired = [(base - value) / base for base, value in zip(samples[name], candidate, strict=True)]
            comparisons[name] = {"median_fractional_wall_saving": median(paired),
                                 "minimum_fractional_wall_saving": min(paired),
                                 "maximum_fractional_wall_saving": max(paired),
                                 "positive_pairs": sum(delta > 0 for delta in paired), "pairs": len(paired)}
        reductions[f"pipeline{count}"] = comparisons
    return reductions


def trace_overlap(path, a_index, x_index):
    observations = json.loads(path.read_text())["traceEvents"]
    selected = defaultdict(list)
    peer_events = defaultdict(list)
    for entry in observations:
        if entry.get("ph") != "X" or entry.get("cat") not in ("kernel", "gpu_memcpy"):
            continue
        info = entry["args"]
        span = entry["ts"], entry["ts"] + entry["dur"]
        device = info.get("device", info.get("fromDevice"))
        selected[device, entry["cat"]].append(span)
        if entry["cat"] == "gpu_memcpy" and "PtoP" in entry["name"]:
            peer_events[info["fromDevice"], info["toDevice"]].append((span, info["bytes"]))
    activity = [item for group in selected.values() for item in group]
    if not activity:
        return {"capture": "NO_GPU_ACTIVITY"}
    left, right = min(a for a, _ in activity), max(b for _, b in activity)
    a, x = (merged(selected[index, "kernel"], left, right) for index in (a_index, x_index))
    details = {f"{source}->{destination}": {"copies": len(copies), "bytes": sum(n for _, n in copies),
                  "copy_union_ms": elapsed(merged([span for span, _ in copies], left, right)) / 1000}
               for (source, destination), copies in peer_events.items()}
    return {"a_kernel_ms": elapsed(a) / 1000, "x_kernel_ms": elapsed(x) / 1000,
            "a_x_kernel_overlap_ms": elapsed(intersect(a, x)) / 1000,
            "a_copy_union_ms": elapsed(merged(selected[a_index, "gpu_memcpy"], left, right)) / 1000,
            "x_copy_union_ms": elapsed(merged(selected[x_index, "gpu_memcpy"], left, right)) / 1000,
            "peer_events_by_direction": details}


def select_sequences(workload, length, batch, vocab_size):
    identities = set()
    cohort = []
    tokens = []
    for request in workload["requests"]:
        original = request["prompt_token_ids"]
        source = request["source_id"]
        if len(original) < length or source in identities:
            continue
        supplied = hashlib.sha256(json.dumps(original, separators=(",", ":")).encode()).hexdigest()
        if supplied != request["input_sha256"] or len(original) != request["input_tokens"]:
            raise ValueError(f"Frozen prompt changed: {request['request_id']}")
        if min(original) < 0 or max(original) >= vocab_size:
            raise ValueError(f"Prompt has a token outside Qwen3 vocabulary: {request['request_id']}")
        identities.add(source)
        cohort.append({"request_id": request["request_id"], "source_id": source, "input_sha256": supplied,
                       "original_prompt_tokens": len(original)})
        tokens.append(original[:length])
        if len(tokens) == batch:
            return cohort, torch.tensor(tokens)
    raise ValueError(f"Need {batch} distinct original requests with {length} input rows")


def publish(out, result):
    target = out / "attention_expert_pipeline.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(target)


@torch.inference_mode()
def run(args):
    peers = [torch.cuda.can_device_access_peer(index, 1 - index) for index in range(2)] if torch.cuda.device_count() == 2 else []
    if not peers or not all(peers):
        raise RuntimeError("C requires an approved isolated two-device P2P GPU lease")
    config = json.loads((args.model / "config.json").read_text())
    longest = max(g.query + g.past for g in args.geometry)
    if not 1 <= args.layers <= config["num_hidden_layers"] or longest > config["max_position_embeddings"]:
        raise ValueError("Invalid selected layer count or original context length")
    workload = json.loads(args.workload.read_text())
    replicas = tuple(Replica(args.model, index, args.layers, longest) for index in range(2))
    a, x = replicas
    pipe = PeerPipeline(a, x)
    result = {"evidence": "MEASURED_PHYSICAL", "scope": "Selected original decoder blocks, with local FA3 and "
              "vLLM BF16 expert kernels, physical P2P activation, and distinct whole document sequences. "
              "The executor excludes stock paged scheduling, full model generation and competing Decode.",
              "model": str(args.model), "checkpoint_index_sha256": digest(args.model / "model.safetensors.index.json"),
              "workload_sha256": digest(args.workload), "code_sha256": digest(Path(__file__)),
              "layers": list(range(args.layers)), "requested_samples": args.samples, "warmups_per_arm": args.warmup,
              "torch": torch.__version__, "cuda": torch.version.cuda, "cuda_peer_access_each_way": peers,
              "device": [torch.cuda.get_device_name(i) for i in range(2)], "cases": []}
    for shape in args.geometry:
        label = shape.name()
        sources, host = select_sequences(workload, shape.past + shape.query, shape.batch, config["vocab_size"])
        tokens = tuple(host[:, shape.past:shape.past + shape.query].to(replica.device) for replica in replicas)
        prefix = (None, None) if not shape.past else tuple(
            replica.forward(host[:, :shape.past].to(replica.device))[1] for replica in replicas)

        def local(count, dp=False):
            outputs = []
            geometry = tokens[0].shape[0] // count
            for micro in range(count):
                device = micro % 2 if dp else 0
                cut = slice(micro * geometry, (micro + 1) * geometry)
                outputs.append(replicas[device].forward(tokens[device][cut], sliced(prefix[device], cut)))
            return outputs

        # Eager local work queues independently on each device in the DP arm.
        micro_counts = [count for count in (2, 4) if shape.batch % count == 0]
        arms = {"native_large": lambda: local(1)}
        for count in micro_counts:
            arms.update({f"native_micro{count}": lambda count=count: local(count),
                         f"dp2_micro{count}": lambda count=count: local(count, True),
                         f"serial{count}": lambda count=count: pipe.forward(tokens[0], prefix[0], count, True),
                         f"pipeline{count}": lambda count=count: pipe.forward(tokens[0], prefix[0], count, False)})
        reference = {count: unite(local(count), a.device) for count in (1, *micro_counts)}
        synchronize()
        matched = {name: evidence_diff(reference[1 if not name[-1].isdigit() else int(name[-1])], fn())
                   for name, fn in arms.items()}
        crossed = {f"micro{count}_vs_large": evidence_diff(reference[1], [reference[count]]) for count in micro_counts}
        good = all(max_relative(item) < .02 for item in (*matched.values(), *crossed.values()))
        row = {"geometry": vars(shape), "document_sources": sources, "correctness_matched": matched,
               "correctness_micro_vs_large": crossed, "correctness_gate": good, "microbatch_counts": micro_counts,
               "p2p_activation_bytes_per_direction": shape.batch * shape.query * config["hidden_size"] * 2 * args.layers}
        if good:
            samples = measures(arms, args.samples, args.warmup)
            row["wall_ms"] = {name: {"p50": median(values), "samples": values} for name, values in samples.items()}
            row["paired_makespan_saving"] = paired_summary(samples, micro_counts)
        result["cases"].append(row)
        publish(args.out, result)
        print(label, "correctness", good, {name: round(values["p50"], 4) for name, values in row.get("wall_ms", {}).items()}, flush=True)
        if good and args.profile and shape is args.geometry[0]:
            traces = {}
            count = max(micro_counts)
            for name in (f"native_micro{count}", f"serial{count}", f"pipeline{count}"):
                path = args.out / f"{label}_{name}_trace.json"
                start = time.perf_counter_ns()
                try:
                    with torch.profiler.profile(activities=(torch.profiler.ProfilerActivity.CPU,
                                                           torch.profiler.ProfilerActivity.CUDA)) as profile:
                        inside = time.perf_counter_ns()
                        arms[name]()
                        synchronize()
                        traced_ms = (time.perf_counter_ns() - inside) / 1e6
                    profile.export_chrome_trace(str(path))
                    traces[name] = trace_overlap(path, 0, 1) | {"evidence": "DIAGNOSTIC", "profile_wall_ms": traced_ms,
                                                               "profile_total_collection_ms": (time.perf_counter_ns() - start) / 1e6,
                                                               "trace_sha256": digest(path)}
                except (RuntimeError, OSError) as exc:
                    traces[name] = {"evidence": "DIAGNOSTIC", "capture": "FAILED", "detail": str(exc)}
            row["cuda_overlap"] = traces
            publish(args.out, result)


def digest(path):
    with path.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geometry", nargs="+", type=Geometry.parse, required=True)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 1:
        parser.error("Positive samples and warmups required")
    args.out.mkdir(parents=True)
    run(args)


if __name__ == "__main__":
    main()
