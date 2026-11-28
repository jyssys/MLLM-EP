"""Measure exact expert and within-expert row splits on two actual CUDA devices."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from vllm.model_executor.layers.fused_moe import fused_experts
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

from ..pd_resource_complementary_parallelism.moe_ep_pairs import Checkpoint, layer_inputs


SHARES = (10, 20, 30, 40, 50)
MODEL_REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(values):
    ordered = sorted(values)
    return {"n": len(values), "min": ordered[0], "p50": median(ordered),
            "p95": ordered[ceil(0.95 * len(values)) - 1], "max": ordered[-1]}


def bytes_of(tensor):
    return tensor.numel() * tensor.element_size()


@dataclass
class LayerInput:
    name: str
    layer: int
    phase: str
    x: torch.Tensor
    ids: torch.Tensor
    probabilities: torch.Tensor
    metadata: dict
    native_output: torch.Tensor | None = None


def route(states, gate, config):
    values, ids, _ = fused_topk(states, F.linear(states, gate), config["num_experts_per_tok"],
                                config["norm_topk_prob"])
    return ids.contiguous(), values.contiguous()


def read_inputs(checkpoint, manifest, contexts, query_rows, docs):
    loaded = json.loads(manifest.read_bytes())
    source = loaded["requests"]
    tokenizer = None
    weights = checkpoint.attention_weights()
    eligible = []
    known = set()
    for row in source:
        if "prompt_token_ids" in row:
            ids = row["prompt_token_ids"]
            key = sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            if row["input_sha256"] != key or row.get("input_tokens") != len(ids) or not loaded.get("nonthinking"):
                raise ValueError("Expected the original frozen non-thinking token input")
        else:
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(checkpoint.path, local_files_only=True)
            ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
            key = sha256(row["prompt"].encode()).hexdigest()
        if key in known:
            continue
        if len(ids) >= max(contexts):
            eligible.append((row, ids, key))
            known.add(key)
        if len(eligible) == docs:
            break
    if len(eligible) != docs:
        raise ValueError(f"Need {docs} original prompts of at least {max(contexts)} tokens, got {len(eligible)}")

    for row, ids, key in eligible:
        request = row["request_id"]
        for length in contexts:
            tokens = torch.tensor(ids[:length], device=checkpoint.device).view(1, -1)
            residual, (q, k, v), norm = layer_inputs(weights, checkpoint.config, tokens)
            for rows in (*query_rows, 1):
                if rows > length:
                    continue
                query = q[:, -rows:].contiguous()
                residual_rows = residual[:, -rows:].contiguous()
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                x = norm(residual_rows, query, k, v).reshape(rows, -1).contiguous()
                end.record()
                end.synchronize()
                expert_ids, probabilities = route(x, weights["mlp.gate.weight"], checkpoint.config)
                phase = "decode_geometry" if rows == 1 else "prefill"
                yield LayerInput(f"{manifest.stem}-{request}-L{length}-Q{rows}", 0, phase, x, expert_ids, probabilities,
                                 {"request_id": request, "prompt_SHA256": key, "context": length,
                                  "input_record_tokens": len(ids), "corpus_extensions": row.get("corpus_extensions"),
                                  "workload": manifest.name, "nonthinking": loaded.get("nonthinking"),
                                  "query_rows": rows, "batch": 1, "source": "original_checkpoint_first_layer_FA3",
                                  "post_attention_norm_cuda_ms": begin.elapsed_time(end)})


def read_captures(path, device):
    entries = json.loads(path.read_bytes())["captures"]
    for item in entries:
        tensor_file = path.parent / item["tensor_file"]
        if "tensor_SHA256" in item and digest(tensor_file) != item["tensor_SHA256"]:
            raise ValueError("Original MoE capture hash changed")
        tensors = load_file(tensor_file, device=str(device))
        yield LayerInput(item["name"], item["layer"], item["phase"], tensors["activation"],
                         tensors["topk_ids"], tensors["topk_weights"], item, tensors.get("expert_output"))


def write_capture(folder, source):
    out = folder / (sha256(source.name.encode()).hexdigest()[:16] + ".safetensors")
    save_file({"activation": source.x.cpu(), "topk_ids": source.ids.cpu(),
               "topk_weights": source.probabilities.cpu()}, str(out))
    return source.metadata | {"name": source.name, "phase": source.phase, "layer": source.layer,
                              "tensor_file": out.name, "tensor_SHA256": digest(out)}


def cuda_check(function, *args, accepted=()):
    error, *values = function(*args)
    if int(error) and error not in accepted:
        raise RuntimeError(f"{function.__name__} failed with {error}")
    return values


class PhysicalPeer:
    def __init__(self, p, d):
        from cuda.bindings import runtime

        self.runtime = runtime
        for local, remote in ((p, d), (d, p)):
            if not torch.cuda.can_device_access_peer(local, remote):
                raise RuntimeError(f"No hardware CUDA peer access from {local} to {remote}")
            with torch.cuda.device(local):
                cuda_check(runtime.cudaDeviceEnablePeerAccess, remote.index, 0,
                           accepted=(runtime.cudaError_t.cudaErrorPeerAccessAlreadyEnabled,))
                runtime.cudaGetLastError()

    def copy(self, dst, src, stream):
        if (dst.device == src.device or dst.shape != src.shape or dst.dtype != src.dtype
                or not dst.is_contiguous() or not src.is_contiguous()):
            raise ValueError("Peer payloads require two matching contiguous CUDA tensors")
        runtime = self.runtime
        handle = runtime.cudaStream_t(stream.cuda_stream)
        cuda_check(runtime.cudaMemcpyPeerAsync, dst.data_ptr(), dst.device.index, src.data_ptr(),
                   src.device.index, bytes_of(src), handle)


def gate(d_state, work_budget_ms, next_native_ms=None, safety_ms=0.0):
    if d_state == "active":
        return False, "ACTIVE_NATIVE_DECODE"
    if d_state == "upcoming" and (next_native_ms is None or next_native_ms < work_budget_ms + safety_ms):
        return False, "NEXT_NATIVE_DEADLINE"
    if d_state not in ("idle", "upcoming"):
        raise ValueError(f"Unknown D admission state {d_state}")
    return True, "IDLE_COMPATIBLE"


def count_plan(ids, total, mode, share):
    hist = torch.bincount(ids.flatten(), minlength=total)
    hot = hist.argsort(descending=True, stable=True)
    if mode == "expert":
        selected = hot[:ceil(share * total / 100)]
        remote = torch.isin(ids, selected)
    elif mode == "expert_rows":
        # Visit genuine observed busiest experts first, but retain rows of all selected experts on P.
        # Flattening preserves the original token/slot order within each independent expert queue.
        order = torch.empty_like(hot)
        order[hot] = torch.arange(total, device=ids.device)
        flat = ids.flatten()
        sorted_slots = order[flat.long()].argsort(stable=True)
        sorted_experts = flat[sorted_slots].long()
        cumulative = hist[hot].cumsum(dim=0) - hist[hot]
        by_id = torch.empty_like(hist)
        by_id[hot] = cumulative
        within = torch.arange(len(flat), device=ids.device) - by_id[sorted_experts]
        # Start with up to 50% of each busiest expert, stopping at the chosen global route budget.
        eligible = sorted_slots[within < hist[sorted_experts] // 2]
        budget = ceil(share * ids.numel() / 100)
        remote = torch.zeros_like(flat, dtype=torch.bool)
        remote[eligible[:budget]] = True
        remote = remote.view_as(ids)
        selected = hot
    elif mode == "token":
        n = max(1, round(share * len(ids) / 100))
        remote = torch.arange(len(ids), device=ids.device)[:, None] >= len(ids) - n
        remote = remote.expand_as(ids)
        selected = hot
    else:
        raise ValueError(f"Unknown allocation {mode}")
    return remote, selected


def null_map(total, device):
    return torch.cat((torch.arange(total, device=device, dtype=torch.int32),
                      torch.full((1,), -1, device=device, dtype=torch.int32)))


@dataclass
class Plan:
    mode: str
    remote: torch.Tensor
    selected: torch.Tensor
    total_experts: int

    def __post_init__(self):
        self.local_rows = (~self.remote).any(dim=1).nonzero().flatten()
        self.remote_rows = self.remote.any(dim=1).nonzero().flatten()
        if not len(self.local_rows) or not len(self.remote_rows):
            raise ValueError("The physical split needs real work on both GPUs")
        self.local_id_mask, self.remote_id_mask, self.p_map, self.d_map = (None,) * 4
        if self.mode == "expert":
            ids = torch.arange(self.total_experts, dtype=torch.int32, device=self.remote.device)
            self.p_map, self.d_map = ids.clone(), torch.full_like(ids, -1)
            self.p_map[self.selected] = -1
            self.d_map[self.selected] = ids[self.selected]
        elif self.mode == "expert_rows":
            self.local_id_mask = self.remote[self.local_rows].contiguous()
            self.remote_id_mask = (~self.remote[self.remote_rows]).contiguous()
            self.p_map = self.d_map = null_map(self.total_experts, self.remote.device)

    def describe(self, original_ids):
        local = torch.bincount(original_ids[~self.remote], minlength=self.total_experts).cpu().tolist()
        remote = torch.bincount(original_ids[self.remote], minlength=self.total_experts).cpu().tolist()
        if sum(local) + sum(remote) != original_ids.numel():
            raise RuntimeError("An original expert assignment was lost")
        split = sum(bool(a and b) for a, b in zip(local, remote, strict=True))
        assert split == 0 or self.mode != "expert", "Whole-expert mode split an expert"
        if self.mode == "expert_rows" and not split:
            raise RuntimeError("Within-expert mode never split an active expert")
        return {"P_route_assignments": sum(local), "D_route_assignments": sum(remote),
                "D_route_fraction": sum(remote) / original_ids.numel(), "P_token_rows": len(self.local_rows),
                "D_unique_token_rows": len(self.remote_rows), "P_expert_rows": local, "D_expert_rows": remote,
                "P_active_experts": sum(bool(i) for i in local), "D_active_experts": sum(bool(i) for i in remote),
                "experts_split_across_P_and_D": split,
                "remote_expert_ids": [i for i, n in enumerate(remote) if n]}


def new_event():
    return torch.cuda.Event(enable_timing=True)


class Experiment:
    def __init__(self, p_weights, d_weights, p_device, d_device, peer):
        self.p_weights, self.d_weights = p_weights, d_weights
        self.p_device, self.d_device = p_device, d_device
        self.peer = peer
        self.pack = torch.cuda.Stream(device=p_device)
        self.local = torch.cuda.Stream(device=p_device)
        self.remote = torch.cuda.Stream(device=d_device)
        self.merge = torch.cuda.Stream(device=p_device)

    @staticmethod
    def expert(inputs, weights, ids, probs, mapping=None):
        return fused_experts(inputs, *weights, probs, ids,
                             global_num_experts=len(mapping) if mapping is not None else -1, expert_map=mapping)

    def native(self, source):
        left, right = new_event(), new_event()
        start = time.perf_counter_ns()
        with torch.cuda.stream(self.local):
            left.record()
            output = self.expert(source.x, self.p_weights, source.ids, source.probabilities)
            right.record()
        right.synchronize()
        return output, {"cuda_ms": left.elapsed_time(right),
                        "host_ms": (time.perf_counter_ns() - start) / 1e6}

    def native_graph(self, source):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self.local):
            with torch.cuda.graph(graph, stream=self.local, capture_error_mode="thread_local"):
                output = self.expert(source.x, self.p_weights, source.ids, source.probabilities)

        def replay():
            left, right = new_event(), new_event()
            start = time.perf_counter_ns()
            with torch.cuda.stream(self.local):
                left.record()
                graph.replay()
                right.record()
            right.synchronize()
            return output, {"cuda_ms": left.elapsed_time(right),
                            "host_ms": (time.perf_counter_ns() - start) / 1e6}

        return replay

    def buffers(self, source, plan):
        names = ("x", "ids", "scales")
        source_tensors = (source.x, source.ids, source.probabilities)
        tensors = {}
        rows = len(plan.remote_rows)
        for name, tensor in zip(names, source_tensors, strict=True):
            shape = (rows, tensor.shape[-1])
            tensors[name] = (tensor.new_empty(shape), torch.empty(shape, device=self.d_device, dtype=tensor.dtype))
        if plan.d_map is not None:
            tensors["map"] = (plan.d_map, torch.empty_like(plan.d_map, device=self.d_device))
        tensors["result"] = (source.x.new_empty((rows, source.x.shape[-1])), None)
        return tensors

    def split(self, source, plan, buffers, decode_probe=None):
        origin, packed, local_begin, local_end, transfer_begin, sent = (new_event() for _ in range(6))
        remote_end, return_begin, return_end, final = (new_event() for _ in range(4))
        wall = time.perf_counter_ns()
        with torch.cuda.stream(self.pack):
            origin.record()
            if plan.mode == "token":
                start = len(plan.local_rows)
                inputs = {name: tensor[start:] for name, tensor in
                          (("x", source.x), ("ids", source.ids), ("scales", source.probabilities))}
            else:
                inputs = {name: buffers[name][0] for name in ("x", "ids", "scales")}
                torch.index_select(source.x, 0, plan.remote_rows, out=inputs["x"])
                torch.index_select(source.ids, 0, plan.remote_rows, out=inputs["ids"])
                torch.index_select(source.probabilities, 0, plan.remote_rows, out=inputs["scales"])
            if plan.remote_id_mask is not None:
                buffers["ids"][0].masked_fill_(plan.remote_id_mask, plan.total_experts)
            packed.record()
        with torch.cuda.stream(self.local):
            local_begin.record()
            if plan.mode == "token" or len(plan.local_rows) == len(source.x):
                stop = len(plan.local_rows)
                x, local_ids, scales = source.x[:stop], source.ids[:stop], source.probabilities[:stop]
            else:
                x, local_ids, scales = (tensor[plan.local_rows] for tensor in
                                       (source.x, source.ids, source.probabilities))
            if plan.local_id_mask is not None:
                local_ids = local_ids.clone()
                local_ids.masked_fill_(plan.local_id_mask, plan.total_experts)
            p = self.expert(x, self.p_weights, local_ids, scales, plan.p_map)
            local_end.record()
        with torch.cuda.stream(self.remote):
            self.remote.wait_event(packed)
            transfer_begin.record()
            for name in ("x", "ids", "scales", "map"):
                if name in buffers:
                    src, dst = buffers[name]
                    self.peer.copy(dst, inputs.get(name, src), self.remote)
            sent.record()
            d = self.expert(buffers["x"][1], self.d_weights, buffers["ids"][1], buffers["scales"][1],
                            buffers["map"][1] if "map" in buffers else None)
            remote_end.record()
            if decode_probe is not None:
                decode_before, decode_after = new_event(), new_event()
                decode_before.record()
                self.expert(decode_probe.x, self.d_weights, decode_probe.ids, decode_probe.probabilities)
                decode_after.record()
        with torch.cuda.stream(self.merge):
            self.merge.wait_event(remote_end)
            return_begin.record()
            self.peer.copy(buffers["result"][0], d, self.merge)
            return_end.record()
            self.merge.wait_event(local_end)
            if plan.mode == "token":
                merged = torch.cat((p, buffers["result"][0]))
            else:
                merged = torch.zeros_like(source.x)
                merged.index_copy_(0, plan.local_rows, p)
                merged.index_add_(0, plan.remote_rows, buffers["result"][0])
            final.record()
        final.synchronize()
        result = {"cuda_ms": origin.elapsed_time(final), "host_ms": (time.perf_counter_ns() - wall) / 1e6,
                  "pack_cuda_ms": origin.elapsed_time(packed),
                  "P_work_cuda_ms": local_begin.elapsed_time(local_end),
                  "P_to_D_cuda_ms": transfer_begin.elapsed_time(sent),
                  "D_work_cuda_ms": sent.elapsed_time(remote_end),
                  "D_to_P_cuda_ms": return_begin.elapsed_time(return_end),
                  "join_enclosure_cuda_ms": return_end.elapsed_time(final)}
        if decode_probe is not None:
            decode_after.synchronize()
            result["queued_decode_after_D_copy_begin_cuda_ms"] = transfer_begin.elapsed_time(decode_before)
            result["queued_decode_expert_cuda_ms"] = decode_before.elapsed_time(decode_after)
        return merged, result

    def probe(self, source, decode_input, plan, buffers, d_budget, next_ms, safety):
        # Explicitly prove that a next decode can be delayed by an already submitted expert step.
        # CUDA FIFO for one conservative D execution stream isolates the release boundary.
        control = new_event()
        finish = new_event()
        with torch.cuda.stream(self.remote):
            control.record()
            self.expert(decode_input.x, self.d_weights, decode_input.ids, decode_input.probabilities)
            finish.record()
        finish.synchronize()
        baseline = control.elapsed_time(finish)
        decisions = {}
        for state in ("idle", "upcoming", "active"):
            allowed, decision = gate(state, d_budget, next_ms, safety)
            decisions[state] = {"allowed": allowed, "decision": decision}
        _, elapsed = self.split(source, plan, buffers, decode_probe=decode_input)
        return {"actual_decode_expert_baseline_cuda_ms": baseline, "admission": decisions,
                "unexpected_arrival_fifo_enclosure": elapsed,
                "scope": "Controlled expert-kernel FIFO worst-case enclosure when a real next Decode-geometry"
                " expert op is queued after the already admitted Prefill quantum. Regular decisions reject active"
                " or insufficient time. No full Engine or TPOT/ITL claim."}


def sample(fn, samples):
    for _ in range(3):
        fn()
    runs = []
    for _ in range(samples):
        output, event = fn()
        runs.append(event)
    return output, runs


def errors(reference, output):
    lhs, rhs = reference.float(), output.float()
    residual = rhs - lhs
    finite = bool(torch.isfinite(rhs).all())
    return {"finite": finite, "bitwise_equal": torch.equal(reference, output),
            "max_abs_error": float(residual.abs().max()),
            "relative_l2": float(residual.norm() / lhs.norm().clamp_min(1e-12))}


def capture_valid(source, total, hidden):
    if (source.x.dtype != torch.bfloat16 or source.ids.dtype != torch.int32
            or source.probabilities.dtype != torch.float32 or source.x.shape[-1] != hidden
            or source.ids.shape != source.probabilities.shape or len(source.x) != len(source.ids)
            or bool((source.ids < 0).any()) or bool((source.ids >= total).any())
            or float((source.probabilities.sum(dim=-1) - 1).abs().max()) > 1e-5):
        raise ValueError("Original activation or route layout changed")


def context_key(source):
    return tuple(source.metadata.get(key) for key in ("workload", "context", "request_id"))


def physical(source, experiment, total, hidden, samples, shares, decode_input, output, rel_l2_limit):
    capture_valid(source, total, hidden)
    p, d = experiment.p_device, experiment.d_device
    torch.cuda.synchronize(p)
    torch.cuda.synchronize(d)
    native, native_times = sample(lambda: experiment.native(source), samples)
    first, _ = experiment.native(source)
    baseline_correctness = errors(first, native)
    if not baseline_correctness["bitwise_equal"]:
        raise ValueError("Native A/A expert implementation has changed for the same input geometry")
    actual_native = errors(source.native_output, native) if source.native_output is not None else None
    native_controls = {"eager": native_times}
    graph_error = None
    try:
        graph_replay = experiment.native_graph(source)
        graph_output, graph_times = sample(graph_replay, samples)
        graph_comparison = errors(native, graph_output)
        if not graph_comparison["bitwise_equal"]:
            raise ValueError("Original local CUDA Graph differs from the eager reference")
        native_controls["cuda_graph"] = graph_times
    except RuntimeError as exc:
        graph_error = str(exc)
    baseline_name, strongest_native_times = min(
        native_controls.items(), key=lambda item: median(row["cuda_ms"] for row in item[1]))
    baseline_median = median(x["cuda_ms"] for x in strongest_native_times)
    results = {}
    token_by_rows = {}
    if actual_native and (not actual_native["finite"] or actual_native["relative_l2"] > rel_l2_limit):
        raise ValueError("Physical expert kernel differs from original worker output beyond the numerical gate")

    def setup(mode, share):
        times = []
        for _ in range(6):
            start = time.perf_counter_ns()
            remote, picked = count_plan(source.ids, total, mode, share)
            plan = Plan(mode, remote, picked, total)
            torch.cuda.synchronize(p)
            times.append((time.perf_counter_ns() - start) / 1e6)
        return plan, summarize(times[1:])

    def evaluate(plan, setup_times, requested):
        buffers = experiment.buffers(source, plan)
        answer, elapsed = sample(lambda: experiment.split(source, plan, buffers), samples)
        comparison = errors(native, answer)
        layout = plan.describe(source.ids)
        forward_bytes = sum(bytes_of(t[0]) for n, t in buffers.items() if n != "result")
        return_bytes = bytes_of(buffers["result"][0])
        times = {key: summarize([row[key] for row in elapsed]) for key in elapsed[0]}
        probe = {}
        if decode_input is not None and requested == 30:
            probe = experiment.probe(source, decode_input, plan, buffers, times["cuda_ms"]["p95"], 0.0, 0.05)
        return {"plan": layout, "requested_share_pct": requested, "correctness": comparison,
                "numerical_gate_pass": comparison["finite"] and comparison["relative_l2"] <= rel_l2_limit,
                "timing": times, "raw_timing": elapsed, "online_plan_setup_diagnostic_ms": setup_times,
                "P_to_D_logical_bytes": forward_bytes, "D_to_P_logical_bytes": return_bytes,
                "expert_path_reduction": 1 - times["cuda_ms"]["p50"] / baseline_median,
                "conservative_D": probe}

    for share in shares:
        for mode in ("token", "expert", "expert_rows"):
            desired = f"{mode}_{share}"
            plan, setup_times = setup(mode, share)
            results[desired] = evaluate(plan, setup_times, share)
            if mode == "token":
                token_by_rows[len(plan.remote_rows)] = desired
            else:
                routed = results[desired]["plan"]["D_route_assignments"]
                n = max(1, min(len(source.x) - 1, round(routed / source.ids.shape[-1])))
                if n not in token_by_rows:
                    token_share = 100 * n / len(source.x)
                    matched, measure = setup("token", token_share)
                    token_by_rows[n] = f"token_work_matched_{n}"
                    results[token_by_rows[n]] = evaluate(matched, measure, token_share)
                results[desired]["route_count_matched_generic_control"] = token_by_rows[n]
    record = {"source": source.metadata, "name": source.name, "layer": source.layer,
              "geometry": list(source.x.shape), "scope": "Actual BF16 expert kernels and peer transport on two CUDA GPUs.",
              "P_resident_expert_layer_bytes": sum(map(bytes_of, experiment.p_weights)),
              "D_resident_expert_layer_bytes": sum(map(bytes_of, experiment.d_weights)),
              "native_AA": baseline_correctness, "native_capture_agreement": actual_native, "native_graph_error": graph_error,
              "fastest_native_control": baseline_name,
              "native": {key: summarize([x[key] for x in strongest_native_times]) for key in strongest_native_times[0]},
              "native_raw": strongest_native_times, "native_controls_raw": native_controls, "arms": results}
    with output.open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    fastest = min((arm["timing"]["cuda_ms"]["p50"], name) for name, arm in results.items())
    print(source.name, "native_ms", round(baseline_median, 4), "fastest", fastest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--workload", type=Path, action="append")
    sources.add_argument("--captures", type=Path)
    parser.add_argument("--write-captures", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--docs", type=int, default=1)
    parser.add_argument("--context", type=int, nargs="+", default=(8192, 16384))
    parser.add_argument("--query", type=int, nargs="+", default=(128, 512, 2048, 8192, 16384))
    parser.add_argument("--shares", type=int, nargs="+", default=SHARES)
    parser.add_argument("--samples", type=int, default=14)
    parser.add_argument("--relative-l2-limit", type=float, default=0.006)
    args = parser.parse_args()
    if min(args.shares) <= 0 or max(args.shares) >= 100 or args.samples < 2:
        parser.error("Require interior split percentages and at least two measurement repetitions")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        parser.error("Run with exactly the two devices from an authorized lease")
    p, d = torch.device("cuda:0"), torch.device("cuda:1")
    if any(torch.cuda.get_device_capability(device) != (9, 0) for device in (p, d)):
        parser.error("Original configured H200 Hopper kernels require two Hopper accelerators")
    args.out.mkdir(parents=True, exist_ok=False)
    capture_folder = args.out / "captures"
    if args.write_captures:
        capture_folder.mkdir()
    with torch.inference_mode():
        p_checkpoint = Checkpoint(args.model, p)
        peer = PhysicalPeer(p, d)
        config = p_checkpoint.config
        total, hidden = config["num_experts"], config["hidden_size"]
        settings = {
            "evidence": "MEASURED_PHYSICAL", "not_online": True, "model_revision": MODEL_REVISION,
            "model_index_SHA256": digest(p_checkpoint.index_path), "model_config_SHA256": digest(args.model / "config.json"),
            "input_SHA256": {str(file): digest(file) for file in (args.workload or [args.captures])},
            "physical_devices": [torch.cuda.get_device_name(k) for k in (p, d)],
            "native_kernel": "vLLM unquantized Triton fused_experts, original checkpoint BF16",
            "transport": "cudaMemcpyPeerAsync device-device, event-gated P/D compute, physical pack and join",
            "sample_scope": "Frozen real native routing at one block. Setup reported separately. Table excludes serving.",
            "D_weight_replication": "One P layer replica and one D layer replica resident. No run-time weight transfer.",
            "kernel_output_relative_l2_limit": args.relative_l2_limit, "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "code_SHA256": digest(Path(__file__)),
        }
        (args.out / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
        if args.workload:
            fixtures = [source for workload in args.workload
                        for source in read_inputs(p_checkpoint, workload, args.context, args.query, args.docs)]
        else:
            fixtures = list(read_captures(args.captures, p))
        captured = [write_capture(capture_folder, fixture) for fixture in fixtures] if args.write_captures else []
        if captured:
            (capture_folder / "manifest.json").write_text(json.dumps({"captures": captured}, indent=2) + "\n")
        for layer in sorted({fixture.layer for fixture in fixtures}):
            p_weights = p_checkpoint.expert_weights(0, total, layer=layer)
            d_weights = tuple(weight.to(d) for weight in p_weights)
            handle = Experiment(p_weights, d_weights, p, d, peer)
            current = [entry for entry in fixtures if entry.layer == layer]
            decodes = {}
            for entry in current:
                if entry.phase in ("decode", "decode_geometry"):
                    decodes[context_key(entry)] = LayerInput(
                        entry.name, entry.layer, entry.phase, entry.x.to(d), entry.ids.to(d),
                        entry.probabilities.to(d), entry.metadata)
            for fixture in current:
                if fixture.phase == "prefill":
                    physical(fixture, handle, total, hidden, args.samples, args.shares, decodes.get(context_key(fixture)),
                             args.out / "expert_trials.jsonl", args.relative_l2_limit)
            del handle, p_weights, d_weights


if __name__ == "__main__":
    main()
