"""Run the frozen whole-expert ownership groups serially on their source GPU."""

import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch

from .expert_physical import (
    Checkpoint, Experiment, Plan, bytes_of, count_plan, digest, errors, new_event, read_captures, sample, summarize,
)
from .expert_reduce import read_trials


class LocalRunner:
    def __init__(self, device, weights):
        self.stream = torch.cuda.Stream(device=device)
        self.weights = weights

    def work(self, args, mapping=None):
        return Experiment.expert(args[0], self.weights, args[1], args[2], mapping)

    def timed(self, operation):
        begin, end = new_event(), new_event()
        wall = time.perf_counter_ns()
        with torch.cuda.stream(self.stream):
            begin.record()
            answer = operation()
            end.record()
        end.synchronize()
        return answer, {"cuda_ms": begin.elapsed_time(end), "host_ms": (time.perf_counter_ns() - wall) * 1e-6}

    def benchmark(self, operation, samples):
        output, eager = sample(lambda: self.timed(operation), samples)
        controls = {"eager": eager}
        graph_issue = None
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream):
                with torch.cuda.graph(graph, stream=self.stream, capture_error_mode="thread_local"):
                    graph_output = operation()

            def issue():
                graph.replay()
                return graph_output

            graphed, raw = sample(lambda: self.timed(issue), samples)
            if not torch.equal(output, graphed):
                raise ValueError("This arm's replays differ between eager and CUDA Graph")
            controls["cuda_graph"] = raw
        except RuntimeError as exc:
            graph_issue = str(exc)
        fastest, timings = min(controls.items(), key=lambda item: median(row["cuda_ms"] for row in item[1]))
        return output, {"fastest": fastest, "graph_issue": graph_issue, "raw": controls,
                        "timing": {key: summarize([row[key] for row in timings]) for key in timings[0]}}


def compact_args(inputs, indices):
    return inputs if len(inputs[0]) == len(indices) else tuple(tensor[indices] for tensor in inputs)


def compare_groups(runner, source, plan, samples, reference):
    inputs = (source.x, source.ids, source.probabilities)

    def full_rows():
        first = runner.work(inputs, plan.p_map)
        second = runner.work(inputs, plan.d_map)
        return first + second

    def pack():
        return (compact_args(inputs, plan.local_rows), compact_args(inputs, plan.remote_rows))

    def combine(parts):
        p_low, p_high = parts
        first = runner.work(p_low, plan.p_map)
        second = runner.work(p_high, plan.d_map)
        output = torch.zeros_like(source.x)
        output.index_copy_(0, plan.local_rows, first)
        output.index_add_(0, plan.remote_rows, second)
        return output

    packed = pack()
    runner.stream.wait_stream(torch.cuda.current_stream(source.x.device))
    results = {}
    for name, fn in (("A1_full_rows", full_rows), ("A1_prepacked", lambda: combine(packed)),
                     ("A1_pack_inline", lambda: combine(pack()))):
        answer, values = runner.benchmark(fn, samples)
        numeric = errors(reference, answer)
        if not numeric["finite"] or numeric["relative_l2"] > .006:
            raise ValueError(f"{name} exceeds the original A/B relative L2 gate")
        results[name] = values | {"numerical": numeric}
    return results


def run_case(source, runner, captured, samples):
    inputs = (source.x, source.ids, source.probabilities)
    runner.stream.wait_stream(torch.cuda.current_stream(source.x.device))
    reference, timing = runner.benchmark(lambda: runner.work(inputs), samples)
    same, _ = runner.timed(lambda: runner.work(inputs))
    if not torch.equal(reference, same):
        raise ValueError("A0 same-input native repeat failed bitwise agreement")
    groups = {}
    for name, original in captured["arms"].items():
        if not name.startswith("expert_") or name.startswith("expert_rows_") or not original["numerical_gate_pass"]:
            continue
        share = original["requested_share_pct"]
        experts = runner.weights[0].shape[0]
        owned, selected = count_plan(source.ids, experts, "expert", share)
        plan = Plan("expert", owned, selected, experts)
        unchanged = plan.describe(source.ids)
        for field in ("P_expert_rows", "D_expert_rows", "D_unique_token_rows", "remote_expert_ids"):
            if unchanged[field] != original["plan"][field]:
                raise ValueError(f"Captured whole-expert group {name} changed its original {field}")
        arms = compare_groups(runner, source, plan, samples, reference)
        groups[name] = {
            "workload_peak": unchanged,
            "A2_peer_recorded": {"timing": original["timing"], "numerical": original["correctness"]},
            "local": arms,
        }
    if not groups:
        raise ValueError("The original physical A sweep contains no eligible whole-expert groups")
    return {"name": source.name, "context": source.metadata.get("context"), "query_rows": len(source.x),
            "workload": source.metadata.get("workload"), "A0": timing,
            "unchanged_P_resident_expert_layer_bytes": sum(map(bytes_of, runner.weights)), "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    if args.samples < 2 or torch.cuda.device_count() != 1:
        parser.error("Need at least two samples and exactly one GPU from an authorized lease")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (9, 0):
        parser.error("The original H200 kernel control requires an assigned Hopper GPU")
    args.out.mkdir(parents=True, exist_ok=False)
    calibrated = {record["name"]: record for record in read_trials(args.original)}
    sources = {"original_A_trials_SHA256": digest(args.original), "capture_manifest_SHA256": digest(args.captures),
               "model_index_SHA256": digest(args.model / "model.safetensors.index.json"),
               "code_SHA256": digest(Path(__file__)), "GPU": torch.cuda.get_device_name(device)}
    raw = args.out / "serial_control.jsonl"
    with torch.inference_mode():
        checkpoint = Checkpoint(args.model, device)
        weights = checkpoint.expert_weights(0, checkpoint.config["num_experts"], layer=0)
        runner = LocalRunner(device, weights)
        count = 0
        for source in read_captures(args.captures, device):
            if source.phase != "prefill" or len(source.x) not in (8192, 16384):
                continue
            if source.layer != 0:
                raise ValueError("Matched local control is scoped to the timed original layer-0 fixtures")
            result = run_case(source, runner, calibrated[source.name], args.samples)
            with raw.open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            count += 1
            print(source.name, "A0 ms", result["A0"]["timing"]["cuda_ms"]["p50"], flush=True)
    if count != 6:
        raise ValueError(f"Expected six original Q8192/Q16384 cases, measured {count}")
    (args.out / "run.json").write_text(json.dumps({
        "evidence": "MEASURED_PHYSICAL", "cases": count, "samples": args.samples, "source": sources,
        "scope": "Original-weight BF16 serial expert groups execute on one P CUDA stream. "
                 "A2 peer timings remain the separate physical A/B run.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
