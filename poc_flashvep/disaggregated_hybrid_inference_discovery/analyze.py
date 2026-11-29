"""Reduce raw physical and open-loop records without mixing evidence classes."""

import argparse
from collections import defaultdict
import csv
from itertools import pairwise
import json
from pathlib import Path
import statistics


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    location = (len(values) - 1) * p
    lower = int(location)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (location - lower)


def summary(values):
    values = list(values)
    return {name: quantile(values, p) for name, p in [("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1)]}


def group(records, *fields):
    grouped = defaultdict(list)
    for row in records:
        grouped[tuple(row[name] for name in fields)].append(row)
    return grouped


def events_ms(record, name):
    return sum(event.get("cuda_interval_ms", (event["end_ns"] - event["start_ns"]) / 1e6)
               for event in record["events"] if event["name"] == name)


def stages(record, *names):
    return {event["name"]: event for event in record["events"] if event["name"] in names}


def commit_gaps(record):
    first = record["first_ns"]
    times = [first, *(commit["verified_at_ns"] for commit in record["commits"])]
    return [(later - earlier) / 1e6 for earlier, later in pairwise(times)]


def physical_kernel_overlap(path, raw):
    capture = next((row for row in raw if row["kind"] == "kernel_capture"), None)
    kernels = path.with_name("physical_kernels.csv")
    if capture is None or not kernels.exists():
        return None
    from ..pd_resource_complementary_parallelism.analysis_native import duration, intersection, union

    left = capture["clock_start"]["cupti_ns"]
    right = capture["clock_end"]["cupti_ns"]
    observed = defaultdict(list)
    with kernels.open(newline="") as stream:
        for row in csv.DictReader(stream):
            begin, stop = max(left, int(row["start_ns"])), min(right, int(row["end_ns"]))
            if stop > begin:
                observed[row["device"]].append(((begin - left) / 1e9, (stop - left) / 1e9))
    intervals = {device: union(spans, 0, (right - left) / 1e9) for device, spans in observed.items()}
    return {
        "evidence": capture["evidence"], "kernel_count": capture["kernel_count"],
        "clock_window_ms": (right - left) / 1e6, "observer_change_percent": capture["change_percent"],
        "kernel_busy_ms": {device: 1000 * duration(spans) for device, spans in intervals.items()},
        "concurrent_kernel_ms": 1000 * duration(intersection(*intervals.values())) if len(intervals) == 2 else None,
    }


def visual_discard_pairs(samples):
    def identity(sample, arm):
        return sample["manifest"], sample["request_id"], sample["repeat"], arm

    controls = {identity(row, row["arm"]): row for row in samples if row["arm"].endswith("_drop")}
    compared = defaultdict(list)
    for row in samples:
        if row["arm"].endswith("_once"):
            control = controls.get(identity(row, row["arm"] + "_drop"))
            if control is not None:
                compared[row["manifest"], row["arm"]].append((row, control))
    return [
        {
            "evidence": "MEASURED_PHYSICAL", "manifest": manifest, "arm": arm, "paired": len(pairs),
            "e2e_change_percent": summary(100 * (a["e2e_ms"] / b["e2e_ms"] - 1) for a, b in pairs),
            "decode_change_percent": summary(100 * (a["decode_ms"] / b["decode_ms"] - 1) for a, b in pairs
                                             if b["decode_ms"] > 0),
            "exact_tokens_against_discard": sum(a["tokens"] == b["tokens"] for a, b in pairs),
        }
        for (manifest, arm), pairs in sorted(compared.items())
    ]


def physical(path, visual):
    all_rows = rows(path)
    settings = next(row for row in all_rows if row["kind"] == "environment")
    samples = [row for row in all_rows if row["kind"] == "request"]
    fields = ("manifest", "arm") if visual else ("trace", "mode", "block")
    baseline = {(row[fields[0]], row["request_id"], row.get("repeat", 0)): row
                for row in samples if row[fields[1]] == "native"}
    output = []
    for keys, records in sorted(group(samples, *fields).items()):
        proposed = accepted = committed = early_reused = 0
        lead = []
        for record in records:
            for item in record["commits"]:
                proposed += item["proposed"]
                accepted += item["accepted"]
                committed += item["committed"]
                early_reused += item["reused_early"]
            start = "target_lm_prefill" if visual else "target_prefill"
            stage = stages(record, start, "draft_lm_prefill" if visual else "draft_prefill", "early_propose")
            draft = stage.get("early_propose") or stage.get("draft_lm_prefill" if visual else "draft_prefill")
            if draft:
                lead.append((stage[start]["end_ns"] - draft["end_ns"]) / 1e6)
        timing = {name: summary(record[name] for record in records)
                  for name in ("ttft_ms", "decode_ms", "e2e_ms")}
        cost_names = ("target_processor", "draft_processor", "target_vision", "draft_vision", "embedding_handoff",
                      "target_lm_prefill", "draft_lm_prefill", "target_kv_handoff", "early_propose",
                      "draft_propose", "verify", "ar_step") if visual else (
                          "target_prefill", "draft_prefill", "early_propose", "peer_target_kv", "draft_propose", "verify", "ar_step")
        exact_field = "exact" if visual else "exact_output"
        output.append(dict(zip(fields, keys)) | {
            **timing, "evidence": "MEASURED_PHYSICAL", "n": len(records),
            "proposed": proposed, "accepted": accepted, "committed_after_seed": committed,
            "acceptance": accepted / proposed if proposed else None, "early_reused_blocks": early_reused,
            "seed_matches": sum(row.get("early_seed_match") is True for row in records),
            "exact_count": sum(row.get(exact_field) is True for row in records),
            "exact_checked": sum(exact_field in row for row in records),
            "lead_ms": summary(lead),
            "event_intervals_ms": {name: summary(events_ms(record, name) for record in records) for name in cost_names},
            "actual_output": summary(len(record["tokens"]) for record in records),
            "draft_input": summary(record.get("draft_input", 0) for record in records),
            "draft_visual_rows": summary(record.get("draft_visual_rows", 0) for record in records),
            "target_visual_rows": summary(record.get("visual_rows", 0) for record in records),
            "target_kv_transfer_bytes": summary(record["target_kv_transfer_bytes"] for record in records),
            "draft_kv_reserved_bytes": summary(record["draft_kv_reserved_bytes"] for record in records),
            "commit_gap_ms": summary(gap for record in records for gap in commit_gaps(record)),
            "paired_e2e_change_percent": summary(
                100 * (row["e2e_ms"] / baseline[keys[0], row["request_id"], row.get("repeat", 0)]["e2e_ms"] - 1)
                for row in records
            ),
        })
    result = {"contract": settings, "arms": output, "kernel_capture": physical_kernel_overlap(path, all_rows),
              "teacher_witness": [row for row in all_rows if row["kind"] == "teacher_witness"],
              "target_placement": [row for row in all_rows if row["kind"] == "target_placement"]}
    if visual and settings.get("once_repeats"):
        result["verify_vs_discard"] = visual_discard_pairs(samples)
    return result


def looped(path):
    raw = rows(path)
    records = [row for row in raw if row["kind"] == "request"]
    baseline = {(row["input"], row["source_id"]): row for row in records if row["arm"] == "L0"}
    report = []
    for (length, arm, window), samples in sorted(group(records, "input", "arm", "window").items()):
        references = [baseline[length, row["source_id"]] for row in samples]
        report.append({
            "evidence": "MEASURED_PHYSICAL",
            "input": length, "arm": arm, "window": window, "n": len(samples),
            "ttft_ms": summary(row["ttft_ms"] for row in samples), "e2e_ms": summary(row["e2e_ms"] for row in samples),
            "kv_reserved_bytes": summary(row["p_kv_reserved_bytes"] + row["d_kv_reserved_bytes"] for row in samples),
            "hidden_transfer_bytes": summary(
                sum(phase["hidden_payload_bytes"] for phase in row["phases"] if not phase["phase"].startswith("teacher"))
                for row in samples),
            "hidden_transfer_ms": summary(
                sum(phase["hidden_handoff"]["wall_ms"] for phase in row["phases"]
                    if phase["hidden_handoff"] and not phase["phase"].startswith("teacher")) for row in samples),
            "nll": statistics.mean(value for row in samples for value in row["nll"]),
            "teacher_top1_equal": sum(sum(a == b for a, b in zip(row["teacher_top1"], ref["teacher_top1"], strict=True))
                                      for row, ref in zip(samples, references, strict=True)),
            "teacher_top1_count": sum(len(row["teacher_top1"]) for row in samples),
            "exact_greedy": sum(row["tokens"] == ref["tokens"] for row, ref in zip(samples, references, strict=True)),
        })
    return {"contract": raw[0], "native_aa": next(row for row in raw if row["kind"] == "official_aa"),
            "pipeline": [row for row in raw if row["kind"] == "prefill_pipeline"],
            "arms": report, "example_planes": [row["planes"] for row in records if row["planes"]]}


def counter_snapshot(path, prefixes=("vllm:spec_decode_",)):
    result = defaultdict(float)
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith(prefixes):
                label, value = line.rsplit(maxsplit=1)
                metric, _, tags = label.partition("{")
                if "position=" in tags:
                    metric = label
                try:
                    result[metric] += float(value)
                except ValueError:
                    continue
    return result


def inactive_intervals(intervals, start, end):
    cursor = start
    gaps = []
    for a, b in sorted((max(a, start), min(b, end)) for a, b in intervals if b > start and a < end):
        if a > cursor:
            gaps.append((cursor, a))
        cursor = max(b, cursor)
    if cursor < end:
        gaps.append((cursor, end))
    return gaps


def online(path):
    output = []
    for folder in sorted(path.glob("*/result/*")):
        data = folder / "requests.jsonl"
        if not data.exists() or not (folder / "run.json").exists():
            continue
        run = json.loads((folder / "run.json").read_text())
        requests = sorted(rows(data), key=lambda item: item["arrival"])
        valid = [item for item in requests if item["status"] == "OK"]
        if not valid:
            continue
        ttfts = [item["arrival_ttft_ms"] for item in valid]
        e2e = [(item["finish"] - item["arrival"]) * 1000 for item in valid]
        wall = max(item["finish"] for item in requests) - requests[0]["arrival"]
        token_gap = [gap for item in valid for gap in item["itl_ms"]]
        chunk_gap = [gap for gap in token_gap if gap > 0]
        qualified = [item for item in valid if item["tpot_ms"] <= 33 and max(item["itl_ms"], default=0) <= 34]
        joint = [item for item in qualified if item["arrival_ttft_ms"] <= 5000]
        intervals = [(item["d_submit"], item.get("d_stream_finish", item["finish"])) for item in valid]
        clip = len(requests) // 10
        start = requests[clip]["arrival"]
        end = requests[-clip - 1]["arrival"] if len(requests) > 1 else max(b for _, b in intervals)
        gaps = inactive_intervals(intervals, start, end)
        durations = [(b - a) * 1000 for a, b in gaps]
        n = len(requests)
        before, after = (counter_snapshot(folder / (which + "_D0.prom")) for which in ("before", "after"))
        purpose = "MEASURED_PHYSICAL" if run["mode"] == "prefill" else "MEASURED_ONLINE"
        prefix_cache = {}
        if run["apc"]:
            prefixes = ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total")
            for stage in ("P0", "D0"):
                first, last = (counter_snapshot(folder / f"{which}_{stage}.prom", prefixes)
                               for which in ("before", "after"))
                prefix_cache[stage] = {metric: last[metric] - first[metric] for metric in last}
        output.append({
            "evidence": "DIAGNOSTIC" if run["profiled"] else purpose,
            "name": folder.name, "epoch": folder.parent.parent.name, "n": n, "completed": len(valid),
            "offered_qps": run["qps"], "realized_arrival_qps": (n - 1) / (requests[-1]["arrival"] - requests[0]["arrival"]),
            "ttft_ms": summary(ttfts), "tpot_ms": summary(item["tpot_ms"] for item in valid if len(item["tokens"]) > 1),
            "tbt_ms": summary(token_gap), "positive_delivery_chunk_gap_ms": summary(chunk_gap),
            "max_sse_group": max(max(item["sse_groups"], default=0) for item in valid),
            "e2e_ms": summary(e2e), "decode_pass": len(qualified), "joint_pass": len(joint),
            "goodput": len(joint) / wall, "throughput": len(valid) / wall,
            "d_assisted": sum(item["execution"] == "D_local_prefill" for item in valid),
            "d_assisted_input": sum(item["input"] for item in valid if item["execution"] == "D_local_prefill"),
            "early_draft_scheduled": sum(item.get("early_draft_id") is not None for item in valid),
            "early_drain_wait_ms": summary(
                item["early_drain_wait_ms"] for item in valid if "early_drain_wait_ms" in item
            ),
            "handoff_wait_ms": summary((item["d_submit"] - item["p_finish"]) * 1000 for item in valid if "p_finish" in item),
            "d_http_request_free_ms": summary(durations) | {
                f"p{percent}": quantile(durations, percent / 100) for percent in (10, 25, 75)
            },
            "d_http_request_free_fraction": sum(durations) / 1000 / (end - start),
            "d_http_gaps_ge_ms": {str(q): sum(gap >= q for gap in durations) for q in (50, 100, 150, 250, 500)},
            "speculation_event_counters": {metric: after[metric] - before[metric] for metric in after},
            "prefix_cache_enabled": run["apc"], "prefix_cache_local_token_counters": prefix_cache,
            "trace_sha256": run["trace_sha256"], "output_tokens": sum(len(item["tokens"]) for item in valid),
            "actual_output": summary(len(item["tokens"]) for item in valid),
        })
    return output


def early_receipts(root):
    results = []
    for directory in sorted(root.glob("campaign-early-*/result")):
        ledger = directory / "draft_verified_inputs.jsonl"
        proposals = {row["id"]: row for row in rows(ledger)} if ledger.exists() else {}
        for log in sorted(directory.glob("*_draft_admission.jsonl")):
            cohort = log.name.removesuffix("_draft_admission.jsonl")
            stream = directory / cohort / "requests.jsonl"
            played = ({row["early_draft_id"]: row for row in rows(stream) if row.get("early_draft_id")}
                      if stream.exists() else {})
            actual = rows(log)
            results.append({
                "epoch": directory.parent.name, "cohort": cohort,
                "launched": len(actual), "published": sum(row.get("published", False) for row in actual),
                "cancelled": sum(row.get("cancelled", False) for row in actual),
                "verified_inputs": sum(row["id"] in proposals for row in actual),
                "used": sum(proposals.get(row["id"], {}).get("submitted", 0) > 0 for row in actual),
                "submitted_tokens": sum(proposals.get(row["id"], {}).get("submitted", 0) for row in actual),
                "prefilled_tokens": sum(row.get("prefilled", 0) for row in actual),
                "published_before_target_prefill_finish": sum(
                    row.get("published") is True and row["id"] in played and
                    row["finished_ns"] / 1e9 <= played[row["id"]].get("p_finish", 0) for row in actual
                ),
                "gpu_stage_wall_ms": summary(
                    (row["finished_ns"] - row["started_ns"]) / 1e6 for row in actual if "finished_ns" in row
                ),
                "gpu_quantum_ms": summary(value for row in actual for value in row.get("quantum_ms", [])),
                "draft_peak_extra_allocated_bytes": summary(
                    row["draft_peak_extra_allocated_bytes"] for row in actual if "draft_peak_extra_allocated_bytes" in row
                ),
                "draft_peak_reserved_bytes": summary(
                    row["draft_peak_reserved_bytes"] for row in actual if "draft_peak_reserved_bytes" in row
                ),
            })
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", action="append", type=Path, default=[])
    cli.add_argument("--visual", action="append", type=Path, default=[])
    cli.add_argument("--loop", type=Path)
    cli.add_argument("--online", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    output = {"dense": {path.parent.name: physical(path, False) for path in args.study},
              "visual": {path.parent.name: physical(path, True) for path in args.visual}}
    if args.loop:
        output["loop"] = looped(args.loop)
    if args.online:
        output["online"] = online(args.online)
        output["early_execution"] = early_receipts(args.online)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
