"""Extract comparable dense arms, cache/transfer evidence, and paired effects."""

import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import random
import re
from statistics import mean

from .benchmark import percentile, summarize


SETS = {
    "apc": ("A0", "A1", "P0", "P1"),
    "apc_blhnc": ("A0", "A1", "PB0", "PB1"),
    "flash_attention": ("EA0", "EA1", "EP0", "EP1"),
    "flashinfer_to_fa3": ("EFA", "EA1", "EFP", "EP1"),
}


def load(path):
    return json.loads(path.read_text())


def counters(snapshots):
    result = defaultdict(float)
    for snapshot in snapshots:
        for line in snapshot.get("lines", []):
            name = line.split("{", 1)[0].split()[0]
            if not name.endswith(("_sum", "_count", "_total")):
                continue
            try:
                result[(snapshot["role"], name)] += float(line.rsplit(maxsplit=1)[1])
            except ValueError:
                continue
    return result


def deltas(record):
    initial = counters(record["metrics_before"])
    final = counters(record["metrics_after"])
    return {key: val - initial.get(key, 0) for key, val in final.items()}


def divided(values, role, stem):
    count = values.get((role, f"vllm:{stem}_count"))
    total = values.get((role, f"vllm:{stem}_sum"))
    return total / count if total is not None and count else None


def cached(rows, key):
    return [usage["prompt_tokens_details"]["cached_tokens"]
            for row in rows
            if (usage := row.get(key)) and usage.get("prompt_tokens_details")
            and usage["prompt_tokens_details"].get("cached_tokens") is not None]


def raw_summary(path, record):
    stats, rows = record.get("summary"), record["rows"]
    name = path.stem
    result = dict(start=path.parent.parent.name, arm=path.parent.name, workload=name,
                  scope=record["status"], manifest_sha256=record["manifest_sha256"])
    if stats is None:
        return result
    if summarize(rows, record["zero"]) != stats:
        raise ValueError(f"Raw data and saved request metrics disagree: {path}")
    link_receipt = path.with_suffix(".nvlink.json")
    if link_receipt.exists() and (traffic := load(link_receipt)["delta_kib"]) is not None:
        lane_config = load(path.parent / "launch.json")["roles"]
        for lane in lane_config:
            uuid = lane["environment"]["CUDA_VISIBLE_DEVICES"]
            layout = lane["environment"]["VLLM_KV_CACHE_LAYOUT"]
            label = lane["role"] if lane["role"] != "agg" else f"agg_gpu{lane['physical_index']}"
            result[f"{label}_kv_layout_requested"] = layout
            for direction, volume in traffic[uuid].items():
                result[f"{label}_nvlink_{direction}_incl_warmup"] = volume
        result["nvlink_warmup_count"] = len(record["warmups"])
    valid = [r for r in rows if r["status"] == "OK"]
    vals = deltas(record)
    if valid:
        fields = {"dispatch": ("scheduled", "sent"), "route_to_p": ("sent", "p_send"),
                  "p_http": ("p_send", "p_ready"), "route_to_d": ("p_ready", "emitter_send"),
                  "route_to_agg": ("sent", "emitter_send"), "emitter_to_first": ("emitter_send", "first")}
        for key, (lo, hi) in fields.items():
            if lo not in valid[0] or (hi != "first" and hi not in valid[0]):
                continue
            if key == "route_to_agg" and record["architecture"] != "agg":
                continue
            result[f"stage_{key}_mean_ms"] = mean(
                ((r["token_times"][0] if hi == "first" else r[hi]) - r[lo]) * 1e3 for r in valid)
        stage_sum = sum(val for key, val in result.items() if key.startswith("stage_"))
        ttft_mean = mean((r["token_times"][0] - r["scheduled"]) * 1e3 for r in valid)
        if abs(stage_sum - ttft_mean) > 1e-6:
            raise ValueError(f"TTFT host intervals do not close in {path}")
        result["ttft_mean_ms"] = ttft_mean
    stems = ("request_queue_time_seconds", "request_prefill_time_seconds", "request_decode_time_seconds")
    for role in ("agg", "p", "d"):
        for stem in stems:
            value = divided(vals, role, stem)
            result[f"{role}_{stem.removesuffix('_seconds')}_mean_ms"] = None if value is None else value * 1e3
        for key, suffix in (("prefix_cache_hits", "local_prefix_hit_tokens"),
                            ("external_prefix_cache_hits", "external_prefix_hit_tokens"),
                            ("prefix_cache_queries", "local_prefix_query_tokens"),
                            ("external_prefix_cache_queries", "external_prefix_query_tokens")):
            result[f"{role}_{suffix}"] = vals.get((role, f"vllm:{key}_total"))
        result[f"{role}_nixl_per_transfer_bytes_mean"] = divided(vals, role, "nixl_bytes_transferred")
        result[f"{role}_nixl_num_descriptors_mean"] = divided(vals, role, "nixl_num_descriptors")
        for metric in ("xfer", "post"):
            duration = divided(vals, role, f"nixl_{metric}_time_seconds")
            result[f"{role}_nixl_{metric}_time_mean_ms"] = None if duration is None else duration * 1e3
        result[f"{role}_nixl_transfers_measured"] = vals.get((role, "vllm:nixl_bytes_transferred_count"))
    for role, key in (("p", "p_usage"), ("emitter", "usage")):
        lengths = cached(valid, key)
        result[f"{role}_usage_cached_mean"] = mean(lengths) if lengths else None
        result[f"{role}_usage_cached_available"] = len(lengths)
    result["p_descriptor_entries_mean"] = mean(r["handoff"]["block_entries"] for r in valid) if valid and "handoff" in valid[0] else None
    for key in ("offered", "completed", "failed", "realized_offered_req_s", "completed_req_s", "joint_goodput_req_s",
                "joint_output_tok_s", "decode_attainment", "joint_attainment", "zero_gap_count",
                "input_tok_s", "output_tok_s", "positive_gap_count", "first_arrival_to_drain_s"):
        result[key] = stats[key]
    for key in ("ttft_ms", "tpot_ms", "p_http_ms", "emitter_to_first_ms", "dispatch_delay_ms",
                "first_second_ms", "positive_delivery_gap_ms", "e2e_ms"):
        for rank, value in stats[key].items():
            result[f"{key}_{rank}"] = value
    return result


def paired_ids(left, right):
    if left["manifest_sha256"] != right["manifest_sha256"]:
        raise ValueError("Workload identity was not matched")
    keys = ("id", "prompt_sha256", "expected_output_tokens")
    first = {tuple(row[key] for key in keys): row for row in left["rows"]}
    other = {tuple(row[key] for key in keys): row for row in right["rows"]}
    if set(first) != set(other) or len(first) != len(left["rows"]) or len(other) != len(right["rows"]):
        raise ValueError("Request identities differ")
    return [(row, other[key]) for key, row in first.items()]


def correctness(left, right):
    matched = [(a, b) for a, b in paired_ids(left, right) if a["status"] == b["status"] == "OK"]
    different = []
    for a, b in matched:
        if a["output_ids"] != b["output_ids"]:
            first = next((i for i, pair in enumerate(zip(a["output_ids"], b["output_ids"])) if pair[0] != pair[1]),
                         min(len(a["output_ids"]), len(b["output_ids"])))
            different.append({"id": a["id"], "first_different_zero_based": first})
    return dict(paired_completed=len(matched), exact=len(matched) - len(different), mismatches=different)


def bootstrap_start_ci(values, seed=42):
    if len(values) < 3:
        return None
    rng = random.Random(seed)
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(4000)]
    return [percentile(samples, .025), percentile(samples, .975)]


def calc_factorial(all_records):
    concrete, groups = [], defaultdict(list)
    for (start, workload), records in sorted(all_records.items()):
        for feature, arms in SETS.items():
            if not all(a in records and records[a]["summary"] is not None for a in arms):
                continue
            agg_ref, agg_new, pd_ref, pd_new = (records[a] for a in arms)
            if any(r["summary"]["failed"] for r in (agg_ref, agg_new, pd_ref, pd_new)):
                continue
            agg_agreement, pd_agreement = correctness(agg_ref, agg_new), correctness(pd_ref, pd_new)
            mode_agreement = correctness(agg_ref, pd_ref)  # Require trace identity across architectures.
            a0, a1, p0, p1 = (v["summary"]["ttft_ms"]["p95"] for v in (agg_ref, agg_new, pd_ref, pd_new))
            ga, gp = 1 - a1/a0, 1 - p1/p0
            outcome = dict(start=start, workload=workload, feature=feature, n=agg_ref["summary"]["offered"],
                           a0=a0, a1=a1, p0=p0, p1=p1, g_agg=ga, g_pd=gp, gap=ga-gp,
                           retention=gp/ga if ga >= .05 else None,
                           agg_greedy=agg_agreement, pd_greedy=pd_agreement,
                           cross_mode_greedy=mode_agreement,
                           all_exact_tokens=all(v["paired_completed"] == v["exact"] for v in (
                               agg_agreement, pd_agreement, mode_agreement)),
                           agg_decode_attainment=agg_new["summary"]["decode_attainment"],
                           pd_decode_attainment=pd_new["summary"]["decode_attainment"])
            concrete.append(outcome)
            groups[(workload, feature)].append(outcome)
    means = []
    for (workload, feature), rows in sorted(groups.items()):
        row = dict(workload=workload, feature=feature, paired_starts=len(rows),
                   exact_cell_starts=sum(r["all_exact_tokens"] for r in rows))
        for key in ("g_agg", "g_pd", "gap"):
            values = [r[key] for r in rows]
            row[key] = mean(values)
            row[key + "_start_bootstrap_95pct"] = bootstrap_start_ci(values)
        means.append(row)
    return concrete, means


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, by_case, comparisons = [], defaultdict(dict), []
    for path in sorted(args.input.glob("*/*/*.json")):
        record = load(path)
        if "metrics_before" not in record:
            continue
        row = raw_summary(path, record)
        rows.append(row)
        by_case[(row["start"], row["workload"])][row["arm"]] = record
    for (start, workload), arms in sorted(by_case.items()):
        for before, after in (("A0", "P0"), ("A1", "P1"), ("P0", "Pcache"), ("P0", "Dcache"),
                              ("A0", "A1"), ("P0", "P1"), ("EA0", "EA1"), ("EP0", "EP1"),
                              ("EFA", "EA1"), ("EFP", "EP1"),
                              ("P0", "PB0"), ("P1", "PB1"), ("PB0", "PB1")):
            if before in arms and after in arms and arms[before]["rows"] and arms[after]["rows"]:
                result = correctness(arms[before], arms[after])
                comparisons.append(dict(start=start, workload=workload, before=before, after=after, **result))
    options, aggregate = calc_factorial(by_case)
    block_checks = []
    for (start, workload), arms in sorted(by_case.items()):
        if start != "native032_block128":
            continue
        base = by_case.get(("native032_layout", workload), {})
        for arm in ("P0", "P1"):
            if arm in arms and arm in base and arms[arm]["rows"] and base[arm]["rows"]:
                result = correctness(base[arm], arms[arm])
                block_checks.append(dict(workload=workload, arm=arm, before_block_size=16,
                                         after_block_size=128, **result))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "dense_online.csv").open("w") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "dense_attribution.json").write_text(json.dumps(
        dict(rows=rows, factorial=options, average_by_start=aggregate, correctness=comparisons,
             block_size_correctness=block_checks), indent=2) + "\n")


if __name__ == "__main__":
    main()
