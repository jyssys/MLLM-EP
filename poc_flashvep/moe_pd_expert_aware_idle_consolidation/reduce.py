"""Reduce timestamped hardware and open-loop measurements without fitting on test data."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import re
import statistics

import numpy as np

from ..moe_pd_prefill_heavy_idle_compute_discovery.motivation import analyze_profile, gaps, summarize_decode
from ..pd_resource_complementary_parallelism import analysis_native as native
from .grouping import expert_bits, union_size


def jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def distribution(values):
    values = list(values)
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": float(np.mean(values)),
            **{f"p{p}": float(np.percentile(values, p)) for p in (10, 25, 50, 75, 90, 95, 99)},
            "max": float(max(values))}


def ridge_fold(features, target, train, test):
    if features.shape[1] == 0:
        return np.repeat(np.mean(target[train]), test.sum())
    mean, std = features[train].mean(axis=0), features[train].std(axis=0)
    std[std == 0] = 1
    train_x = (features[train] - mean) / std
    test_x = (features[test] - mean) / std
    offset = target[train].mean()
    penalty = len(train_x) * 0.15
    coeff = np.linalg.solve(train_x.T @ train_x + penalty * np.eye(train_x.shape[1]),
                            train_x.T @ (target[train] - offset))
    return offset + test_x @ coeff


def prefill(root, archive):
    clean = jsonl(root / "prefill-clean/measure/prefill_and_single_decode.jsonl")
    captured = jsonl(root / "routed-profiles/measure/prefill_and_single_decode.jsonl")
    deadline = defaultdict(list)
    for row in clean:
        deadline[row["length"], row["index"]].append(row)
    results = {}
    for length in sorted({row["length"] for row in clean}):
        entries = [row for row in captured if row["length"] == length and row["repeat"] == 0]
        entries.sort(key=lambda row: row["index"])
        same_shape = [deadline[length, row["index"]] for row in entries]
        trials = np.array([[sum(step["forward_ms"] for step in r["prefix"]) for r in reps]
                           for reps in same_shape])
        wall_trials = np.array([[r["prefix_wall_ms"] for r in reps] for reps in same_shape])
        target = np.median(trials, axis=1)
        drift = np.abs(trials - target[:, None]) / target[:, None] * 100
        route_geometry = np.stack([archive[f"full_{length}_{row['index']}"] for row in entries])
        probabilities = route_geometry / route_geometry.sum(axis=-1, keepdims=True)
        active = np.count_nonzero(route_geometry, axis=-1)
        effective = 1 / np.square(probabilities).sum(axis=-1)
        padding = np.array([np.sum(np.ceil(route_geometry / tile) * tile, axis=(1, 2))
                            / route_geometry.sum(axis=(1, 2)) for tile in (16, 32, 64)]).T
        features = np.column_stack((active.mean(axis=1), effective.mean(axis=1), padding,
                                    route_geometry.max(axis=-1).mean(axis=-1)))
        domain = np.array([row["source"].split("/")[1] for row in entries])
        errors = {"generic_length": [], "expert_future_histogram_oracle": []}
        support = {}
        for name in sorted(set(domain)):
            test = domain == name
            train = ~test
            if train.sum() < 6:
                continue
            support[name] = [int(train.sum()), int(test.sum())]
            for tag, covariates in (("generic_length", features[:, :0]),
                                    ("expert_future_histogram_oracle", features)):
                errors[tag].extend(np.abs(ridge_fold(covariates, target, train, test) - target[test]))
        paired_capture = [sum(step["forward_ms"] for step in row["prefix"]) for row in entries]
        results[str(length)] = {
            "per_request": [{"index": row["index"], "source": row["source"], "gpu_ms": float(target[i]),
                             "effective_experts": float(effective[i].mean()),
                             "active_experts": float(active[i].mean()),
                             "block16_proxy_padding": float(padding[i, 0])}
                            for i, row in enumerate(entries)],
            "clean_gpu_ms": distribution(target),
            "clean_prefix_wall_ms": distribution(np.median(wall_trials, axis=1)),
            "clean_b1_decode_forward_ms": distribution(
                value for reps in same_shape for run in reps for value in run["steps"]),
            "within_prompt_abs_deviation_pct": distribution(drift.ravel()),
            "across_prompt_p90_minus_p10_pct": float((np.percentile(target, 90) - np.percentile(target, 10))
                                                    * 100 / np.median(target)),
            "across_prompt_gpu_ms_effective_experts_corr": correlation(target, effective.mean(axis=1)),
            "actual_active_experts_per_layer": distribution(active.ravel()),
            "capture_vs_paired_median_gpu_pct": distribution((np.array(paired_capture) / target - 1) * 100),
            "capture_vs_paired_median_prefix_wall_pct": distribution(
                (np.array([row["prefix_wall_ms"] for row in entries]) / np.median(wall_trials, axis=1) - 1) * 100),
            "heldout_by_domain_support": support,
            "heldout_errors_ms": {name: distribution(values) for name, values in errors.items()},
        }
    return results


def correlation(x, y):
    return (float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else None)


def causal_signatures(archive):
    results = {}
    for length in sorted({int(key.split("_")[1]) for key in archive.files}):
        keys = sorted((key for key in archive.files if key.startswith(f"decode_{length}_")),
                      key=lambda key: int(key.rsplit("_", 1)[1]))
        chosen = [int(key.rsplit("_", 1)[1]) for key in keys]
        actual = np.stack([archive[key] for key in keys])
        real_bits = expert_bits(actual)
        overlaps = []
        for lag in (1, 2, 4, 8, 16):
            a, b = real_bits[:, lag:], real_bits[:, :-lag]
            overlaps.append({"lag": lag, "overlap_of_8": distribution(
                np.bitwise_count(a & b).sum(axis=-1).ravel() / 8)})
        guess = {}
        expected = {}
        decode_by_token = [0, 1, 3, 7, 15, 31]
        for prefix in ("full", "last", "one"):
            counts = np.stack([archive[f"{prefix}_{length}_{i}"] for i in chosen])
            top = np.argsort(counts, axis=-1, kind="stable")[..., -8:]
            masks = expert_bits(top)
            overlap = np.bitwise_count(real_bits & masks[:, None, ...]).sum(axis=-1).mean(axis=-1) / 8
            guess[prefix] = {str(t): distribution(overlap[:, t]) for t in decode_by_token if t < actual.shape[1]}
            flat = counts.reshape(len(chosen), -1).astype(float)
            flat /= np.linalg.norm(flat, axis=1, keepdims=True)
            # Across pairs, predict overlap using only the completed prefill signature.
            pairs = list(itertools.combinations(range(len(chosen)), 2))
            x = [float(flat[i] @ flat[j]) for i, j in pairs]
            y = [float(np.bitwise_count(real_bits[i] & real_bits[j]).sum(axis=-1).mean()) for i, j in pairs]
            expected[prefix] = correlation(x, y)
        results[str(length)] = {
            "causal_previous_step_overlaps": overlaps,
            "prefill_to_decode_top8_recall_by_step": guess,
            "prefill_cosine_vs_actual_pair_colocation_correlation": expected,
            "uniform_random_expected_recall": 8 / 128,
        }
    return results


def matched(root, discovery_scores):
    clean = jsonl(root / "matched-clean/measure/matched_decode.jsonl")
    observed = jsonl(root / "matched-route-audit/measure/matched_decode.jsonl")
    results = {}
    for key, score in discovery_scores.items():
        length, batch = map(int, key.split("/"))
        same = [row for row in clean if row["length"] == length and row["batch_size"] == batch]
        audit = [row for row in observed if row["length"] == length and row["batch_size"] == batch]
        policies = {}
        for mode in ("high", "low", "random"):
            selected = [row for row in same if row["grouping"] == mode]
            collected = [row for row in audit if row["grouping"] == mode]
            policies[mode] = {
                "cuda_forward_ms": distribution(itertools.chain.from_iterable(row["steps"] for row in selected)),
                "cuda_first15_decode_forward_ms": distribution(itertools.chain.from_iterable(
                    row["steps"][:15] for row in selected)),
                "cuda_group_median_ms": distribution(np.median(row["steps"]) for row in selected),
                "observed_union": distribution(itertools.chain.from_iterable(
                    row["active_union_by_step"] for row in collected)),
                "observed_first15_union": distribution(itertools.chain.from_iterable(
                    row["active_union_by_step"][:15] for row in collected)),
                "observer_gpu_group_ms": distribution(np.median(row["steps"]) for row in collected),
                "collection_wall_step_ms": distribution(row["decode_wall_ms"] / len(row["steps"]) for row in selected),
            }
        by_repeat = defaultdict(lambda: defaultdict(list))
        by_group = defaultdict(list)
        generated = defaultdict(dict)
        for row in same:
            mode, rep = row["grouping"], row["repeat"]
            group_median = float(np.median(row["steps"]))
            by_repeat[rep][mode].append(group_median)
            by_group[mode, row["group_number"]].append(group_median)
            if rep == 0:
                for i, tokens in zip(row["prompt_indices"], row["tokens"], strict=True):
                    generated[mode][i] = tokens
        noise = [abs(sample / statistics.median(samples) - 1) * 100
                 for samples in by_group.values() for sample in samples]
        paired = []
        for rep, groups in sorted(by_repeat.items()):
            values = {mode: float(np.mean(samples)) for mode, samples in groups.items()}
            paired.append({"repeat": rep, **values, "high_vs_random_pct": (values["high"] / values["random"] - 1) * 100,
                           "high_vs_low_pct": (values["high"] / values["low"] - 1) * 100})
        observed_by_group = {(row["grouping"], row["group_number"]): row for row in audit}
        changed = [sum(a != b for a, b in zip(generated["high"][i], generated["low"][i], strict=True))
                   for i in generated["low"]]
        results[key] = {
            "discovery_oracle_union": score, "physical": policies, "paired_repeats": paired,
            "cuda_group_AA_abs_deviation_pct": distribution(noise),
            "greedy_exact_high_low": [sum(errors == 0 for errors in changed), len(changed)],
            "route_audit_exact_clean_greedy": [
                sum(row["tokens"] == observed_by_group[row["grouping"], row["group_number"]]["tokens"]
                    for row in same if row["repeat"] == 0),
                len(observed_by_group),
            ],
        }
    return results


def causal_gpu(root):
    raw = jsonl(root / "causal-clean/measure/matched_decode.jsonl")
    dimensions = defaultdict(list)
    for row in raw:
        dimensions[row["batch_size"]].append(row)
    results = {}
    for size, entries in dimensions.items():
        pooled = {}
        trials = defaultdict(dict)
        repeats = sorted({row["repeat"] for row in entries})
        for mode in ("last_token", "eldr", "fifo"):
            arm = [row for row in entries if row["grouping"] == mode]
            pooled[mode] = {
                "all_step_gpu_ms": distribution(itertools.chain.from_iterable(row["steps"] for row in arm)),
                "first15_step_gpu_ms": distribution(itertools.chain.from_iterable(row["steps"][:15] for row in arm)),
            }
            for n in repeats:
                trials[n][mode] = float(np.mean([np.median(row["steps"]) for row in arm if row["repeat"] == n]))
        results[str(size)] = {
            "physical_policies": pooled,
            "paired_group_medians_ms": [{"repeat": n, **trials[n],
                                        "last_vs_fifo_pct": 100 * (trials[n]["last_token"] / trials[n]["fifo"] - 1),
                                        "last_vs_eldr_pct": 100 * (trials[n]["last_token"] / trials[n]["eldr"] - 1)}
                                       for n in repeats],
        }
    return results

def count_slabs(events, minimum, begin, end):
    ordered = sorted([(left, 1) for left, right in events if left < right]
                     + [(right, -1) for left, right in events if left < right])
    regions = []
    active = 0
    previous = begin
    for stamp, delta in ordered:
        if previous < stamp and active >= minimum:
            regions.append((previous, stamp))
        active += delta
        previous = stamp
    return native.union(regions, begin, end)


def interval_summary(slabs, width=None):
    values = [1000 * (end - start) for start, end in slabs]
    return {"length_ms": distribution(values), "total_ms": sum(values),
            "fraction": sum(values) / (1000 * width) if width else None,
            "accepts_quantum_once": {ms: sum(value >= ms for value in values)
                                     for ms in (50, 100, 150, 250, 400, 500, 750)},
            "quantum_count_zero_setup": {ms: sum(int(value // ms) for value in values)
                                         for ms in (50, 100, 150, 250, 400, 500, 750)}}


def cohort(path):
    contract = json.loads(path.read_text())
    rows = jsonl(path.with_name("requests.jsonl"))
    expected = contract["count"]
    if len(rows) != expected:
        raise ValueError(f"Partial run {path}")
    ok = [row for row in rows if row["status"] == "OK"]
    if not ok:
        raise ValueError(f"No successful requests in {path}")
    endpoint = min(row["arrival"] for row in rows), max(row["finish"] for row in rows)
    actual_arrival = max(row["start"] for row in rows) - min(row["start"] for row in rows)
    duration = endpoint[1] - endpoint[0]
    all_gaps = list(itertools.chain.from_iterable(row["itl_ms"] for row in ok))

    def decode_pass(row):
        return bool(row["itl_ms"]) and row["tpot_ms"] <= 33 and max(row["itl_ms"]) <= 34

    qualifies = sum(decode_pass(row) for row in ok)
    joint = sum(decode_pass(row) and row["arrival_ttft_ms"] <= 5000 for row in ok)
    native_rows = [row for row in ok if row["execution"] == "PD_handoff"]
    helps = [row for row in ok if row["execution"] == "D_local_prefill"]
    arrivals = sorted(row["arrival"] for row in rows)
    begin, end = (float(np.percentile(arrivals, p)) for p in (10, 90))
    p_proxy = count_slabs([(r.get("dispatch_at", r["start"]), r["p_finish"]) for r in native_rows],
                          2, begin, end)
    p_dispatch_backlog = count_slabs(
        [(r["dispatch_queued_at"], r["dispatch_at"]) for r in ok if "dispatch_queued_at" in r],
        1, begin, end)
    envelopes = [(r["d_submit"], r.get("d_stream_finish", r["finish"])) for r in ok]
    busy = native.union(envelopes, begin, end)
    idle = gaps(busy, begin, end)
    overlapping_streams = count_slabs([(r["first_token"], r["token_times"][-1]) for r in native_rows],
                                      2, begin, end)
    hypothetical = [(r["d_submit"], r["first_token"] if r["execution"] == "PD_handoff"
                     else r.get("d_stream_finish", r["finish"])) for r in ok]
    oracle_idle = gaps(native.union(hypothetical, begin, end), begin, end)
    common = native.union(p_proxy + p_dispatch_backlog, begin, end)
    return {
        "contract": contract,
        "ok": len(ok), "duration_s": duration, "realized_start_rate": (expected - 1) / actual_arrival,
        "scheduled_rate": (expected - 1) / (arrivals[-1] - arrivals[0]),
        "throughput": len(ok) / duration, "decode_attainment": qualifies, "joint_attainment": joint,
        "joint_goodput": joint / duration, "ttft_ms": distribution(row["arrival_ttft_ms"] for row in ok),
        "tpot_ms": distribution(row["tpot_ms"] for row in ok if row["itl_ms"]), "tbt_ms": distribution(all_gaps),
        "e2e_ms": distribution(1000 * (row["finish"] - row["arrival"]) for row in ok),
        "output_tokens": distribution(len(row["tokens"]) for row in ok),
        "one_token_no_decode_interval": sum(not row["itl_ms"] for row in ok),
        "input_tps": sum(row["input"] for row in ok) / duration,
        "output_tps": sum(len(row["tokens"]) for row in ok) / duration,
        "native_admission_ms": distribution(r["native_admission_wait_ms"] for r in native_rows
                                           if r.get("native_admission_wait_ms") is not None),
        "native_p_to_d_submit_ms": distribution(1000 * (r["d_submit"] - r["p_finish"]) for r in native_rows),
        "local_requests": len(helps), "local_input_tokens": sum(row["input"] for row in helps),
        "local_submit_to_last_ms": distribution(1000 * (r["token_times"][-1] - r["d_submit"]) for r in helps),
        "native_path_tbt_ms": distribution(itertools.chain.from_iterable(row["itl_ms"] for row in native_rows)),
        "local_path_tbt_ms": distribution(itertools.chain.from_iterable(row["itl_ms"] for row in helps)),
        "sse_grouped_events": sum(s > 1 for r in ok for s in r.get("sse_groups", [])),
        "roi": [begin, end],
        "http_d_request_free": interval_summary(idle, end - begin),
        "http_d_request_free_p_backlog_proxy": interval_summary(native.intersection(idle, common), end - begin),
        "p_http_outstanding_proxy_fraction": native.duration(p_proxy) / (end - begin),
        "p_gateway_ready_backlog_fraction": native.duration(p_dispatch_backlog) / (end - begin),
        "overlapping_native_decode_streams_fraction": native.duration(overlapping_streams) / (end - begin),
        "zero_post_first_token_decode_oracle": interval_summary(oracle_idle, end - begin),
    }


def ready_stats(rows, reduced):
    begin, end = reduced["roi"]
    data = [row for row in rows if row["record_type"] == "schedule"
            and begin <= row["schedule_mono_ns"] / 1e9 < end]
    issued = [row["scheduled_decode"] for row in data if row["scheduled_decode"]]
    return {
        "steps_with_post_first_token_rows": len(issued),
        "batch_histogram_steps": dict(Counter(issued)),
        "multiple_request_step_pct": 100 * sum(size >= 2 for size in issued) / max(1, len(issued)),
        "scheduled_decode_rows": sum(issued),
        "schedule_ticks_waiting_remote": sum(bool(row["remote_waiting_before"]) for row in data),
        "schedule_ticks_remote_ready": sum(bool(row["remote_ready_before"]) for row in data),
    }


def paired_tail_locations(clock, case_root):
    """Locate long SSE gaps relative to EngineCore token-ready and outstanding handoffs."""
    requests = jsonl(case_root / "requests.jsonl")
    base = min(row["arrival"] for row in requests)
    end = max(row["finish"] for row in requests)
    receipt = re.compile(r"cmpl-pd-study-(\d+):D-0")
    tokens = defaultdict(list)
    for row in clock:
        if row["record_type"] != "token_ready":
            continue
        observed = row["ready_mono_ns"] / 1e9
        match = receipt.fullmatch(row.get("external_request_id", ""))
        if match and base <= observed <= end:
            tokens[int(match[1])].extend([observed] * row["output_count"])
    firsts = sorted(row["d_submit"] for row in requests if row["status"] == "OK")
    paired = 0
    slow = []
    for row in requests:
        observed = tokens[row["study_request_index"]]
        stamps = row["token_times"]
        if not stamps or len(observed) != len(stamps):
            continue
        paired += 1
        for (left, right), (received_left, received_right) in zip(
                itertools.pairwise(observed), itertools.pairwise(stamps), strict=True):
            client_gap = (received_right - received_left) * 1000
            if client_gap <= 34:
                continue
            i = bisect_left(firsts, left)
            slow.append({
                "client_ms": client_gap, "engine_ms": (right - left) * 1000,
                "next_d_submit_within_engine_gap": i < len(firsts) and firsts[i] <= right,
                "other_d_handoff_envelope_intersects_engine_gap": any(
                    other["study_request_index"] != row["study_request_index"] and other["status"] == "OK"
                    and other["d_submit"] < right and other["first_token"] > left for other in requests),
            })
    return {
        "paired_requests": paired, "expected_requests": len(requests), "client_gaps_over_34_ms": len(slow),
        "engine_also_over_34_ms": sum(row["engine_ms"] > 34 for row in slow),
        "engine_long_gap_overlaps_handoff": sum(row["engine_ms"] > 34
            and row["other_d_handoff_envelope_intersects_engine_gap"] for row in slow),
        "engine_long_gap_contains_new_d_submit": sum(row["engine_ms"] > 34
            and row["next_d_submit_within_engine_gap"] for row in slow),
        "engine_ms_during_client_long_gaps": distribution(row["engine_ms"] for row in slow),
    }


def compare(base, candidate):
    def variation(metric, percentile):
        return (candidate[metric][percentile] / base[metric][percentile] - 1) * 100
    if base["contract"]["trace_sha256"] != candidate["contract"]["trace_sha256"]:
        raise ValueError("Comparisons must preserve the trace")
    out = {
        "ttft_p95_pct": variation("ttft_ms", "p95"), "tpot_p95_pct": variation("tpot_ms", "p95"),
        "tbt_p99_pct": variation("tbt_ms", "p99"),
        "absolute_decode_delta_count": candidate["decode_attainment"] - base["decode_attainment"],
    }
    n = candidate["contract"]["count"]
    out["strict_decode"] = (candidate["ok"] == n and out["tpot_p95_pct"] <= 5 and out["tbt_p99_pct"] <= 5
                            and candidate["decode_attainment"] / n >= .95
                            and out["absolute_decode_delta_count"] >= 0)
    return out


def token_agreement(base, candidate):
    first = {row["id"]: row for row in jsonl(base / "requests.jsonl")}
    second = {row["id"]: row for row in jsonl(candidate / "requests.jsonl")}
    if set(first) != set(second):
        raise ValueError("Paired correctness requires matching request identities")
    matched = 0
    differing_positions = []
    helps = []
    for key, row in second.items():
        was = first[key]
        if row["status"] != "OK" or was["status"] != "OK":
            continue
        same = was["tokens"] == row["tokens"]
        matched += same
        if not same:
            differing_positions.append(next((i for i, (a, b) in enumerate(zip(was["tokens"], row["tokens"]))
                                             if a != b), min(len(was["tokens"]), len(row["tokens"]))))
        if row["execution"] == "D_local_prefill":
            helps.append(same)
    return {"all_exact": [matched, len(first)], "d_local_exact": [sum(helps), len(helps)],
            "first_different_token_zero_based": distribution(differing_positions)}


def normalized_pairs(root, runs):
    pairs = []
    for epoch, cases in runs.items():
        if epoch in ("recovery", "natural-confirm"):
            candidates = [(f"a_{rate}_{index}", f"b_{rate}_2") for rate in ("2_314", "3_215")
                          for index in (1, 3)]
        elif epoch == "online-persistence":
            candidates = [(f"native_n512_{boundary}", "fifo_n512") for boundary in ("before", "after")]
        elif epoch in ("online-clean", "control-packed", "control-packed-high"):
            candidates = [(f"native_{label.split('_')[1]}", label) for label in cases
                          if label.startswith(("fifo_", "credit_"))]
        else:
            continue
        folder = root / epoch / "online"
        for base, candidate in candidates:
            if base in cases and candidate in cases:
                pairs.append({"epoch": epoch, "base": base, "candidate": candidate,
                              **compare(cases[base], cases[candidate]),
                              "correctness": token_agreement(folder / base, folder / candidate)})
    return pairs


def stage_reference(root):
    result = {}
    for budget in (8192, 16384):
        epoch = f"reference-p{budget}"
        for path in sorted((root / epoch / "online").glob("*/run.json")):
            row = native.summarize(root, path)
            begin, end = row["central_roi_mono"]
            work = jsonl(path.with_name("requests.jsonl"))
            in_roi = sum("first_token" in request and begin <= request["first_token"] < end for request in work)
            result[f"P{budget}/{row['case']}"] = {key: row.get(key) for key in (
                "count", "ok", "qps", "realized_arrival_qps", "request_throughput",
                "prompt_tokens_per_s", "p_completion_roi_tokens_per_s")}
            result[f"P{budget}/{row['case']}"].update(
                p_completion_roi_requests=in_roi, p_completion_roi_requests_per_s=in_roi / (end - begin))
    for path in sorted((root / "reference-decode/online").glob("*_decode_calibration.json")):
        result[path.stem] = summarize_decode(root, path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    result = {}
    input_routes = root / "routed-profiles/measure/route_signatures.npz"
    if input_routes.is_file():
        with np.load(input_routes) as archive:
            result["prefill"] = prefill(root, archive)
            result["causal_signatures"] = causal_signatures(archive)
    if (root / "matched-route-audit/state/complete.json").is_file():
        scoring = json.loads((root / "matched_groups.scoring.json").read_text())
        result["matched_decode"] = matched(root, scoring)
    if (root / "causal-clean/state/complete.json").is_file():
        result["causal_gpu_grouping"] = causal_gpu(root)
    runs = {}
    epochs = ("recovery", "online-clean", "online-ready", "online-cupti", "online-persistence",
              "natural-confirm", "online-cupti16",
              "control-packed", "control-packed-high", "control-dp2", "control-ep2", "control-tp2")
    for epoch in epochs:
        cases = sorted((root / epoch / "online").glob("*/run.json"))
        if not cases:
            continue
        runs[epoch] = {case.parent.name: cohort(case) for case in cases}
        native_cases = [native.summarize(root, path) for path in cases]
        for measured in native_cases:
            entry = runs[epoch][Path(measured["path"]).name]
            total, single = measured["d_accounting_iterations"], measured["d_accounting_iterations_le_one"]
            entry["native_counters"] = {key: measured.get(key) for key in (
                "d_accounting_iterations", "d_accounting_tokens", "d_accounting_iterations_le_one",
                "descriptors_per_transfer", "native_transfer_bytes", "native_transfer_count",
                "mean_nixl_xfer_ms", "mean_nixl_post_ms", "transferred_prompt_tokens",
                "p_preemptions", "d_preemptions", "p_completion_roi_tokens_per_s")}
            entry["native_counters"]["iteration_rows_over_one"] = (
                total - single if total is not None and single is not None else None)
        clock = root / epoch / "d_steps.jsonl"
        if clock.is_file():
            rows = jsonl(clock)
            for label, entry in runs[epoch].items():
                entry["scheduler"] = ready_stats(rows, entry)
                entry["paired_tail_diagnostic"] = paired_tail_locations(rows, root / epoch / "online" / label)
        if epoch == "online-ready":
            for body in native_cases:
                entry = runs[epoch][Path(body["path"]).name]
                entry["counter_delta"] = body["counter_delta"]
                entry["gpm"] = body["gpm"]
                entry["queue_samples"] = body["queue_samples"]
        if epoch in ("online-cupti", "online-cupti16") and (root / epoch / "state/complete.json").is_file():
            by_path = {trial["path"]: trial for trial in native_cases}
            for trial in native_cases:
                if trial["profiled"]:
                    result.setdefault("cupti", {})[epoch] = analyze_profile(root, trial, by_path)
    result["online"] = runs
    result["online_paired"] = normalized_pairs(root, runs)
    result["stage_references"] = stage_reference(root)
    controls = runs.get("online-clean", {})
    result["online_generic_vs_native"] = {
        label: compare(controls[ref], candidate)
        for label, candidate in controls.items() if label.startswith(("fifo_", "credit_"))
        if (ref := f"native_{label.split('_')[1]}") in controls
    }
    observed = runs.get("online-ready", {})
    result["online_observer_vs_clean"] = {
        label: compare(controls[label], row) for label, row in observed.items() if label in controls
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
