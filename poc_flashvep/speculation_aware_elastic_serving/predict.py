"""Fit and score conventional and SD-specific cost predictors on paired holdouts."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean, median

import numpy as np

from .analyze import ARM, read
from ..pd_sd_composability_discovery.analyze import all_slo, decode_pass, rows, summary, success


METRICS = ("ttft_ms", "tpot_ms", "stall_ms", "e2e_ms", "joint_fraction", "decode_fraction")


def independent_profiles(report):
    prefill, decode, execution = {}, defaultdict(dict), {}
    for arm in report["online"]:
        if (arm["series"] == "geometry" and arm["mode"] == "dp" and arm["name"].endswith("_clean_after")
                and arm["finished"] and arm["accepted_plus_seed_per_round"]):
            execution[arm["decoder"], arm["width"]] = (arm["accepted_plus_seed_per_round"], None)
        if arm["mode"] != "prefill" or arm["series"] not in {"capacity", "capacity-context"} or not arm["finished"]:
            continue
        context = int(arm["trace_inputs"]["p50"])
        key = arm["decoder"], arm["width"], context
        engine = arm["engine_metrics"]["PREF0"]["mean_ms"]
        if key not in prefill or arm["series"] == "capacity-context":
            prefill[key] = (arm["request_throughput"], engine.get("request_prefill_time_seconds", arm["ttft_ms"]["p50"]))

    for arm in report["decode_bursts"]:
        if not arm["epoch"].startswith("capacity-") or arm["evidence"] != "MEASURED_PHYSICAL":
            continue
        shape = ARM.fullmatch(arm["epoch"]).groupdict()
        case = arm["case"].split("-", 1)[0]
        context = {"long": 16384, "middle": 8192, "short": 4096}[case]
        key = shape["decoder"], int(shape["width"]), context
        if arm["completed"] == arm["n"] and arm["post_first_tokens_per_s"]:
            decode[key][arm["n"]] = (arm["post_first_tokens_per_s"], arm["decode_pass"] / arm["n"],
                                      arm["positive_gap_ms"]["p99"])

    for probe in report["observers"]:
        if probe["mode"] != "dp" or probe["evidence"] != "TRACE_ANALYSIS" or not probe["exact_committed_per_verify_round"]:
            continue
        execution[probe["decoder"], probe["width"]] = (probe["exact_committed_per_verify_round"], probe["large_pure_share"])
    # Keep the extra geometry feature only when it is qualified across all
    # included speculator profiles. The causal commit proxy works in either case.
    if any(large is None for _, large in execution.values()):
        execution = {k: (commits, None) for k, (commits, _) in execution.items()}
    return prefill, decode, execution


def prior_snapshot(records, cutoff):
    # A record may have completed later in the stored ledger. Limit every
    # observation here to events visible by the prediction timestamp.
    pending_p = pending_d = remaining = observed_tokens = chunks = 0
    decode_occupancy_s = 0.0
    finished = []
    generation_costs = []
    for row in records:
        stamps = row["token_times"]
        visible = bisect_right(stamps, cutoff)
        observed_tokens += visible
        if visible:
            chunks += 1 + sum(a != b for a, b in zip(stamps[:visible], stamps[1:visible]))
        if visible > 1:
            generation_costs.append(1000 * (stamps[visible - 1] - stamps[0]) / (visible - 1))
        if visible:
            decode_occupancy_s += min(cutoff, row["finish"]) - stamps[0]
        if row["finish"] <= cutoff:
            if success(row):
                finished.append(row)
        elif row.get("first_token", float("inf")) <= cutoff:
            pending_d += 1
            remaining += max(0, row["expected_output"] - visible)
        else:
            pending_p += 1
    interval = cutoff - records[0]["arrival"]
    return {"prefill_pending": pending_p, "decode_pending": pending_d, "remaining": remaining,
            "past_rps": len(finished) / interval,
            "past_output_tps": observed_tokens / interval,
            "mean_live_decode": decode_occupancy_s / interval,
            "past_ttft": median([row["arrival_ttft_ms"] for row in finished]) if finished else 0,
            "past_tpot": median(generation_costs) if generation_costs else 0,
            "visible_tokens_per_chunk": observed_tokens / max(1, chunks)}


def feature_rows(arm, workload, snapshot, profiles, calibrated_commit=None):
    prefill, decode, execution = profiles
    tokens, output, arrivals = workload
    context = min((4096, 8192, 16384), key=lambda n: abs(np.log(n / tokens)))
    # Offered arrival rate is estimated from the prefix at this cutoff. Fixed
    # input lengths and maximum output budgets are announced on arrival.
    lengths = [np.log(tokens / 4096), np.log(output / 128), np.log(arrivals), np.log(arrivals * tokens / 16384)]
    history = [np.log1p(snapshot[k]) for k in ("prefill_pending", "decode_pending", "remaining", "past_rps", "past_ttft",
                                             "past_output_tps", "past_tpot")]
    values = {"workload": lengths, "queue": lengths + history}
    for name, method, width in (("ar", "ar", 0), ("sd", arm["decoder"], arm["width"])):
        key = method, width, context
        if key not in prefill or key not in decode:
            return None
        rate_p, p_ms = prefill[key]
        rate_d = max((v[0] for v in decode[key].values() if v[1] == 1), default=0)
        if not rate_d:
            return None
        concurrency = 1 + snapshot["mean_live_decode"] / (2 if arm["mode"] == "dp" else 1)
        batch = min(decode[key], key=lambda k: abs(k - concurrency))
        batch_rate, batch_attainment, batch_gap = decode[key][batch]
        p_load, d_load = arrivals / rate_p * tokens / context, arrivals * output / rate_d
        phases = [np.log(p_ms * tokens / context), np.log(output / rate_d), p_load, d_load,
                  max(0, p_load - 1), max(0, d_load - 1), np.log(output * batch / batch_rate),
                  1 - batch_attainment, np.log1p(batch_gap)]
        values[name] = lengths + history + phases
    key = arm["decoder"], arm["width"]
    if arm["decoder"] == "ar":
        return values
    if key not in execution:
        return None
    commit, large = execution[key]
    if calibrated_commit:
        commit = calibrated_commit
    values["yield_calibrated"] = values["sd"] + [commit]
    values["specific"] = values["yield_calibrated"] + [(output - 1) / commit, snapshot["remaining"] / commit,
                                                     snapshot["visible_tokens_per_chunk"]]
    if large is not None:
        values["specific"].append(large)
    return values


def holdouts(report, root):
    profiles = independent_profiles(report)
    index = {(r["epoch"], r["name"]): r for r in report["online"]}
    independent_groups = {(series, method): read(file) for series, folder in (("domains", ""), ("middle-yield", "middle-yield"))
                          for method in ("dflash", "eagle3")
                          if (file := root / "workloads" / folder / f"{method}-selection.json").is_file()}
    episodes = []
    for pair in report["paired"]:
        if (pair["series"] not in {"primary", "budget-match", "secondary", "domains", "middle-yield", "mid-pressure"}
                or pair["evidence"] != "MEASURED_ONLINE"
                or pair["gpus"] != 2 or pair["model"] != "dense" or pair["n"] < 64):
            continue
        if pair["pd"].startswith("primary-tuned-"):
            continue
        calibrated_commit = None
        group = independent_groups.get((pair["series"], pair["method"]))
        if group:
            calibrated_commit = group[pair["case"].split("-")[0]]["calibration_mean_commit"]
        episode = {}
        for route in ("dp", "pd"):
            arm = index[pair[route], pair["case"]]
            data = sorted(rows(root / arm["ledger"]), key=lambda row: row["arrival"])
            length = len(data) // 2
            history, target = data[:length], data[length:]
            cutoff = target[0]["arrival"]
            workload = (median(r["input"] for r in history), median(r["expected_output"] for r in history),
                        length / (cutoff - history[0]["arrival"]))
            values = feature_rows(arm, workload, prior_snapshot(history, cutoff), profiles, calibrated_commit)
            later_cost = latency_targets(target)
            prior_cost = latency_targets([r for r in history if r["finish"] <= cutoff])
            if values is None or later_cost is None or prior_cost is None:
                break
            episode[route] = {"features": values, "target": later_cost, "recent": prior_cost,
                              "epoch": arm["epoch"], "cutoff_index": length}
        if len(episode) == 2:
            episode.update(case=pair["case"], decoder=pair["method"], width=pair["width"],
                           qps=pair["qps"], group="domain-" + pair["series"] if group else pair["trace_sha256"])
            episodes.append(episode)
    return episodes


def estimate(train, sample, method):
    features = np.asarray([r["features"][method] for r in train])
    observed = np.asarray([r["target"] for r in train])
    target = np.column_stack((np.log1p(observed[:, :4]), observed[:, 4:]))
    origin = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), .05)
    normalized = (features - origin) / scale
    x = (np.asarray(sample["features"][method]) - origin) / scale
    # Equal ridge penalty and held-out episodes for both calibrated policies.
    coeff = np.linalg.solve(normalized.T @ normalized + 4 * np.eye(len(x)), normalized.T @ (target - target.mean(axis=0)))
    estimate = x @ coeff + target.mean(axis=0)
    return np.maximum(0, np.expm1(estimate[:4])).tolist() + np.clip(estimate[4:], 0, 1).tolist()


def latency_targets(sample):
    valid = [r for r in sample if success(r)]
    if not valid:
        return None
    gaps = [t for r in valid for t in r["itl_ms"] if t > 0]
    return [summary(r["arrival_ttft_ms"] for r in valid)["p95"], summary(r["tpot_ms"] for r in valid)["p95"],
            summary(gaps)["p99"], summary(1000 * (r["finish"] - r["arrival"]) for r in valid)["p95"],
            sum(all_slo(r) for r in sample) / len(sample), sum(decode_pass(r) for r in sample) / len(sample)]


def preference(records, latency_first=False):
    def order(row):
        e2e, joint, decode = row[3:]
        if decode < .95:
            return False, decode, -e2e
        return True, -e2e if latency_first else joint, -e2e
    return max(records, key=lambda route: order(records[route]))


def evaluate(episodes):
    output = []
    for test in (e for e in episodes if e["decoder"] != "ar"):
        calibration = [e for e in episodes if e["group"] != test["group"] and not e["group"].startswith("domain-")]
        train = [e for e in calibration if e["decoder"] != "ar"]
        ar_train = [e for e in calibration if e["decoder"] == "ar"]
        if len(train) < 5 or len(ar_train) < 4:
            continue
        actual = {route: test[route]["target"] for route in ("dp", "pd")}
        best = preference(actual)
        latency_best = preference(actual, latency_first=True)
        error = {}
        for name in (*test["dp"]["features"], "recent"):
            calibration = ar_train if name == "ar" else train
            if name == "recent":
                predicted = {route: test[route]["recent"] for route in ("dp", "pd")}
            else:
                predicted = {route: estimate([e[route] for e in calibration], test[route], name) for route in ("dp", "pd")}
            choice = preference(predicted)
            latency_choice = preference(predicted, latency_first=True)
            error[name] = {"prediction": predicted, "choice": choice, "correct": choice == best,
                           "latency_choice": latency_choice, "latency_correct": latency_choice == latency_best,
                           "false_safe": predicted[choice][5] >= .95 and actual[choice][5] < .95,
                           "e2e_regret_ms": actual[choice][3] - actual[best][3],
                           "joint_fraction_regret": actual[best][4] - actual[choice][4],
                           "absolute_error": [mean(abs(predicted[route][i] - actual[route][i]) for route in ("dp", "pd"))
                                              for i in range(len(METRICS))]}
        output.append({k: test[k] for k in ("case", "decoder", "width", "qps", "group")} |
                      {"actual": actual, "actual_choice": best, "actual_latency_choice": latency_best, "train_count": len(train),
                       "ar_train_count": len(ar_train), "models": error})
    return output


def feature_comparison(rows):
    blocks = defaultdict(list)
    for row in rows:
        augmented = row["models"]["specific"]
        conventional = row["models"]["yield_calibrated"]
        blocks[row["group"]].append([int(augmented["correct"]) - int(conventional["correct"]),
                                     int(augmented["latency_correct"]) - int(conventional["latency_correct"]),
                                     augmented["joint_fraction_regret"] - conventional["joint_fraction_regret"],
                                     augmented["absolute_error"][3] - conventional["absolute_error"][3]])
    if not blocks:
        return {}
    groups = list(blocks.values())
    rng = Random(140)
    samples = [np.mean([row for group in rng.choices(groups, k=len(groups)) for row in group], axis=0)
               for _ in range(1500)]
    labels = ("accuracy", "latency_accuracy", "joint_fraction_regret", "e2e_mae_ms")
    return {"num_source_groups": len(groups),
            "metric_order": labels,
            "specific_minus_yield_calibrated": np.mean([row for group in groups for row in group], axis=0).tolist(),
            "descriptive_cluster_ci95": np.quantile(samples, (.025, .975), axis=0).T.tolist()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summary", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    episodes = holdouts(read(args.summary), args.root)
    rows = evaluate(episodes)
    rollup = {}
    if rows:
        for name in rows[0]["models"]:
            records = [e["models"][name] for e in rows]
            rollup[name] = {"n": len(records), "accuracy": mean(r["correct"] for r in records),
                            "latency_accuracy": mean(r["latency_correct"] for r in records),
                            "false_safe": sum(r["false_safe"] for r in records),
                            "joint_fraction_regret": mean(r["joint_fraction_regret"] for r in records),
                            "e2e_regret_ms": mean(r["e2e_regret_ms"] for r in records),
                            "mae": dict(zip(METRICS, np.asarray([r["absolute_error"] for r in records]).mean(axis=0).tolist()))}
    data = {"evidence": "TRACE_ANALYSIS", "metrics_order": METRICS, "holdouts": rows, "comparison": rollup,
            "additional_features": feature_comparison(rows)}
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
