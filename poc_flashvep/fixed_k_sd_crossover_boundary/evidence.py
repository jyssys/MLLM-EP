"""Reduce clean serving ledgers, native retirement counters, and stage calibration."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate, combinations
import json
from pathlib import Path
from random import Random
from zoneinfo import ZoneInfo

from ..disaggregated_hybrid_inference_discovery.analyze import quantile
from ..pd_sd_composability_discovery.analyze import (
    all_slo, counters, decode_bursts, decode_pass, speculation_rollup, success,
)
from ..speculation_aware_elastic_serving.analyze import block_interval, clean, paired_data, paired_summary, read, scan
from ..speculation_aware_elastic_serving.temporal import endpoints, ledger, native_intervals, profile, variability, window


WINDOWS = (1, 5, 10, 30, 60, 120, 300)
TOKEN_BOUNDARIES = (0, 32, 64, 128, 256, 512, 1024)


def write(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(file.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(file)


def placement(arm):
    if arm["mode"] == "dp":
        if arm["mixed_cap"]:
            return f"DP{arm['gpus']} phase{arm['mixed_cap']}"
        cap = max(arm["caps"].values(), default=0)
        return f"DP{arm['gpus']} C{cap}"
    if arm["mode"] == "hybrid":
        return f"1P1D+DP2 {arm['hybrid_pd_pct']}% PD"
    return f"{sum(k.startswith('P') for k in arm['caps'])}P{sum(k.startswith('D') for k in arm['caps'])}D"


def contracts(root, online):
    seen = set()
    for arm in online:
        epoch = arm["epoch"]
        if epoch in seen:
            continue
        seen.add(epoch)
        receipts = root / epoch / "state"
        devices = read(receipts / "environment.json")["selected_uuids"]
        roles = arm["runtime_speculation"]
        loaded = {key: spec["configured_speculative_tokens"] for key, spec in roles.items()}
        guarded = [key for key in roles if key.startswith(("D", "R"))]
        usage = arm["memory_bytes"]
        yield {"epoch": epoch, "finished": arm["finished"], "devices": devices, "method": arm["decoder"],
               "width": arm["width"], "target_rows": arm["caps"], "per_rank_cache_blocks": arm["target_blocks"],
               "actual_proposal_widths": loaded, "packed_transfer": arm["pack"], "allocated_memory_bytes": usage,
               "fixed_decode_width": bool(guarded) and all(loaded[key] == arm["width"] for key in guarded),
               "adaptive_verification_enabled": any(spec["dynamic_verification"] or spec["adaptive_verification"]
                                                    for spec in roles.values()),
               "apc": arm["apc"], "runtime": arm["runtime"], "observed_requests": arm["n"]}


def stage_calibration(root, online, series=None):
    prefix = f"{series}-dense-" if series else "stages-"
    prefill = [a for a in online if a["epoch"].startswith(prefix) and a["mode"] == "prefill" and a["finished"]]
    decode = []
    for arm in decode_bursts(root):
        if not arm["epoch"].startswith(prefix):
            continue
        path = root / arm["epoch"] / "result" / f"{arm['case']}-decode-metrics"
        spec = speculation_rollup(counters(path, ("vllm:spec_decode_",), ("D",))).get("D0", {})
        rounds = spec.get("verification_rounds", 0)
        arm.update(spec=spec, accepted_plus_seed=1 + spec["accepted"] / rounds if rounds else None)
        decode.append(arm)
    skips = [read(path) | {"case": path.stem, "epoch": path.parent.parent.name}
             for path in sorted(root.glob(f"{prefix}*/result/*-capacity-skipped.json"))]
    return {"prefill": prefill, "decode": decode, "skips": skips}


def observation_pairs(root, online):
    by_key = {(a["epoch"], a["name"]): a for a in online}
    for observed in online:
        if not observed["finished"] or not observed["name"].endswith("_observer"):
            continue
        epoch = observed["epoch"]
        label = observed["name"].removesuffix("_observer")
        reference = by_key.get((epoch, label)) or by_key.get((epoch, label + "_clean_before"))
        file = root / epoch / "result" / f"{label}-observer.json"
        if reference and file.is_file() and observed["decoder"] != "ar":
            follow = by_key.get((epoch, label + "_clean_after"))
            yield reference, observed, file, follow


def rolling_windows(seconds, horizon, widths):
    fields = set().union(*(sample.keys() for sample in seconds))
    cumulative = {field: list(accumulate((sample.get(field, 0) for sample in seconds), initial=0))
                  for field in fields}
    output = {}
    for width in widths:
        trailing = []
        for edge in range(width, horizon + 1):
            start = edge - width
            total = {field: series[edge] - series[start] for field, series in cumulative.items()}
            value = window([total], 0, width)
            trailing.append({"trailing_edge_s": edge, "yield": value["yield"], "acceptance": value["acceptance"],
                             "commit_tps": value["commit_tps"], "active_decode": value["active_decode"],
                             "large_pure_share": value["large_pure_share"]})
        output[width] = trailing
    return output


def join_delivery_stall(row, events, schedule):
    client = row["token_times"]
    if len(client) < 2 or not events:
        return None
    ends = list(accumulate(event[1] for event in events))
    if ends[-1] != len(client) and not (ends[-1] == len(client) + 1 and events[-1][5] == 0):
        return None
    after = max(range(len(client) - 1), key=lambda i: client[i + 1] - client[i])
    before_round, after_round = [events[bisect_right(ends, position)] for position in (after, after + 1)]
    first, last = before_round[0], after_round[0]
    client_ms = (client[after + 1] - client[after]) * 1000
    engine_ms = (last - first) / 1e6
    out = {"after_output_index": after, "engine_gap_ms": engine_ms,
           "delivery_gap_ms": client_ms, "delivery_delay_change_ms": client_ms - engine_ms,
           "proposed": after_round[2], "accepted": after_round[4], "emitted": after_round[1]}
    if last in schedule:
        start_ns, prompt_rows, total_rows, active_decoders = schedule[last]
        out.update(schedule_to_retire_ms=(last - start_ns) / 1e6,
                   prior_retirement_to_schedule_ms=(start_ns - first) / 1e6 if first != last else None,
                   prompt_rows=prompt_rows, total_rows=total_rows, active_decoders=active_decoders)
    return out


def pack_observation(root, reference, observed, capture, follow):
    result = profile(root, reference, observed, capture, follow)
    clock, received = ledger(root, observed)
    horizon = result["offered_horizon_s"]
    result["window_variability"] = {}
    result["windows"] = {}
    for width in WINDOWS:
        measured = [window(result["seconds"], start, width) for start in range(0, horizon - width + 1, width)]
        result["windows"][width] = measured
        result["window_variability"][width] = variability(measured, width)
    result["rolling_windows"] = rolling_windows(result["seconds"], horizon, WINDOWS)

    per_request = {r["request_index"]: r for r in result["by_request"]}
    client_records = {r["study_request_index"]: r for r in received}
    details = read(capture)
    position = defaultdict(Counter)
    for role, workers in details.items():
        counter = workers[0]["geometry"]
        if not role.startswith(("D", "R")):
            continue
        schedule = {ts: row for ts, *row in counter["steps"]}
        for request, events in counter["tokens"].items():
            if "pd-study-" not in request:
                continue
            index = int(request.split("pd-study-", 1)[1].split(":", 1)[0])
            if index in per_request:
                waits = [(second[0] - first[0]) / 1e6 for first, second in zip(events, events[1:])]
                join = join_delivery_stall(client_records[index], events, schedule)
                per_request[index].update(engine_gap_max_ms=max(waits, default=0), worker=role,
                                          largest_delivery_gap=join)
            emitted = 0
            for _, output, proposed, padding, accepted, finish_reason, _, _ in events:
                if proposed == reference["width"] and not padding and finish_reason < 0:
                    bucket = bisect_right(TOKEN_BOUNDARIES, emitted) - 1
                    position[bucket].update(rounds=1, committed=output, accepted=accepted, proposed=proposed)
                emitted += output
    result["generation_position"] = [
        {"previously_emitted_from": TOKEN_BOUNDARIES[index],
         "previously_emitted_to": TOKEN_BOUNDARIES[index + 1] if index + 1 < len(TOKEN_BOUNDARIES) else None,
         "mean_commit": counts["committed"] / counts["rounds"], **counts}
        for index, counts in sorted(position.items())
    ]
    failing = [r for r in received if success(r) and not decode_pass(r)]
    result["decode_failure_breakdown"] = {
        "total": len(failing), "tpot": sum(r["tpot_ms"] > 33 for r in failing),
        "delivery_stall": sum(max(r["itl_ms"], default=0) > 34 for r in failing),
        "engine_stall_joined": sum(per_request.get(r["study_request_index"], {}).get("engine_gap_max_ms", 0) > 34
                                   for r in failing),
        "engine_join_coverage": sum(r["study_request_index"] in per_request for r in failing),
        "missing_or_failed": len(received) - sum(success(r) for r in received),
    }
    failed_joins = [per_request.get(r["study_request_index"], {}).get("largest_delivery_gap") for r in failing]
    result["decode_failure_breakdown"].update(
        exact_gap_join_coverage=sum(gap is not None for gap in failed_joins),
        exact_gap_engine_over_34=sum(gap is not None and gap["engine_gap_ms"] > 34 for gap in failed_joins),
    )
    result["queue_samples"] = {role: [[round(stamp / 1e9 - clock, 6), *values] for stamp, *values in
                                     workers[0]["geometry"].get("queues", [])] for role, workers in details.items()}
    result["request_shapes"] = [{"index": r["study_request_index"], "input": r["input"],
                                "output": len(r["tokens"]), "max_positive_gap_ms": max(r["itl_ms"], default=0),
                                "engine_gap_max_ms": per_request.get(r["study_request_index"], {}).get("engine_gap_max_ms"),
                                "largest_delivery_gap": per_request.get(r["study_request_index"], {}).get("largest_delivery_gap"),
                                "ttft_ms": r.get("arrival_ttft_ms"), "decode_slo": decode_pass(r)}
                               for r in received]
    return {"epoch": reference["epoch"], "case": reference["name"], "architecture": placement(reference),
            "method": reference["decoder"], "width": reference["width"], "n": reference["n"], "qps": reference["qps"],
            "contexts": reference["trace_inputs"], "outputs": reference["output_tokens"], "natural": reference["natural"],
            "clean_yield": reference["accepted_plus_seed_per_round"], "profile": result}


def group_key(arm):
    return (arm["trace_sha256"], arm["name"], arm["qps"], arm["model"], arm["decoder"], arm["width"],
            arm["gpus"], tuple(arm["device_uuids"]), arm["natural"], arm["apc"], arm["runtime"],
            tuple(sorted(set(arm["target_blocks"].values()))), arm["n"])


def comparable_groups(online):
    studies = defaultdict(list)
    for arm in clean(online):
        if arm["mode"] != "prefill" and not arm["series"].startswith(("pilot", "additional-pilot")):
            studies[group_key(arm)].append(arm)
    return [members for members in studies.values() if len(members) > 1]


def endpoint_choice(arms):
    eligible = [a for a in arms if a["decode_fraction"] >= .95 and a["e2e_ms"]["p95"] is not None]
    e2e = min(eligible, key=lambda x: x["e2e_ms"]["p95"], default=None)
    goodput = max(arms, key=lambda x: (x["goodput"], -(x["e2e_ms"]["p95"] or float("inf"))))
    pd = [a for a in arms if a["mode"] == "pd"]
    protect = max(pd, key=lambda a: (a in eligible, a["goodput"] if a in eligible else a["decode_fraction"],
                                     -(a["e2e_ms"]["p95"] or float("inf"))), default=None)

    def ratio(arm, key, rank):
        value, baseline = arm[key][rank], protect[key][rank]
        return value / baseline if value is not None and baseline else None

    def relative(arm):
        if not protect:
            return None
        return {"reference": protect["epoch"], "reference_absolute_feasible": protect in eligible,
                "tpot_ratio": ratio(arm, "tpot_ms", "p95"),
                "stall_ratio": ratio(arm, "positive_gap_ms", "p99"),
                "decode_difference": arm["decode_fraction"] - protect["decode_fraction"],
                "joint_difference": (arm["joint_pass"] - protect["joint_pass"]) / arm["n"]}

    return {"absolute_e2e": e2e["epoch"] if e2e else None, "joint_goodput": goodput["epoch"],
            "feasible": [x["epoch"] for x in eligible], "relative": {x["epoch"]: relative(x) for x in arms}}


def attainment_delta(pairs, test):
    difference = [int(test(a)) - int(test(b)) for a, b in pairs]
    n = len(difference)
    if not n:
        return {"offered": 0, "difference": None, "ci95": None}
    size = min(n, 8)
    blocks = [difference[i:i + size] for i in range(n - size + 1)]
    rng = Random(261202)
    sample = []
    for _ in range(480):
        draws = [v for block in rng.choices(blocks, k=(n + size - 1) // size) for v in block]
        sample.append(sum(draws[:n]) / n)
    return {"offered": n, "difference": sum(difference) / n,
            "ci95": [quantile(sample, .025), quantile(sample, .975)]}


def analyze_groups(root, online):
    for arms in comparable_groups(online):
        winners = endpoint_choice(arms)
        anchor = next((r for r in arms if r["epoch"] == winners["absolute_e2e"]), arms[0])
        comparisons = []
        for arm in arms:
            if arm is anchor:
                continue
            pairs = paired_data(root, arm, anchor, successful_only=False)
            complete = [(a, b) for a, b in pairs if success(a) and success(b)]
            report = paired_summary(complete, seed=261202)
            report.update(decode_attainment_delta=attainment_delta(pairs, decode_pass),
                          joint_attainment_delta=attainment_delta(pairs, all_slo))
            if arm["natural"] and arm["series"].startswith(("wild-long-", "docs-long-")):
                same_size = [(a, b) for a, b in complete if len(a["tokens"]) == len(b["tokens"])]
                latencies = [(1000 * (a["finish"] - a["arrival"]), 1000 * (b["finish"] - b["arrival"]))
                             for a, b in same_size]
                report["outcome_length_control"] = {
                    "requests_with_equal_output_length": len(same_size),
                    "p95_e2e_delta_ci95_ms": block_interval(latencies, (1, -1), 261204),
                    "scope": "posthoc shape diagnostic, not used for endpoint selection"}
            comparisons.append({"candidate": arm["epoch"], "reference": anchor["epoch"], **report})
        yield {"key": group_key(arms[0]), "winners": winners,
               "arms": [{"epoch": a["epoch"], "architecture": placement(a), "caps": a["caps"]} for a in arms],
               "paired": comparisons}


def boundary_candidates(root, online):
    cells = defaultdict(dict)
    for arm in clean(online):
        prefix, separator, stratum = arm["name"].rpartition("-")
        if not separator or stratum not in {"low", "high"} or not arm["series"].startswith(
                ("screen-", "decode-pressure-", "wild-pressure-")):
            continue
        key = (prefix, arm["qps"], arm["decoder"], arm["width"], arm["gpus"], arm["natural"], arm["n"])
        cells[key].setdefault(stratum, {})[arm["series"]] = arm

    for key, strata in sorted(cells.items()):
        if set(strata) != {"low", "high"}:
            continue
        low, high = strata["low"], strata["high"]
        common = sorted(low.keys() & high.keys())
        if len(common) < 2:
            continue
        result = {"case": list(key), "architectures": [placement(low[n]) for n in common], "endpoints": {}, "reversals": []}
        for label, arms in strata.items():
            result["endpoints"][label] = endpoint_choice([arms[n] for n in common])
        for left, right in combinations(common, 2):
            edges = [(group[left], group[right]) for group in (low, high)]
            latency = [a["e2e_ms"]["p95"] - b["e2e_ms"]["p95"] for a, b in edges
                       if a["e2e_ms"]["p95"] is not None and b["e2e_ms"]["p95"] is not None]
            goodput = [a["goodput"] - b["goodput"] for a, b in edges]
            feasibility = [[a["decode_fraction"] >= .95, b["decode_fraction"] >= .95] for a, b in edges]
            rank_change = len(latency) == 2 and latency[0] * latency[1] < 0
            latency_flip = rank_change and all(all(pair) for pair in feasibility)
            feasible_change = feasibility[0] != feasibility[1]
            goodput_flip = goodput[0] * goodput[1] < 0
            if not (latency_flip or feasible_change or goodput_flip):
                continue
            intervals = interaction = None
            if latency_flip:
                matched = [paired_data(root, a, b, successful_only=False) for a, b in edges]
                intervals = [paired_summary([(a, b) for a, b in rows if success(a) and success(b)],
                                            261202)["e2e_p95_delta_ci95_ms"] for rows in matched]
                if len(matched[0]) == len(matched[1]):
                    l0, h0 = [rows[0][0]["arrival"] for rows in matched]
                    four_way = [a + b for a, b in zip(*matched, strict=True)]
                    same_offsets = all(abs((a["arrival"] - l0) - (c["arrival"] - h0)) <= 1e-5
                                       for a, _, c, _ in four_way)
                    if same_offsets:
                        samples = [tuple(1000 * (r["finish"] - r["arrival"]) for r in joint)
                                   for joint in four_way if all(success(r) for r in joint)]
                        interaction = {"paired_arrivals": len(samples), "e2e_gap_change_ms": latency[1] - latency[0],
                                       "e2e_gap_change_ci95_ms": block_interval(samples, (-1, 1, 1, -1), 261203)}
            result["reversals"].append({"left": placement(low[left]), "right": placement(low[right]),
                                        "latency_rank": latency_flip, "feasibility_change": feasible_change,
                                        "goodput_rank": goodput_flip, "e2e_delta_ms": latency,
                                        "e2e_delta_ci95_ms": intervals, "goodput_delta": goodput,
                                        "matched_arrival_interaction": interaction,
                                        "decode_pass": [[a["decoded_pass"], b["decoded_pass"]] for a, b in edges],
                                        "realized_yield": [[a["accepted_plus_seed_per_round"], b["accepted_plus_seed_per_round"]]
                                                           for a, b in edges]})
        yield result


def natural_attainment(root, online):
    for arm in clean(online):
        if not arm["natural"] or not arm["series"].startswith(("natural-screen-", "natural-low-", "wild-long-", "docs-long-")):
            continue
        _, data = ledger(root, arm)
        observed = [(r["tpot_ms"], max(r["itl_ms"], default=0), r["arrival_ttft_ms"], len(r["tokens"]))
                    for r in data if success(r)]
        limits = [(tpot, stall) for tpot in (20, 25, 33, 40) for stall in (30, 34, 40, 50)]
        grid = [{"tpot_limit_ms": t, "stall_limit_ms": s,
                 "decode": sum(rate <= t and gap <= s for rate, gap, _, _ in observed),
                 "joint": sum(rate <= t and gap <= s and ttft <= 5000 for rate, gap, ttft, _ in observed)}
                for t, s in limits]
        bins = [0, 128, 256, 512, 1024, float("inf")]
        output_strata = [{"minimum_tokens": start, "maximum_tokens_inclusive": stop - 1 if stop != float("inf") else None,
                          "completed": sum(start <= n < stop for _, _, _, n in observed),
                          "tpot_miss": sum(start <= n < stop and rate > 33 for rate, _, _, n in observed),
                          "stall_miss": sum(start <= n < stop and gap > 34 for _, gap, _, n in observed)}
                         for start, stop in zip(bins, bins[1:])]
        yield {"epoch": arm["epoch"], "case": arm["name"], "qps": arm["qps"], "offered": len(data),
               "completed": len(observed), "configured_cap_reached": sum(
                   len(r["tokens"]) == r["expected_output"] for r in data if success(r)),
               "stall_only_misses": sum(rate <= 33 and gap > 34 for rate, gap, _, _ in observed),
               "tpot_only_misses": sum(rate > 33 and gap <= 34 for rate, gap, _, _ in observed),
               "both_decode_misses": sum(rate > 33 and gap > 34 for rate, gap, _, _ in observed),
               "absolute_slo_sensitivity": grid, "completed_by_output": output_strata}


def carried_at(records, edge):
    def count(predicate):
        return sum(predicate(r) for r in records)

    carried = [r["finish"] for r in records if r["arrival"] < edge < r["finish"]]
    return {"outstanding": len(carried), "observed_last_completion_after_edge_s": max(carried, default=edge) - edge,
            "producer_http": count(lambda r: (r.get("p_submit") or float("inf")) < edge < (r.get("p_finish") or -1)),
            "decoder_before_first": count(lambda r: (r.get("d_submit") or float("inf")) < edge < (r.get("first_token") or -1)),
            "delivering": count(lambda r: bool(r["token_times"]) and r["token_times"][0] < edge < r["finish"])}


def arrival_windows(root, arms, widths=WINDOWS):
    per_arm = {a["epoch"]: ledger(root, a) for a in arms}
    horizon = min(data[-1]["arrival"] - clock for clock, data in per_arm.values())
    arrivals = {key: [r["arrival"] for r in data] for key, (_clock, data) in per_arm.items()}
    delivered = {key: sorted(t for r in data for t in r["token_times"]) for key, (_clock, data) in per_arm.items()}
    finished = {key: sorted(r["finish"] for r in data if success(r)) for key, (_clock, data) in per_arm.items()}
    joint = {key: sorted(r["finish"] for r in data if all_slo(r)) for key, (_clock, data) in per_arm.items()}
    output = []
    for width in widths:
        for start in range(0, int(horizon) - width + 1, width):
            score = {}
            for epoch, (clock, records) in per_arm.items():
                left, right = clock + start, clock + start + width
                observed_arrivals = arrivals[epoch]
                group = records[bisect_left(observed_arrivals, left):bisect_left(observed_arrivals, right)]
                stats = endpoints(group)
                def rate(stamps):
                    return (bisect_left(stamps, right) - bisect_left(stamps, left)) / width

                stats.update(goodput_offer_time=stats["joint"] / width,
                             committed_output_tps=rate(delivered[epoch]), completed_requests_per_s=rate(finished[epoch]),
                             joint_completed_per_s=rate(joint[epoch]),
                             carry=carried_at(records, left))
                score[epoch] = stats
            first = next(iter(score.values()))
            if any(value["offered"] != first["offered"] for value in score.values()):
                raise ValueError("Architecture arrivals are not aligned")
            if not first["offered"]:
                continue
            eligible = [epoch for epoch, stats in score.items() if stats["decode"] / stats["offered"] >= .95]
            output.append({"start_s": start, "width_s": width, "offered": first["offered"], "arms": score,
                           "best_absolute_e2e": min(eligible, key=lambda e: score[e]["e2e"], default=None),
                           "best_joint_goodput": max(score, key=lambda e: (score[e]["goodput_offer_time"],
                                                                           -score[e]["e2e"] if score[e]["e2e"] is not None else -1e15))})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--table", choices=("online", "stages", "observations", "all"), default="all")
    args = parser.parse_args()
    online, failed = scan(args.root)
    if args.table in ("all", "online"):
        write(args.out / "online.json", {"arms": online, "failed": failed})
        write(args.out / "matched.json", list(analyze_groups(args.root, online)))
        write(args.out / "boundaries.json", list(boundary_candidates(args.root, online)))
        write(args.out / "natural_attainment_sensitivity.json", list(natural_attainment(args.root, online)))
        write(args.out / "contract_audit.json", list(contracts(args.root, online)))
    if args.table in ("all", "stages"):
        write(args.out / "stage_capacity.json", stage_calibration(args.root, online))
    if args.table in ("all", "observations"):
        records = [pack_observation(args.root, *entry) for entry in observation_pairs(args.root, online)]
        write(args.out / "observations.json", records)
        reporting = [native_intervals(args.root, arm, ZoneInfo("Asia/Seoul")) for arm in clean(online)
                     if arm["series"].startswith(("wild-long-", "docs-long-"))]
        if reporting:
            write(args.out / "native_long_intervals.json", reporting)


if __name__ == "__main__":
    main()
