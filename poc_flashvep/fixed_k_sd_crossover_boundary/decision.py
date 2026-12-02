"""Measure persistence and forecast value from aligned static serving histories."""

import argparse
from bisect import bisect_left
from math import ceil, sqrt
from pathlib import Path
from statistics import StatisticsError, correlation, fmean, median
from zoneinfo import ZoneInfo

from .evidence import WINDOWS, arrival_windows, comparable_groups, endpoint_choice, placement, scan, write
from .replication import choose_group
from ..disaggregated_hybrid_inference_discovery.analyze import quantile
from ..pd_sd_composability_discovery.analyze import all_slo, success
from ..speculation_aware_elastic_serving.analyze import read
from ..speculation_aware_elastic_serving.temporal import delivered_activity, endpoints, ledger, native_intervals, rank, shift_decode, window


# Median admission-path charges measured by the previous two-H200 experiment.
RESIDENT_CHARGES = {"dflash": {"dp": .721, "pd": 1.331},
                    "eagle3": {"dp": .690, "pd": 1.333}}


def spells(records, field):
    spans = []
    for item in records:
        mode = item[field]
        width = item["width_s"]
        if mode is None:
            continue
        start = item["start_s"]
        if spans and spans[-1]["winner"] == mode and start == spans[-1]["end_s"]:
            spans[-1]["end_s"] += width
        else:
            spans.append({"winner": mode, "start_s": start, "end_s": start + width})
    return [s | {"duration_s": s["end_s"] - s["start_s"]} for s in spans]


def future_envelope(histories, incumbent):
    groups = list(histories.values())
    opportunities = []
    for alternatives in zip(*groups, strict=True):
        if len({r["id"] for r in alternatives}) != 1:
            raise ValueError("Arrival identities differ across static histories")
        good = [r for r in alternatives if success(r)]
        opportunities.append({"joint": any(all_slo(r) for r in alternatives),
                              "best_latency_ms": min(((r["finish"] - r["arrival"]) * 1000 for r in good), default=None)})
    static = sum(all_slo(r) for r in histories[incumbent])
    available = sum(r["joint"] for r in opportunities)
    return {"evidence": "OFFLINE_ORACLE", "static_joint_requests": static, "available_joint_requests": available,
            "offered": len(opportunities), "offered_ceiling_gain": len(opportunities) / static - 1 if static else None,
            "recorded_path_ceiling_gain": available / static - 1 if static else None,
            "recorded_min_per_request_p95_ms": quantile([r["best_latency_ms"] for r in opportunities
                                                         if r["best_latency_ms"] is not None], .95),
            "meaning": "matched-recording envelope with independent static queues; excludes live transitions"}


def logged_yield(report, first, last):
    complete = [r for r in report["intervals"] if first <= r["start_s"] and r["end_s"] <= last]
    weight = sum(r["proposed"] for r in complete)
    return sum(r["proposed"] * r["reported_mean_length"] for r in complete) / weight if weight else None


def historical_forecasts(arms, histories, origins, observed, logged, rows):
    horizon = min(ceil(records[-1]["arrival"] - origins[key]) for key, records in histories.items())
    activity = {key: delivered_activity(records, origins[key], horizon) for key, records in histories.items()}
    completed = {key: sorted(records, key=lambda r: r["finish"]) for key, records in histories.items()}
    stamps = {key: [r["finish"] for r in records] for key, records in completed.items()}
    output = []
    for target in rows:
        width, edge = target["width_s"], target["start_s"]
        if target["offered"] < 20 or edge < width + 1:
            continue
        as_of = edge - 1
        short = min(width, 5)
        service, augmented = {}, {}
        for arm in arms:
            key = arm["epoch"]
            left = bisect_left(stamps[key], origins[key] + as_of - width)
            right = bisect_left(stamps[key], origins[key] + as_of)
            prior = endpoints(completed[key][left:right])
            if prior["offered"] < 10:
                continue
            prior["goodput"] = prior["joint"] / width
            tokens, active = activity[key]

            def rate(duration):
                busy = sum(active[as_of - duration:as_of])
                delivered = sum(tokens[as_of - duration:as_of])
                return delivered / busy if delivered and busy else None

            baseline, recent = rate(width), rate(short)
            multiplier = baseline / recent if baseline and recent else 1.0
            service[key] = shift_decode(prior, multiplier)
            observation = observed.get(key)
            if observation and observation["evidence"] == "TRACE_ANALYSIS" and as_of < len(observation["seconds"]):
                earlier = window(observation["seconds"], as_of - width, width)
                latest = window(observation["seconds"], as_of - short, short)
                if min(earlier["rounds"], latest["rounds"]) >= 20 and earlier["yield"] and latest["yield"]:
                    yield_multiplier = earlier["yield"] / latest["yield"]
                    augmented[key] = shift_decode(prior, sqrt(multiplier * yield_multiplier))
            elif key in logged and width >= 30:
                # The native log has a coarser reporting clock. Compare only
                # completed engine intervals available before this decision.
                earlier = logged_yield(logged[key], as_of - width, as_of)
                latest = logged_yield(logged[key], as_of - 20, as_of)
                if earlier and latest:
                    augmented[key] = shift_decode(prior, sqrt(multiplier * earlier / latest))
        old = rank(service) if len(service) == len(arms) else None
        new = rank(augmented) if len(augmented) == len(arms) else None
        winner = target["best_absolute_e2e"]
        estimate = {"start_s": edge, "width_s": width, "offered": target["offered"],
                    "realized_e2e_winner": winner, "service_rates": old, "service_with_yield": new}
        for label, selected in (("service", old), ("sd", new)):
            actual = target["arms"].get(selected, {})
            feasible = bool(selected and actual["decode"] >= .95 * target["offered"])
            estimate[f"{label}_decode_feasible"] = feasible
            estimate[f"{label}_e2e_regret_ms"] = (
                actual["e2e"] - target["arms"][winner]["e2e"]
                if feasible and actual.get("e2e") is not None and winner else None)
            estimate[f"{label}_joint_loss"] = (
                target["arms"][target["best_joint_goodput"]]["joint"] - actual["joint"] if selected else None)
        output.append(estimate)
    return output


def check_windows(rows, baseline):
    summaries = {}
    for width in WINDOWS:
        selected = [r for r in rows if r["width_s"] == width]
        qualified = [r for r in selected if r["offered"] >= 20]
        robust = []
        for r in qualified:
            reference = r["arms"][baseline]
            winner = r["best_absolute_e2e"]
            best = r["arms"].get(winner, {})
            # The test is paired at the same offered requests. A short window
            # with a noisy rank difference stays visible as an ordinal outcome.
            fields = ("e2e", "tpot", "tbt")
            protected = (winner and winner != baseline and all(best.get(k) is not None and
                         reference[k] is not None for k in fields) and best["e2e"] <= .90 * reference["e2e"] and
                         best["tpot"] <= 1.05 * reference["tpot"] and best["tbt"] <= 1.05 * reference["tbt"] and
                         best["decode"] >= reference["decode"] and best["joint"] >= reference["joint"])
            if protected:
                robust.append(r)
        summaries[width] = {"all_nonempty_windows": len(selected), "eligible_observation_windows": len(qualified),
                            "always_fixed_hits": sum(r["best_absolute_e2e"] == baseline for r in qualified),
                            "any_feasible": sum(bool(r["best_absolute_e2e"]) for r in qualified),
                            "protected_gain_windows": len(robust),
                            "raw_rank_spells": spells(qualified, "best_absolute_e2e"),
                            "protected_win_spells": spells(robust, "best_absolute_e2e")}
    return summaries


def transition_screen(arms, windows, persistence, incumbent, method):
    modes = {a["epoch"]: a["mode"] for a in arms}
    outcomes = {}
    for width, measures in persistence.items():
        cohorts = {r["start_s"]: r for r in windows if r["width_s"] == width}
        eligible = []
        for spell in measures["protected_win_spells"]:
            candidate, start, end = spell["winner"], spell["start_s"], spell["end_s"]
            source, destination = modes[incumbent], modes[candidate]
            if {source, destination} != {"dp", "pd"}:
                continue
            ingress = RESIDENT_CHARGES[method][source]
            egress = RESIDENT_CHARGES[method][destination]
            carried = cohorts[start]["arms"][incumbent]["carry"]["observed_last_completion_after_edge_s"]
            observed_return = cohorts.get(end, {}).get("arms", {}).get(candidate, {}).get("carry", {})
            # The prior admission-path charge includes its drain. Taking
            # the maximum avoids charging the same delay twice.
            cost = max(ingress, carried) + max(egress, observed_return.get("observed_last_completion_after_edge_s", 0))
            duration = spell["duration_s"]
            eligible.append(spell | {"prior_resident_charge_s": ingress + egress, "carry_screen_charge_s": cost,
                                     "remaining_after_charge_s": max(0, duration - cost),
                                     "remaining_after_charge_and_one_window_s": max(0, duration - cost - width - 1)})
        outcomes[width] = {"zero_cost_protected_spells": len(measures["protected_win_spells"]),
                           "dp_pd_cost_scenarios": eligible}
    return {"evidence": "OFFLINE_ORACLE", "durations_are_screening_only": True,
            "meaning": "Retrospective protected spells screened against prior resident charges and the observed static drain debt. New admissions and future queue state are not replayed.",
            "windows": outcomes}


def rank_stability(clean, observed):
    monitored = {(r["width_s"], r["start_s"]): r for r in observed}
    counts = {width: {"comparable": 0, "both_feasible": 0, "same_eligible_e2e_leader": 0} for width in WINDOWS}
    for row in clean:
        width = row["width_s"]
        other = monitored.get((width, row["start_s"]))
        if not other or row["offered"] < 20:
            continue
        if other["offered"] != row["offered"]:
            raise ValueError("Native repeat changed the offered requests in a matched window")
        result = counts[width]
        result["comparable"] += 1
        a, b = row["best_absolute_e2e"], other["best_absolute_e2e"]
        if a and b:
            result["both_feasible"] += 1
            result["same_eligible_e2e_leader"] += int(a == b)
    return counts


def natural_load_diagnosis(arms, histories, origins, temporal, observations):
    if len(arms) != 2 or {a["mode"] for a in arms} != {"pd", "dp"}:
        return None
    mode = {a["mode"]: a["epoch"] for a in arms}
    agg, pd = mode["dp"], mode["pd"]
    paired = [(p, a) for p, a in zip(histories[pd], histories[agg], strict=True) if success(p) and success(a)]
    tail = sorted(paired, key=lambda pair: pair[0]["finish"] - pair[0]["arrival"])
    tail = tail[-ceil(.05 * len(tail)):] if tail else []
    if not tail:
        return None
    critical_path = {"paired_requests_in_pd_e2e_upper_5pct": len(tail),
                     "median_paired_pd_minus_dp_ttft_ms": median(p["arrival_ttft_ms"] - a["arrival_ttft_ms"]
                                                               for p, a in tail),
                     "median_paired_pd_minus_dp_post_first_ms": 1000 * median(
                         (p["finish"] - p["first_token"]) - (a["finish"] - a["first_token"]) for p, a in tail)}
    observed = observations.get(agg, {})
    if observed.get("evidence") != "TRACE_ANALYSIS":
        return {"paired_critical_path": critical_path, "correlations": []}

    def pearson(a, b):
        try:
            return correlation(a, b)
        except StatisticsError:
            return None

    stamps = [r["arrival"] - origins[agg] for r in histories[agg]]
    comparisons, minute_samples = [], []
    for width in (30, 60, 120, 300):
        samples = []
        for row in temporal:
            if row["width_s"] != width or row["offered"] < 20:
                continue
            start = row["start_s"]
            yield_rate = window(observed["seconds"], start, width)["yield"]
            a, p = row["arms"][agg], row["arms"][pd]
            if any(value is None for value in (yield_rate, p["e2e"], a["e2e"], p["ttft"], a["ttft"])):
                continue
            records = histories[agg][bisect_left(stamps, start):bisect_left(stamps, start + width)]
            samples.append((yield_rate, sum(r["input"] for r in records) / width,
                            p["e2e"] - a["e2e"], p["ttft"] - a["ttft"]))
            if width == 60:
                minute_samples.append([start, *samples[-1]])
        if len(samples) >= 3:
            yields, input_work, e2e_gap, ttft_gap = zip(*samples, strict=True)
            comparisons.append({"width_s": width, "windows": len(samples),
                                "yield_vs_e2e_gap": pearson(yields, e2e_gap),
                                "offered_input_tokens_per_s_vs_e2e_gap": pearson(input_work, e2e_gap),
                                "yield_vs_offered_input_tokens_per_s": pearson(yields, input_work),
                                "ttft_gap_vs_e2e_gap": pearson(ttft_gap, e2e_gap)})
    return {"paired_critical_path": critical_path, "correlations": comparisons,
            "minute_columns": ["start_s", "round_yield", "offered_input_tps", "pd_minus_dp_e2e_p95_ms",
                               "pd_minus_dp_ttft_p95_ms"], "minute_samples": minute_samples}


def compare(args):
    online, _ = scan(args.root)
    arms = choose_group(comparable_groups(online), args.case, args.series, args.method)
    names = {a["epoch"]: placement(a) for a in arms}
    incumbent, = [key for key in names if key.startswith(args.reference)]
    origins, histories = {}, {}
    for arm in arms:
        origins[arm["epoch"]], histories[arm["epoch"]] = ledger(args.root, arm)
    temporal = arrival_windows(args.root, arms)
    observations = {record["epoch"]: record["profile"] for record in read(args.observations)
                    if record["case"] == args.case} if args.observations else {}
    observed_arms = [a for a in online if a["epoch"] in names and a["name"] == args.case + "_observer"]
    qualified = len(observed_arms) == len(arms) and all(
        observations.get(key, {}).get("evidence") == "TRACE_ANALYSIS" for key in names)
    reference_windows = None
    if qualified:
        sample_origins, sample_histories = {}, {}
        for arm in observed_arms:
            sample_origins[arm["epoch"]], sample_histories[arm["epoch"]] = ledger(args.root, arm)
        reference_windows = arrival_windows(args.root, observed_arms)
        forecasts = historical_forecasts(observed_arms, sample_histories, sample_origins, observations, {}, reference_windows)
    else:
        logged = {a["epoch"]: native_intervals(args.root, a, ZoneInfo("Asia/Seoul")) for a in arms}
        forecasts = historical_forecasts(arms, histories, origins, {}, logged, temporal)
    strongest = endpoint_choice(arms)
    best_static = strongest["absolute_e2e"] or strongest["joint_goodput"]
    results = {}
    for w in WINDOWS:
        checked = [r for r in forecasts if r["width_s"] == w and r["realized_e2e_winner"] and r["service_rates"]]
        common = [r for r in checked if r["service_with_yield"]]
        common_regrets = [r for r in common if r["sd_e2e_regret_ms"] is not None and
                          r["service_e2e_regret_ms"] is not None]
        results[w] = {"service_coverage": len(checked), "shared_coverage": len(common),
                      "always_fixed_hits": sum(r["realized_e2e_winner"] == incumbent for r in checked),
                      "best_static_hits": sum(r["realized_e2e_winner"] == best_static for r in checked),
                      "service_hits": sum(r["realized_e2e_winner"] == r["service_rates"] for r in checked),
                      "service_on_shared": sum(r["realized_e2e_winner"] == r["service_rates"] for r in common),
                      "sd_on_shared": sum(r["realized_e2e_winner"] == r["service_with_yield"] for r in common),
                      "service_feasible_on_shared": sum(r["service_decode_feasible"] for r in common),
                      "sd_feasible_on_shared": sum(r["sd_decode_feasible"] for r in common),
                      "paired_regret_coverage": len(common_regrets),
                      "paired_mean_service_regret_ms": fmean(r["service_e2e_regret_ms"] for r in common_regrets)
                      if common_regrets else None,
                      "paired_mean_sd_regret_ms": fmean(r["sd_e2e_regret_ms"] for r in common_regrets)
                      if common_regrets else None}
    persistence = check_windows(temporal, incumbent)
    best_persistence = check_windows(temporal, best_static)
    write(args.out, {"evidence": "TRACE_ANALYSIS", "case": args.case, "qps": arms[0]["qps"], "reference_epoch": incumbent,
                     "architectures": names, "windows": temporal, "persistence": persistence,
                     "best_static_reference": best_static, "persistence_vs_best_static": best_persistence,
                     "guarded_repeat_stability": rank_stability(temporal, reference_windows) if qualified else None,
                     "guarded_repeat_persistence_vs_best_static": check_windows(reference_windows, best_static)
                     if qualified else None,
                     "transition_screen": transition_screen(arms, temporal, persistence, incumbent, args.method),
                     "transition_screen_vs_best_static": transition_screen(arms, temporal, best_persistence, best_static,
                                                                         args.method),
                     "natural_load_diagnosis": natural_load_diagnosis(arms, histories, origins, temporal, observations),
                     "recorded_envelope": future_envelope(histories, incumbent),
                     "strongest_tested_static": strongest,
                     "recorded_envelope_vs_goodput_leader": future_envelope(histories, strongest["joint_goodput"]),
                     "history_control": "trailing mirrored static history through one second before the decision; service model uses delivered token rate per active decoder; additional signal uses the observed round yield",
                     "forecast_ledger": "guarded instrumented replays on both arms" if qualified else "clean replays with completed native report intervals",
                     "forecasts": forecasts, "forecast_results": results})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--case", required=True)
    cli.add_argument("--method", choices=("dflash", "eagle3"), default="dflash")
    cli.add_argument("--series", nargs="+", required=True)
    cli.add_argument("--reference", required=True)
    cli.add_argument("--observations", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    compare(cli.parse_args())


if __name__ == "__main__":
    main()
