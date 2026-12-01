"""Analyze fixed-width retirement ledgers and aligned continuous serving traces."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from math import ceil, floor
from pathlib import Path
import re
from statistics import fmean, median, pstdev

from .analyze import TAILS, clean, observer_guard, read
from ..disaggregated_hybrid_inference_discovery.analyze import quantile
from ..pd_sd_composability_discovery.analyze import all_slo, decode_pass, rows, success


WINDOWS = (1, 5, 10, 30, 60)
FIELDS = ("yield", "acceptance", "commit_tps", "active_decode", "scheduler_active", "large_pure_share",
          "draft_ms", "verify_target_ms", "inter_commit_ms")
NATIVE_SPEC_LOG = re.compile(
    r"(\d\d-\d\d \d\d:\d\d:\d\d) .*SpecDecoding metrics: Mean acceptance length: ([\d.]+), "
    r"Accepted throughput: [\d.]+ tokens/s, Drafted throughput: ([\d.]+) tokens/s, "
    r"Accepted: (\d+) tokens, Drafted: (\d+) tokens"
)


def distribution(values):
    data = list(values)
    return {"n": len(data), "mean": fmean(data) if data else None, "std": pstdev(data) if data else None,
            **{f"p{k}": quantile(data, k / 100) if data else None for k in (5, 25, 50, 75, 95)}}


def endpoints(records):
    valid = [r for r in records if success(r)]
    s = len(records)
    stalls = [t for r in valid for t in r["itl_ms"] if t > 0]
    gen = [(r["token_times"][-1] - r["token_times"][0]) * 1000 for r in valid if len(r["token_times"]) > 1]
    return {"offered": s, "completed": len(valid), "decode": sum(decode_pass(r) for r in records),
            "joint": sum(all_slo(r) for r in records), "ttft": quantile([r["arrival_ttft_ms"] for r in valid], .95),
            "tpot": quantile([r["tpot_ms"] for r in valid if len(r["tokens"]) > 1], .95), "tbt": quantile(stalls, .99),
            "max_stall": max(stalls, default=None),
            "e2e": quantile([(r["finish"] - r["arrival"]) * 1000 for r in valid], .95),
            "generation": median(gen) if gen else 0}


def ledger(root, arm):
    path = root / arm["ledger"]
    settings = read(path.with_name("run.json"))
    return settings["start"], sorted(rows(path), key=lambda r: r["arrival"])


def delivered_activity(data, origin, count):
    delivery, live = [0] * count, [0.0] * count
    for r in data:
        for stamp in r["token_times"]:
            second = floor(stamp - origin)
            if 0 <= second < count:
                delivery[second] += 1
        if r["token_times"]:
            first, last = r["token_times"][0] - origin, r["finish"] - origin
            for i in range(max(0, floor(first)), min(count, ceil(last))):
                live[i] += max(0, min(last, i + 1) - max(first, i))
    return delivery, live


def profile(root, arm, monitored, capture, clean_check=None):
    t0, data = ledger(root, monitored)
    end = max(r["finish"] for r in data)
    origin = round(t0 * 1e9)
    bins = [Counter() for _ in range(ceil(end - t0) + 1)]
    checks = Counter()
    opportunities = [0] * arm["width"]
    acceptances = [0] * arm["width"]
    full_hist, all_hist, end_hist, per_request = Counter(), Counter(), Counter(), []
    special_histograms = defaultdict(Counter)
    inter_commit_gaps = []
    native_request = {r["study_request_index"]: r for r in data}
    covered_requests = set()

    def bucket(ns):
        index = floor((ns - origin) / 1e9)
        if index < 0 or index >= len(bins):
            checks["outside_clock"] += 1
            return Counter()
        return bins[index]

    for role, workers in read(capture).items():
        worker = workers[0]
        counter = worker["geometry"]
        checks["pending"] += counter["pending"]
        for ts, _, prompt, total, active in counter["steps"]:
            b = bucket(ts)
            b["prefill"] += prompt
            b["large_pure"] += prompt if prompt == total and prompt > 128 else 0
            if role.startswith(("D", "R")):
                b["scheduler_active"] += active
                b["schedule_steps"] += 1
        if not role.startswith(("D", "R")):
            continue
        checks["scope_truncated"] += worker["truncated"]
        for event in worker["events"]:
            if event["phase"] == "target" and event.get("padded_queries", 0) > event["queries"]:
                checks["sampled_graph_extra_rows"] += event["padded_queries"] - event["queries"]
            if event["phase"] == "draft" and event["verifier_draft_rows"]:
                name = "draft"
            elif event["phase"] == "target" and event["verifier_draft_rows"]:
                name = "verify_target"
            else:
                continue
            b = bucket(max(event["return_ns"], event["start_ns"] + round(1e6 * event["cuda_ms"])))
            b[f"{name}_cuda_ms"] += event["cuda_ms"]
            b[f"{name}_samples"] += 1
        for req, events in counter["tokens"].items():
            if "pd-study-" not in req:
                continue
            idx = int(req.split("pd-study-", 1)[1].split(":", 1)[0])
            if idx in covered_requests:
                raise ValueError(f"Duplicate worker ownership for {req}")
            covered_requests.add(idx)
            emitted_count = sum(e[1] for e in events)
            client = native_request[idx]
            if emitted_count != len(client["tokens"]):
                reason = events[-1][5]
                key = "natural_stop_filter" if arm["natural"] and reason == 0 and emitted_count == len(client["tokens"]) + 1 else "output_mismatch"
                checks[key] += 1
            request_commits = []
            request_full = []
            previous_ns = None
            for ts, emitted, valid, padding, accepted, reason, token, stop in events:
                b = bucket(ts)
                b["committed"] += emitted
                if previous_ns is not None:
                    gap_ms = (ts - previous_ns) / 1e6
                    inter_commit_gaps.append(gap_ms)
                    b["inter_commit_ms"] += gap_ms
                    b["inter_commit_gaps"] += 1
                previous_ns = ts
                if padding:
                    checks["padded_steps"] += 1
                    checks["padding_slots"] += padding
                    special_histograms["padded"][emitted] += 1
                if valid <= 0:
                    checks["nonverification_commits"] += 1
                    continue
                if not 0 <= accepted <= valid <= arm["width"]:
                    checks["invalid_round_accounting"] += 1
                    continue
                checks["verification_rounds"] += 1
                b.update(verify_rounds=1, verified=emitted, accepted=accepted, proposed=valid)
                request_commits.append(emitted)
                all_hist[emitted] += 1
                if reason >= 0:
                    terminal = "eos" if reason == 0 and token in {151643, 151645} else f"finish_reason_{reason}"
                    end_hist[terminal] += 1
                    special_histograms[terminal][emitted] += 1
                    if emitted < accepted + 1:
                        end_hist["truncated_output"] += 1
                        special_histograms["truncated_output"][emitted] += 1
                if valid != arm["width"]:
                    checks["short_proposal_rounds"] += 1
                    special_histograms["short_proposal"][emitted] += 1
                if reason < 0 and not padding and valid == arm["width"]:
                    request_full.append(emitted)
                    full_hist[emitted] += 1
                    for i in range(min(valid, accepted + 1)):
                        opportunities[i] += 1
                        acceptances[i] += int(i < accepted)
            if request_commits:
                per_request.append({"request_index": idx, "id": client["id"], "mean": fmean(request_commits),
                                    "within_request_std": pstdev(request_commits), "rounds": len(request_commits),
                                    "full_rounds": len(request_full), "full_mean": fmean(request_full) if request_full else None,
                                    "commit_distribution": distribution(request_commits),
                                    "commit_histogram": dict(Counter(request_commits))})

    _, active = delivered_activity(data, t0, len(bins))
    for i, busy in enumerate(active):
        bins[i]["live_seconds"] = busy
    checks["missing_successful_requests"] = sum(success(r) and r["study_request_index"] not in covered_requests for r in data)
    shifts = {key: abs(monitored[key][tail] / arm[key][tail] - 1) for key, tail in TAILS.items()
              if monitored[key][tail] is not None and arm[key][tail]}
    shifts["wall_s"] = abs(monitored["wall_s"] / arm["wall_s"] - 1)
    first_guard = shifts.copy()
    clean_delta = {}
    guard_reference = "initial_clean"
    if clean_check:
        fields = ("trace_sha256", "qps", "device_uuids", "model", "runtime", "width", "caps", "n",
                  "runtime_speculation", "target_blocks", "pack", "apc", "natural")
        if any(arm[k] != clean_check[k] for k in fields):
            raise ValueError("Independent clean replay changed the observation contract")
        clean_delta = {key: abs(clean_check[key][tail] / arm[key][tail] - 1) for key, tail in TAILS.items()
                       if clean_check[key][tail] is not None and arm[key][tail]}
        clean_delta["wall_s"] = abs(clean_check["wall_s"] / arm["wall_s"] - 1)
        if max(clean_delta.values()) <= .05 and clean_check["completed"] == arm["completed"] == arm["n"]:
            shifts, _ = observer_guard(arm, monitored, clean_check)
            guard_reference = "stable_bracketing_clean_runs"
    invalid = any(checks[k] for k in ("outside_clock", "pending", "output_mismatch", "invalid_round_accounting",
                                       "missing_successful_requests", "scope_truncated"))
    evidence = "TRACE_ANALYSIS" if (not invalid and max(shifts.values()) <= .05 and monitored["completed"] == arm["completed"]) else "DIAGNOSTIC"
    return {"evidence": evidence, "histogram_evidence": "DIAGNOSTIC" if invalid else "CORRECTNESS_ONLY",
            "guard": shifts, "guard_reference": guard_reference, "first_clean_guard": first_guard,
            "separate_clean_delta": clean_delta,
            "counts": dict(checks), "all_round_histogram": dict(all_hist),
            "ordinary_full_round_histogram": dict(full_hist), "terminal_rounds": dict(end_hist),
            "special_round_histograms": special_histograms,
            "conditional_acceptance": [{"position": i + 1, "eligible_prefix": n, "accepted": hits,
                                        "fraction": hits / n if n else None}
                                       for i, (n, hits) in enumerate(zip(opportunities, acceptances, strict=True))],
            "request_mean": distribution(r["mean"] for r in per_request),
            "request_within_std": distribution(r["within_request_std"] for r in per_request), "by_request": per_request,
            "engine_inter_commit_ms": {f"p{p}": quantile(inter_commit_gaps, p / 100) for p in (50, 95, 99, 100)},
            "offered_horizon_s": ceil(data[-1]["arrival"] - t0),
            "seconds": [dict(b) for b in bins], "raw": str(capture.relative_to(root))}


def window(bins, start, width):
    counter = Counter()
    for values in bins[start:start + width]:
        counter.update(values)

    def ratio(n, d):
        return counter[n] / counter[d] if counter[d] else None

    return {"start_s": start, "rounds": counter["verify_rounds"], "yield": ratio("verified", "verify_rounds"),
            "acceptance": ratio("accepted", "proposed"), "commit_tps": counter["committed"] / width,
            "active_decode": counter["live_seconds"] / width, "scheduler_active": ratio("scheduler_active", "schedule_steps"),
            "large_pure_share": ratio("large_pure", "prefill"), "draft_ms": ratio("draft_cuda_ms", "draft_samples"),
            "verify_target_ms": ratio("verify_target_cuda_ms", "verify_target_samples"),
            "inter_commit_ms": ratio("inter_commit_ms", "inter_commit_gaps"),
            "draft_samples": counter["draft_samples"], "verify_samples": counter["verify_target_samples"]}


def variability(records, width):
    output = {}
    for field in FIELDS:
        values = [p[field] for p in records if p[field] is not None]
        adjacent = [(a[field], b[field]) for a, b in zip(records, records[1:]) if a[field] is not None and b[field] is not None]
        corr = None
        if len(adjacent) > 2:
            left, right = zip(*adjacent)
            scale = pstdev(left) * pstdev(right)
            if scale:
                x, y = fmean(left), fmean(right)
                corr = fmean((a - x) * (b - y) for a, b in adjacent) / scale
        output[field] = distribution(values) | {"variance": pstdev(values) ** 2 if values else None, "lag1_acf": corr}
    center = output["yield"]["p50"]
    if center:
        runs = []
        for record in records:
            value = record["yield"]
            label = "neutral" if value is None else "high" if value >= 1.1 * center else "low" if value <= .9 * center else "neutral"
            if runs and runs[-1]["label"] == label:
                runs[-1]["duration_s"] += width
            else:
                runs.append({"label": label, "start_s": record["start_s"], "duration_s": width})
        output["yield_excursions"] = [r for r in runs if r["label"] != "neutral"]
    return output


def placement(arm):
    if arm["mode"] == "hybrid":
        return f"hybrid-{arm['hybrid_pd_pct']}"
    if arm["mode"] == "dp":
        suffix = "-c256" if arm["series"] in {"fixed-long-c256", "fixed-scale-c256"} else ""
        return f"dp{arm['gpus']}{suffix}"
    return f"{sum(x.startswith('P') for x in arm['caps'])}p{sum(x.startswith('D') for x in arm['caps'])}d"


def rank(outcomes, first="e2e"):
    eligible = {key: r for key, r in outcomes.items() if r["offered"] and r["e2e"] is not None and r["decode"] / r["offered"] >= .95}
    if not eligible:
        return None
    return min(eligible, key=lambda key: (-eligible[key]["goodput"] if first == "goodput" else 0, eligible[key]["e2e"]))


def protected_advantage(proposed, reference):
    fields = ("e2e", "tpot", "tbt")
    if any(proposed[field] is None or reference[field] is None for field in fields):
        return False
    return (proposed["e2e"] <= .90 * reference["e2e"] and proposed["tpot"] <= 1.05 * reference["tpot"]
            and proposed["tbt"] <= 1.05 * reference["tbt"] and proposed["decode"] >= reference["decode"]
            and proposed["joint"] >= reference["joint"])


def shift_decode(costs, multiplier):
    if costs["e2e"] is None:
        return costs
    e2e = max(0, costs["e2e"] + costs["generation"] * (max(.5, min(2, multiplier)) - 1))
    return costs | {"e2e": e2e}


def rank_spans(records, field, width):
    spans = []
    for record in records:
        value = record[field]
        if spans and spans[-1]["value"] == value:
            spans[-1]["duration_s"] += width
        else:
            spans.append({"value": value, "start_s": record["start_s"], "duration_s": width})
    return [record for record in spans if record["value"] is not None]


def native_intervals(root, arm, timezone):
    """Read the ordinary periodic speculator logs from an uninstrumented run."""
    run_path = root / arm["ledger"]
    settings = read(run_path.with_name("run.json"))
    origin = settings["start"] + settings["clock_epoch_minus_mono"]
    year = datetime.fromtimestamp(origin, timezone).year
    duration = settings["finish"] - settings["start"]
    intervals, blocks = [], defaultdict(list)
    for path in sorted(run_path.parent.parent.glob("*.log")):
        if not re.fullmatch(r"[DR]\d+", path.stem):
            continue
        with path.open(errors="replace") as stream:
            for line in stream:
                match = NATIVE_SPEC_LOG.search(line)
                if match is None:
                    continue
                timestamp, mean_length, speed, accepted, proposed = match.groups()
                proposed, speed = int(proposed), float(speed)
                if proposed <= 0 or speed <= 0:
                    continue
                wall_stamp = datetime.strptime(f"{year}-{timestamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone)
                end = wall_stamp.timestamp() - origin
                interval = proposed / speed
                start = end - interval
                if start < 0 or end > duration:
                    continue
                item = {"worker": path.stem, "start_s": start, "end_s": end, "interval_s": interval,
                        "proposed": proposed, "accepted": int(accepted), "reported_mean_length": float(mean_length)}
                intervals.append(item)
                # Log timestamps resolve to whole seconds. Leave a one-second
                # margin on either side so a report cannot straddle a regime.
                block = floor(end / 30) * 30
                if start >= block + 1 and end <= block + 29:
                    blocks[block].append(item)
    aggregate = []
    for start, reports in sorted(blocks.items()):
        proposals = sum(item["proposed"] for item in reports)
        accepted = sum(item["accepted"] for item in reports)
        weighted = sum(item["reported_mean_length"] * item["proposed"] for item in reports) / proposals
        aggregate.append({"start_s": start, "width_s": 30, "reports": len(reports), "accepted": accepted,
                          "proposed": proposals, "acceptance": accepted / proposals, "mean_length": weighted,
                          "worker_seconds": sum(item["interval_s"] for item in reports),
                          "workers": sorted({item["worker"] for item in reports})})
    return {"epoch": arm["epoch"], "case": arm["name"], "method": arm["decoder"], "width": arm["width"],
            "architecture": placement(arm), "duration_s": duration, "intervals": intervals, "blocks30": aggregate,
            "evidence": "TRACE_ANALYSIS" if intervals else "NOT_RUN"}


def aligned(root, arms, telemetry):
    inputs = {placement(arm): (arm, *ledger(root, arm)) for arm in arms}
    if len(inputs) < 2:
        return None
    if len({tuple(arm["device_uuids"]) for arm in arms}) != 1:
        raise ValueError("Static architectures require the same physical GPU group")
    timestamps = []
    for _, t0, data in inputs.values():
        timestamps.append([(r["id"], round(r["arrival"] - t0, 5), r["input"], r["expected_output"]) for r in data])
    if any(sample != timestamps[0] for sample in timestamps[1:]):
        raise ValueError("Static architecture traces do not have the same arrival/program")
    horizon = ceil(timestamps[0][-1][1])
    reference = "1p1d" if arms[0]["gpus"] == 2 else "2p2d"
    activity = {name: delivered_activity(data, t0, horizon) for name, (_arm, t0, data) in inputs.items()}
    out = {}
    for width in WINDOWS:
        records = []
        for t in range(0, horizon - width + 1, width):
            costs, prior, upcoming, latest = {}, {}, {}, {}
            for name, (arm, t0, data) in inputs.items():
                delivery, live = activity[name]
                offered = [r for r in data if t <= r["arrival"] - t0 < t + width]
                finished = [r for r in data if t <= r["finish"] - t0 < t + width]
                costs[name] = endpoints(offered) | {"goodput": sum(all_slo(r) for r in finished) / width,
                    "output_tps": sum(delivery[t:t + width]) / width, "active_decode": sum(live[t:t + width]) / width}
                if t >= width:
                    history = [r for r in data if t - width <= r["finish"] - t0 < t]
                    prior[name] = endpoints(history) | {"goodput": sum(all_slo(r) for r in history) / width}
                    short = min(width, 5)
                    total_old, total_now = sum(delivery[t - width:t]), sum(delivery[t - short:t])
                    live_old, live_now = sum(live[t - width:t]), sum(live[t - short:t])
                    if total_old and total_now and live_old and live_now:
                        prior[name] = shift_decode(prior[name], (total_old * live_now) / (total_now * live_old))
                    sample = telemetry.get((arm["epoch"], arm["name"]))
                    if t >= width + 1 and sample and sample["evidence"] == "TRACE_ANALYSIS":
                        # A full reporting second elapses before a sampled GPU
                        # measurement can influence any architecture decision.
                        upcoming[name] = window(sample["seconds"], t - 1 - width, width)
                        latest[name] = window(sample["seconds"], t - 1 - short, short)
            winner = rank(costs) if min(p["offered"] for p in costs.values()) >= 20 else None
            matched_arms = {k: p for k, p in costs.items() if k in {"dp2", "1p1d"}}
            matched_winner = rank(matched_arms) if winner and len(matched_arms) == 2 else None
            protected = winner and winner != reference and reference in costs and protected_advantage(costs[winner], costs[reference])
            protected_pair = None
            if matched_winner:
                incumbent = "1p1d" if matched_winner == "dp2" else "dp2"
                if protected_advantage(costs[matched_winner], costs[incumbent]):
                    protected_pair = matched_winner
            # These choices consume only past completions and past engine events
            # in the static arms. Neither choice is used to produce the ledgers.
            matched_prior = {k: p for k, p in prior.items() if k in matched_arms}
            ordinary = rank(matched_prior) if matched_prior else None
            augmented = None
            if matched_prior and len(latest) == len(matched_prior):
                adjusted = {}
                for k, p in matched_prior.items():
                    new, old = latest[k], upcoming[k]
                    if new["rounds"] < 20 or not all(new[f] and old[f] for f in ("yield", "draft_ms", "verify_target_ms")):
                        break
                    multiplier = (new["draft_ms"] + new["verify_target_ms"]) * old["yield"] / (
                        (old["draft_ms"] + old["verify_target_ms"]) * new["yield"])
                    adjusted[k] = shift_decode(p, multiplier)
                if len(adjusted) == len(matched_prior):
                    augmented = rank(adjusted)
            records.append({"start_s": t, "costs": costs, "e2e_rank": winner,
                            "monitored_pair_e2e_rank": matched_winner,
                            "goodput_rank": rank(costs, "goodput") if winner else None, "protected_gain_vs_pd": protected,
                            "protected_pair_winner": protected_pair,
                            "causal_service_rank": ordinary, "causal_sd_rank": augmented})
        comparisons = [r for r in records if r["monitored_pair_e2e_rank"] and r["causal_service_rank"] and r["causal_sd_rank"]]
        out[width] = {"windows": records, "forecast_common_windows": len(comparisons),
                      "rank_spans": rank_spans(records, "e2e_rank", width),
                      "relative_protection_spans": [span for span in rank_spans(records, "protected_gain_vs_pd", width)
                                                    if span["value"]],
                      "protected_pair_spans": rank_spans(records, "protected_pair_winner", width),
                      "fixed_dp_hits": sum(r["monitored_pair_e2e_rank"] == "dp2" for r in comparisons),
                      "service_hits": sum(r["causal_service_rank"] == r["monitored_pair_e2e_rank"] for r in comparisons),
                      "sd_hits": sum(r["causal_sd_rank"] == r["monitored_pair_e2e_rank"] for r in comparisons)}
    return out


def measure(root, summary):
    index = {(r["epoch"], r["name"]): r for r in summary["online"]}
    telemetry, grouped = {}, defaultdict(list)
    context = root / "environment.json"
    zone = datetime.now().astimezone().tzinfo
    if context.is_file():
        zone = datetime.fromisoformat(read(context)["collection_kst"]).tzinfo
    native_reports = []
    for arm in clean(summary["online"]):
        if not arm["series"].startswith(("fixed-long", "fixed-data", "fixed-scale", "fixed-counterbalanced")):
            continue
        spec = arm["runtime_speculation"]
        if not spec or any(r["configured_speculative_tokens"] != arm["width"] or r["dynamic_verification"]
                           or r["adaptive_verification"] for r in spec.values()):
            raise ValueError(f"The observed role settings violate fixed K: {arm['epoch']}")
        case = arm["name"]
        key = arm["epoch"], case
        if arm["series"] != "fixed-data":
            grouped[(arm["decoder"], case, arm["gpus"], arm["trace_sha256"], arm["qps"])].append(arm)
        if arm["series"].startswith(("fixed-scale", "fixed-counterbalanced")):
            native_reports.append(native_intervals(root, arm, zone))
        capture = root / arm["epoch"] / "result" / f"{case}-observer.json"
        if key[0].startswith(("fixed-data", "fixed-long")) and capture.is_file():
            clean_check = index.get((key[0].replace("fixed-long", "fixed-check", 1), case)) if case == "natural" else None
            record = profile(root, arm, index[(key[0], case + "_observer")], capture,
                             clean_check if clean_check and clean_check["finished"] and clean_check is not arm else None)
            bins = record["seconds"][:record["offered_horizon_s"]]
            record["series"] = {width: {"rolling": [window(bins, idx, width) for idx in range(len(bins) - width + 1)],
                                         "nonoverlap_summary": variability([window(bins, idx, width)
                                             for idx in range(0, len(bins) - width + 1, width)], width)} for width in WINDOWS}
            telemetry[key] = record | {"epoch": key[0], "case": case, "architecture": placement(arm),
                                       "method": arm["decoder"], "width": arm["width"], "qps": arm["qps"]}
    comparisons = []
    for (method, case, gpus, sha, qps), arms in grouped.items():
        result = aligned(root, arms, telemetry)
        if result:
            comparisons.append({"method": method, "case": case, "gpus": gpus, "qps": qps, "trace_sha256": sha,
                                "requests": arms[0]["n"], "evidence": "TRACE_ANALYSIS", "windows": result})
    return {"profiles": list(telemetry.values()), "comparisons": comparisons, "native_reports": native_reports}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "summary", "out"):
        cli.add_argument("--" + option, type=Path, required=True)
    args = cli.parse_args()
    args.out.write_text(json.dumps(measure(args.root, read(args.summary)), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
