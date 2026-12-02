"""Join decode retirements to subsequent prompt service and compare matched placements."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, pstdev

from ..disaggregated_hybrid_inference_discovery.analyze import quantile, rows, summary
from ..pd_sd_composability_discovery.analyze import REQUEST, all_slo, success
from .analyze import load, phase_intervals
from .campaign import WIDTH


LARGE_ROWS = 4096
POST_LIMIT_NS = 100_000_000
WINDOW_NS = 10_000_000_000
RATE_TOLERANCE = .05


def ready_rows(iteration):
    return iteration["running_prompt_rows"] + iteration["waiting_prompt_rows"]


def step_rate(step):
    return step["prefill"] * 1e9 / (step["retire_ns"] - step["schedule_ns"])


def decode_ledger(capture, clients):
    ledger = {}
    for rid, events in capture["tokens"].items():
        match = REQUEST.match(rid)
        if match and (client := clients.get(int(match[1]))) and success(client) and events:
            ledger[rid] = events
    return ledger


def live_spells(ledger):
    """Compute worker-local live unions from first to terminal token retirement."""
    started, finished = defaultdict(list), defaultdict(list)
    for rid, events in ledger.items():
        if events[-1][5] >= 0 and events[0][0] < events[-1][0]:
            started[events[0][0]].append(rid)
            finished[events[-1][0]].append(rid)
    active = set()
    spells = []
    for at in sorted(started.keys() | finished.keys()):
        begin, end = started.get(at, []), finished.get(at, [])
        if not active and begin:
            start = at
            peak = 0
            terminal_times = []
            initial_cohort_sd = None
        active.difference_update(end)
        active.update(begin)
        if initial_cohort_sd is None and len(active) >= 2:
            completion_offsets_ms = [(ledger[rid][-1][0] - at) / 1e6 for rid in active]
            initial_cohort_sd = pstdev(completion_offsets_ms)
        terminal_times.extend([at] * len(end))
        peak = max(peak, len(active))
        if end and not active:
            spells.append({"from_ns": start, "to_ns": at, "finished": len(terminal_times),
                           "peak_active": peak,
                           "completion_spread_ms": (at - terminal_times[0]) / 1e6,
                           "first_overlapping_cohort_completion_sd_ms": initial_cohort_sd,
                           "final_completion_gap_ms": (at - terminal_times[-2]) / 1e6
                           if len(terminal_times) >= 2 else None})
    return spells


def transitions(steps, capture, ledger):
    """Find final and nonfinal retirements with other ready prompt work on that worker."""
    terminal = defaultdict(set)
    for rid, events in ledger.items():
        if events[-1][5] >= 0:
            terminal[events[-1][0]].add(rid)
    schedule = [r["schedule_ns"] for r in steps]
    result = []
    for step in steps:
        released = terminal.get(step["retire_ns"])
        keys = step["decoder_keys"]
        active = step["active_decode"]
        if (not released or not keys or not step["cap_bound"] or active != step["decode_with_output"]
                or ready_rows(step) - step["prefill"] < LARGE_ROWS):
            continue
        live_decoders = {capture["decoder_ids"][key] for key in keys}
        finishing = live_decoders & released
        if not finishing:
            continue
        post_index = bisect_left(schedule, step["retire_ns"])
        after = steps[post_index] if post_index < len(steps) else None
        if not after or after["schedule_ns"] - step["retire_ns"] > POST_LIMIT_NS:
            continue
        head = capture["prefill_ids"][step["prefill_key"]] if step["prefill_key"] is not None else None
        head_visible = head in ledger and ledger[head][0][0] > after["schedule_ns"]
        remaining = active - len(finishing)
        released_by_last = remaining == 0 and after["active_decode"] == 0
        result.append({"retired_ns": step["retire_ns"], "before_active": active,
                       "finished": sorted(finishing), "after_active": after["active_decode"],
                       "last_released": released_by_last, "after_other_decode": remaining > 0 and after["active_decode"] > 0,
                       "ready_after_previous_rows": ready_rows(step) - step["prefill"],
                       "ready_at_next_rows": ready_rows(after), "following_gap_ms":
                       (after["schedule_ns"] - step["retire_ns"]) / 1e6,
                       "before_prompt_rows": step["prefill"], "after_prompt_rows": after["prefill"],
                       "before_prompt_rows_s": step_rate(step), "after_prompt_rows_s": step_rate(after),
                       "next_large_pure": not after["decode"] and after["prefill"] >= LARGE_ROWS,
                       "head_pending": head_visible,
                       "only_ready_prefill": head_visible and step["running_prefill"] + step["waiting_prefill"] == 1
                       and after["running_prefill"] + after["waiting_prefill"] == 1,
                       "other_head_first_commit_ms": (ledger[head][0][0] - step["retire_ns"]) / 1e6
                       if head_visible else None})
    return result


def summarize_transitions(cases):
    return {"retirements": len(cases), "large_pure_next": sum(r["next_large_pure"] for r in cases),
            "head_still_pending": sum(r["head_pending"] for r in cases),
            "only_one_ready_head_and_large_pure_next": sum(
                r["only_ready_prefill"] and r["next_large_pure"] for r in cases),
            "next_schedule_ms": summary(r["following_gap_ms"] for r in cases),
            "other_head_first_commit_ms": summary(r["other_head_first_commit_ms"]
                                                   for r in cases if r["other_head_first_commit_ms"] is not None),
            "before_rows": summary(r["before_prompt_rows"] for r in cases),
            "after_rows": summary(r["after_prompt_rows"] for r in cases),
            "before_rows_s": summary(r["before_prompt_rows_s"] for r in cases),
            "after_rows_s": summary(r["after_prompt_rows_s"] for r in cases)}


def rate_stats(totals):
    return {"decode_tokens_per_live_worker_s": totals["decode_tokens"] * 1e9 / totals["live_ns"]
            if totals["live_ns"] else None,
            "weighted_full_round_yield": totals["full_round_tokens"] / totals["full_rounds"]
            if totals["full_rounds"] else None,
            "pure_ge_4096_row_percent": 100 * totals["large_pure_rows"] / totals["prompt_rows"]
            if totals["prompt_rows"] else None,
            **totals}


def distribution(values):
    return {"n": len(values), "mean": mean(values) if values else None,
            "sd": pstdev(values) if values else None,
            **{f"p{p}": quantile(values, p / 100) for p in (5, 25, 50, 75, 95)}}


def drain_events(steps, capture):
    counts = Counter()
    drained, heads = set(), set()
    for step in steps:
        if step["applied_mixed_cap"] != 0 or step["state"] == "E":
            continue
        executed = bool(step["decode"]) and not step["prefill"]
        counts.update(requested=1, decoded_only=executed, prompt_rows=step["prefill"],
                      schedule_occupancy_ns=step["time_ns"])
        if executed:
            for key in step["decoder_keys"]:
                if match := REQUEST.match(capture["decoder_ids"][key]):
                    drained.add(int(match[1]))
            if step["prefill_key"] is not None and (match := REQUEST.match(capture["prefill_ids"][step["prefill_key"]])):
                heads.add(int(match[1]))
    return counts, drained, heads


def arm(root, observation, clean):
    active = observation["observed"]
    folder = root / active["root"]
    clients = {r["study_request_index"]: r for r in rows(folder / "requests.jsonl")}
    instruments = load(folder.parent / (observation["case"] + "-observer.json"))
    start, end = observation["start_ns"], observation["end_ns"]
    width = WIDTH[observation["method"]]
    totals, bins = Counter(), defaultdict(Counter)
    all_retirements = []
    aligned_completion_sd = []
    all_request_rates, all_request_yields, final_completion_gaps = [], [], []
    drain_counts = Counter()
    drained_decoders, deferred_heads = set(), set()
    workers = {}
    for role, observed_worker in observation["workers"].items():
        capture = instruments[role][0]["geometry"]
        steps, _ = phase_intervals(capture, start, end)
        ledger = decode_ledger(capture, clients)
        spells = live_spells(ledger)
        retirements = transitions(steps, capture, ledger)
        if active["controller"] == "bounded-drain":
            actions, decoders, heads = drain_events(steps, capture)
            drain_counts.update(actions)
            drained_decoders.update(decoders)
            deferred_heads.update(heads)
        counts = Counter()
        residence = []
        request_yields = []
        worker_token_rates = []
        for events in ledger.values():
            complete = events[-1][5] >= 0
            if complete and len(events) > 1:
                duration = events[-1][0] - events[0][0]
                if duration > 0:
                    residence.append(duration / 1e6)
                    worker_token_rates.append(sum(e[1] for e in events[1:]) * 1e9 / duration)
            full_round = []
            for stamp, tokens, valid, padding, _, reason, *_ in events[1:]:
                counts["decode_tokens"] += tokens
                bucket = bins[(stamp - start) // WINDOW_NS]
                bucket["decode_tokens"] += tokens
                if valid == width and not padding and reason < 0:
                    full_round.append(tokens)
                    counts.update(full_rounds=1, full_round_tokens=tokens)
                    bucket.update(full_rounds=1, full_round_tokens=tokens)
            if full_round:
                request_yields.append(mean(full_round))
        counts["live_ns"] = sum(s["to_ns"] - s["from_ns"] for s in spells)
        for spell in spells:
            first = (spell["from_ns"] - start) // WINDOW_NS
            final = (spell["to_ns"] - start) // WINDOW_NS
            for k in range(first, final + 1):
                left, right = start + k * WINDOW_NS, start + (k + 1) * WINDOW_NS
                bins[k]["live_ns"] += max(0, min(spell["to_ns"], right) - max(spell["from_ns"], left))
            if spell["peak_active"] >= 2:
                bins[first].update(completion_spread_ms=spell["completion_spread_ms"], overlapping_spells=1)
                aligned_completion_sd.append(spell["first_overlapping_cohort_completion_sd_ms"])
                final_completion_gaps.append(spell["final_completion_gap_ms"])
        for step in steps:
            pure = step["prefill"] if not step["decode"] and step["prefill"] >= LARGE_ROWS else 0
            counts.update(prompt_rows=step["prefill"], large_pure_rows=pure)
            bins[(step["schedule_ns"] - start) // WINDOW_NS].update(prompt_rows=step["prefill"], large_pure_rows=pure)
        workers[role] = rate_stats(counts) | {
            "completed_ledger_count": sum(e[-1][5] >= 0 for e in ledger.values()),
            "decode_residence_ms": summary(residence),
            "request_commit_tokens_s": summary(worker_token_rates),
            "request_commit_tokens_s_sd": pstdev(worker_token_rates) if worker_token_rates else None,
            "request_yield": summary(request_yields),
            "request_yield_sd": pstdev(request_yields) if request_yields else None,
            "overlapping_spell_completion_spread_ms": summary(s["completion_spread_ms"]
                                                                 for s in spells if s["peak_active"] >= 2),
            "overlapping_spell_final_gap_ms": summary(s["final_completion_gap_ms"] for s in spells
                                                         if s["peak_active"] >= 2 and s["final_completion_gap_ms"] is not None),
            "spells": spells, "transition_events": retirements,
            "saturated_one_or_two_worker_s": observed_worker["states"]["B"]["bound_seconds"]
            + observed_worker["states"]["C"]["bound_seconds"]}
        totals.update(counts)
        all_request_rates.extend(worker_token_rates)
        all_request_yields.extend(request_yields)
        all_retirements.extend(retirements)
    window_offers = defaultdict(list)
    for r in clients.values():
        k = (round(r["arrival"] * 1e9) - start) // WINDOW_NS
        window_offers[k].append(r["study_request_index"])
        bins[k].update(offered=1, joint=all_slo(r))
        if success(r):
            bins[k].update(ttft_total_ms=r["arrival_ttft_ms"], completed=1)
    windows = []
    for k, data in sorted(bins.items()):
        if (k + 1) * WINDOW_NS > end - start:
            continue
        windows.append({"window": k, "offered_indices": sorted(window_offers[k]), **rate_stats(data),
                        "mean_ttft_ms": data["ttft_total_ms"] / data["completed"] if data["completed"] else None,
                        "arrival_attributed_joint_per_s": data["joint"] / (WINDOW_NS / 1e9),
                        "mean_completion_spread_ms": data["completion_spread_ms"] / data["overlapping_spells"]
                        if data["overlapping_spells"] else None})
    return {"epoch": observation["epoch"], "case": observation["case"], "method": observation["method"],
            "qps": active["qps"], "gpus": active["gpus"], "n": active["n"], "routing": active["routing"],
            "trace_sha256": active["trace_sha256"], "start_ns": start, "evidence": observation["evidence"],
            "clean": clean, "recorded": rate_stats(totals),
            "request_commit_tokens_s_distribution": distribution(all_request_rates),
            "request_full_round_yield_distribution": distribution(all_request_yields),
            "final_completion_gap_ms_distribution": distribution(final_completion_gaps),
            "first_overlapping_cohort_completion_sd_ms": summary(aligned_completion_sd),
            "bounded_drain_execution": {"counts": drain_counts, "decoded_requests": sorted(drained_decoders),
                                        "deferred_heads": sorted(deferred_heads)},
            "last_retirement": summarize_transitions([r for r in all_retirements if r["last_released"]]),
            "nonfinal_retirement": summarize_transitions([r for r in all_retirements if r["after_other_decode"]]),
            "windows": windows, "workers": workers}


def rate_matched(before, after, keys):
    return all(before.get(k) and after.get(k)
               and abs(before[k] - after[k]) / mean([before[k], after[k]]) <= RATE_TOLERANCE for k in keys)


def matched_placements(arms):
    pairs = defaultdict(dict)
    for row in arms:
        if row["routing"] in {"spread", "paired-completion"}:
            key = (row["method"], row["gpus"], row["qps"], row["n"], row["trace_sha256"], row["case"])
            pairs[key][row["routing"]] = row
    for pair in pairs.values():
        if len(pair) != 2:
            continue
        before, after = pair["spread"], pair["paired-completion"]
        keys = ("weighted_full_round_yield", "decode_tokens_per_live_worker_s")
        before_windows = {r["window"]: r for r in before["windows"]}
        after_windows = {r["window"]: r for r in after["windows"]}
        matches = [[left, right] for k, left in before_windows.items()
                   if (right := after_windows.get(k)) and left["offered_indices"]
                   and left["offered_indices"] == right["offered_indices"] and rate_matched(left, right, keys)]
        guarded = {"TRACE_ANALYSIS"} == {before["evidence"], after["evidence"]}
        yield {"spread": before["epoch"], "paired_completion": after["epoch"], "case": before["case"],
               "method": before["method"],
               "qps": before["qps"], "n": before["n"], "gpus": before["gpus"],
               "evidence": "TRACE_ANALYSIS" if guarded else "DIAGNOSTIC",
               "mean_rates_matched": rate_matched(before["recorded"], after["recorded"], keys),
               "ten_second_windows_checked": len(before_windows.keys() & after_windows.keys()),
               "rate_matched_windows": matches}


def bounded_drain_contrasts(arms, observations):
    def request_state(observation):
        return {r["request_index"]: r for worker in observation["workers"].values() for r in worker["requests"]}

    details = {(r["epoch"], r["case"]): r for r in observations}
    for probe in arms:
        action = probe["bounded_drain_execution"]
        if not action["counts"]:
            continue
        reference = next((r for r in arms if r["epoch"].startswith("pressure-dp2-") and r["case"] == probe["case"]
                          and all(r[k] == probe[k] for k in ("gpus", "n", "qps", "trace_sha256", "method"))), None)
        if reference is None:
            continue
        before = request_state(details[reference["epoch"], reference["case"]])
        after = request_state(details[probe["epoch"], probe["case"]])

        def changes(indices, metric):
            return summary(after[i][metric] - before[i][metric] for i in indices if i in before and i in after)

        guarded = reference["evidence"] == probe["evidence"] == "TRACE_ANALYSIS"
        yield {"base": reference["epoch"], "probe": probe["epoch"], "case": probe["case"], "method": probe["method"],
               "qps": probe["qps"], "n": probe["n"], "gpus": probe["gpus"], "evidence": "TRACE_ANALYSIS" if guarded else "DIAGNOSTIC",
               "selected_drain_execution": action,
               "selected_decode_residence_delta_ms": changes(action["decoded_requests"], "engine_decode_ms"),
               "selected_head_ttft_delta_ms": changes(action["deferred_heads"], "ttft_ms")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("online", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = load(args.online)
    clean = {r["root"]: r for r in data["online"] if r["root"].endswith("_clean_before")}
    result = [arm(args.root, r, clean[r["observed"]["root"].removesuffix("_observer") + "_clean_before"])
              for r in data["observations"] if r["observed"]["mode"] == "dp"]
    args.out.write_text(json.dumps({"arms": result, "placement_pairs": list(matched_placements(result)),
                                    "bounded_drain_contrasts": list(bounded_drain_contrasts(result, data["observations"]))},
                                   separators=(",", ":")) + "\n")
    print(f"{len(result)} worker completion analyses")


if __name__ == "__main__":
    main()
