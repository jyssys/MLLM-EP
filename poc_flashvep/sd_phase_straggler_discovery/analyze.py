"""Summarize equal-contract serving arms and exclusive scheduler residency."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
import json
from pathlib import Path
from statistics import mean

from ..disaggregated_hybrid_inference_discovery.analyze import rows, summary
from ..fixed_k_sd_crossover_boundary.evidence import join_delivery_stall
from ..pd_sd_composability_discovery.analyze import REQUEST, cohort, decode_pass, success
from ..speculation_aware_elastic_serving.analyze import observer_guard
from .campaign import WIDTH


STATES = ("A", "B", "C", "D", "E", "uncovered")


def load(path):
    with path.open() as source:
        return json.load(source)


def prepare_online(path, control, requests=None):
    source = rows(path / "requests.jsonl") if requests is None else requests
    result = cohort(path, control, path.parent.parent.name, source)
    run = load(path / "run.json")
    result.update(model=Path(run["model"]).name, mixed_cap=control.get("mixed_chunk_cap"), routing=control.get("replica_routing"),
                  controller=control.get("phase_control"), root=str(path.relative_to(path.parents[2])),
                  gpus=run["prefill_workers"] + run["decode_workers"],
                  prefill_workers=run["prefill_workers"], decode_workers=run["decode_workers"],
                  planned_count=run["count"], failures_by_status=Counter(r["status"] for r in source if not success(r)),
                  routing_decision_us=summary(r["routing_decision_ns"] / 1000 for r in source if "routing_decision_ns" in r))
    return result


def phase_intervals(capture, start, end):
    """Assign overlapping async occupancy to the oldest scheduled iteration."""
    cursor = start
    overlap = 0
    output = []
    all_steps = zip(capture["steps"], capture["pressure"], strict=True)
    for (retire, scheduled, prefill, total, active), pressure in sorted(all_steps, key=lambda row: row[0][1]):
        lo, hi = max(start, scheduled), min(end, retire)
        if hi <= lo:
            continue
        left = max(lo, cursor)
        overlap += min(hi, left) - lo
        elapsed = max(0, hi - left)
        cursor = max(cursor, hi)
        running_count, running, waiting_count, waiting, blocked, live, context, cap, keys, verify = pressure[:10]
        applied = pressure[11] if len(pressure) > 11 else None
        ready = running + waiting
        state = STATES[min(active, 3)] if ready else "E"
        limit = (cap or None) if applied is None else applied
        bound = bool(active and limit is not None and prefill >= limit and ready > prefill and total > prefill)
        output.append({"from_ns": left, "schedule_ns": scheduled, "retire_ns": retire, "time_ns": elapsed,
                       "state": state, "active_decode": active, "decode_with_output": live,
                       "decode_context_rows": context, "waiting_prompt_rows": waiting,
                       "running_prompt_rows": running, "waiting_prefill": waiting_count,
                       "running_prefill": running_count, "blocked_rows": blocked, "cap_bound": bound,
                       "mixed_cap": cap, "applied_mixed_cap": applied, "prefill": prefill, "decode": total - prefill,
                       "verify": verify, "decoder_keys": keys, "sequence": pressure[10] if len(pressure) > 10 else None,
                       "prefill_key": pressure[12] if len(pressure) > 12 else None,
                       "kv_usage": pressure[13] if len(pressure) > 13 else None})
    return output, overlap


def tail_episodes(steps, decode_ids, token_events, width):
    result = []
    current = None
    next_pure = None
    for step in reversed(steps):
        if step["prefill"] >= 4096 and not step["decode"]:
            next_pure = step["schedule_ns"]
        keys = step["decoder_keys"]
        if step["state"] != "B" or not step["cap_bound"] or not keys or not step["decode_with_output"]:
            current = None
            continue
        rid = decode_ids[keys[0]]
        ledger = token_events.get(rid, [])
        if not ledger:
            current = None
            continue
        t = step["schedule_ns"]
        backlog = step["waiting_prompt_rows"] + step["running_prompt_rows"]
        if current is not None and rid == current["decoder"]:
            current["first_ns"] = t
            current["residency_ns"] += step["time_ns"]
            current["steps"] += 1
            current["starting_backlog_rows"] = backlog
        else:
            finish = ledger[-1][0] if ledger[-1][5] >= 0 else None
            current = {"decoder": rid, "first_ns": t, "last_retire_ns": step["retire_ns"],
                       "residency_ns": step["time_ns"], "steps": 1, "finish_ns": finish,
                       "next_large_pure_ns": next_pure, "starting_backlog_rows": backlog,
                       "last_backlog_after_chunk_rows": max(0, backlog - step["prefill"])}
            result.append(current)

    times = {request: [event[0] for event in events] for request, events in token_events.items()}
    for item in result:
        ledger = token_events[item["decoder"]]
        position = bisect_left(times[item["decoder"]], item["first_ns"])
        item["remaining_output"] = sum(event[1] for event in ledger[position:])
        item["previous_output"] = sum(event[1] for event in ledger[:position])
        if width:
            for side, events in (("prior", ledger[:position]), ("remaining", ledger[position:])):
                full = [event[1] for event in events if event[2] == width and not event[3] and event[5] < 0]
                item[f"{side}_full_rounds"] = len(full)
                item[f"{side}_full_round_yield"] = mean(full) if full else None
        item["remaining_engine_ms"] = ((item["finish_ns"] - item["first_ns"]) / 1e6
                                      if item["finish_ns"] is not None else None)
        after = item["next_large_pure_ns"]
        item["first_large_pure_after_completion_ms"] = ((after - item["finish_ns"]) / 1e6
                                                        if item["finish_ns"] and after and after >= item["finish_ns"]
                                                        else None)
    return result


def completion_budget_screen(steps, capture, clients):
    selected = {}
    for rid, values in capture["tokens"].items():
        match = REQUEST.match(rid)
        if match and (client := clients.get(int(match[1]))) and values:
            times = [event[0] for event in values]
            tokens = list(accumulate((event[1] for event in values), initial=0))
            selected[rid] = (times, tokens, client["expected_output"], values[-1])
    cases = {}
    for row in steps:
        keys = row["decoder_keys"]
        if row["state"] != "B" or not row["cap_bound"] or not row["decode_with_output"] or not keys:
            continue
        rid = capture["decoder_ids"][keys[0]]
        if rid not in selected:
            continue
        times, tokens, budget, last = selected[rid]
        now = row["schedule_ns"]
        remaining = budget - tokens[bisect_left(times, now)]
        if not 0 < remaining <= 16:
            continue
        entry = cases.setdefault(rid, {"at_ns": now, "iterations": 0, "prompt_rows": 0, "occupancy_ns": 0,
                                       "remaining_budget": remaining,
                                       "terminal_within_24ms": last[5] >= 0 and 0 <= last[0] - now <= 24e6})
        if entry["iterations"] < 3 and now - entry["at_ns"] < 24e6:
            entry["iterations"] += 1
            entry["prompt_rows"] += row["prefill"]
            entry["occupancy_ns"] += row["time_ns"]
    return list(cases.values())


def worker(capture, start, end, request_by_index, width, timeline=False):
    steps, overlap = phase_intervals(capture, start, end)
    wall = end - start
    by_state = {state: Counter() for state in STATES}
    rounds = Counter()
    request_stats = []
    engine_gaps = []
    stalls = []
    exposure = Counter()
    applied_budgets = defaultdict(Counter)
    saturated = []
    prefill_spells = tail_episodes(steps, capture["decoder_ids"], capture["tokens"], width)
    for row in steps:
        data = by_state[row["state"]]
        duration = row["time_ns"]
        data.update(ns=duration, steps=1, prefill_rows=row["prefill"], decode_rows=row["decode"],
                    verification_rows=row["verify"], backlog_rows_ns=(row["running_prompt_rows"]
                                                                     + row["waiting_prompt_rows"]) * duration)
        if row["cap_bound"]:
            data.update(bound_ns=duration, bound_steps=1, bound_rows=row["prefill"])
            if row["active_decode"] == row["decode_with_output"]:
                data.update(bound_with_output_ns=duration, bound_with_output_steps=1)
                if 0 < row["active_decode"] <= 2 and duration:
                    saturated.append((row["from_ns"], duration))
                if row["prefill_key"] is not None and row["active_decode"] <= 2:
                    rid = capture["prefill_ids"][row["prefill_key"]]
                    match = REQUEST.match(rid)
                    if match and (client := request_by_index.get(int(match[1]))) and "first_token" in client:
                        exposure[rid] += max(0, min(duration, round(client["first_token"] * 1e9) - row["from_ns"]))
        if row["applied_mixed_cap"] == 0 and row["state"] != "E":
            data.update(explicit_zero_cap_ns=duration, zero_cap_steps=1, zero_cap_leaked_rows=row["prefill"])
        if row["applied_mixed_cap"] is not None and row["state"] != "E":
            applied_budgets[row["applied_mixed_cap"]].update(steps=1, actual_prompt_rows=row["prefill"], time_ns=duration)
        if not row["decode"] and row["prefill"] > 128:
            data.update(large_pure_rows=row["prefill"], large_pure_steps=1)
            for limit in (512, 2048, 4096, 8192):
                if row["prefill"] >= limit:
                    data[f"pure_ge_{limit}_rows"] += row["prefill"]
    by_state["uncovered"]["ns"] = wall - sum(row["ns"] for row in by_state.values())
    for state, values in by_state.items():
        values["seconds"] = values["ns"] / 1e9
        values["wall_fraction"] = values["ns"] / wall if wall else 0.0
        if values["ns"]:
            values["mean_backlog_rows"] = values["backlog_rows_ns"] / values["ns"]
            values["scheduled_prefill_rows_s"] = values["prefill_rows"] / values["seconds"]
        values["bound_seconds"] = values["bound_ns"] / 1e9

    schedule = {retire: row for retire, *row in capture["steps"]}
    segment_starts = [begin for begin, _ in saturated]
    cumulative = list(accumulate((length for _, length in saturated), initial=0))

    def exposed_before(stamp):
        index = bisect_right(segment_starts, stamp) - 1
        if index < 0:
            return 0
        begin, duration = saturated[index]
        return cumulative[index] + min(duration, stamp - begin)

    for request, events in capture["tokens"].items():
        match = REQUEST.match(request)
        if not match or (index := int(match[1])) not in request_by_index:
            continue
        client = request_by_index[index]
        if not success(client):
            continue
        request_gaps = [(later[0] - prev[0]) / 1e6 for prev, later in zip(events, events[1:])]
        engine_gaps.extend(request_gaps)
        full = [event for event in events[1:] if event[2] == width and not event[3] and event[5] < 0]
        rounds.update(event[1] for event in full)
        join = join_delivery_stall(client, events, schedule)
        if join is not None and join["delivery_gap_ms"] > 34:
            stalls.append({"request_index": index, **join})
        request_data = {"request_index": index, "input": client["input"], "output": len(client["tokens"]),
                        "verification_rounds": len(full), "full_round_yield": mean(e[1] for e in full) if full else None,
                        "engine_first_commit_ns": events[0][0],
                        "engine_terminal_commit_ns": events[-1][0] if events[-1][5] >= 0 else None,
                        "engine_decode_ms": (events[-1][0] - events[0][0]) / 1e6,
                        "engine_gap_max_ms": max(request_gaps, default=0.0),
                        "ttft_ms": client["arrival_ttft_ms"],
                        "sole_or_pair_prefill_head_ms": exposure[request] / 1e6 if "prefill_ids" in capture else None,
                        "wait_overlapped_saturated_one_or_two_ms": max(0, exposed_before(events[0][0]) -
                            exposed_before(round(client["d_submit"] * 1e9))) / 1e6,
                        "decode_slo": decode_pass(client)}
        if width and len(full) >= 8:
            edge = full[7][0]
            request_data.update(first_eight_round_yield=mean(e[1] for e in full[:8]),
                                tokens_after_first_eight=sum(e[1] for e in events if e[0] > edge),
                                remaining_after_first_eight_ms=(events[-1][0] - edge) / 1e6)
        request_stats.append(request_data)
    result = {"wall_s": wall / 1e9, "overlap_ns": overlap, "states": by_state, "requests": request_stats,
              "single_decoder_episodes": prefill_spells, "committed_full_round_histogram": rounds,
              "controller_mixed_budget": dict(applied_budgets),
              "bounded_completion_trace_screen": completion_budget_screen(steps, capture, request_by_index),
              "joined_client_stall_over_34ms": stalls, "inter_commit_gap_ms": summary(engine_gaps),
              "queue_samples": capture["queues"], "pending_at_close": capture["pending"]}
    if timeline:
        result["steps"] = steps
    return result


def capture_summary(path, controls, request_by_index, start, end, timeline=False):
    instruments = load(path)
    width = WIDTH[controls["method"]]
    return {role: worker(items[0]["geometry"], start, end, request_by_index, width, timeline)
            for role, items in instruments.items() if role.startswith(("D", "R"))}


def compare_outputs(before, after):
    left = {r["study_request_index"]: r for r in before if success(r)}
    right = {r["study_request_index"]: r for r in after if success(r)}
    common = left.keys() & right.keys()
    exact = sum(left[i]["tokens"] == right[i]["tokens"] for i in common)
    positions = []
    for i in sorted(common):
        a, b = left[i]["tokens"], right[i]["tokens"]
        if a != b:
            position = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            positions.append({"request_index": i, "position": position,
                              "before": a[position] if position < len(a) else None,
                              "after": b[position] if position < len(b) else None})
    return {"evidence": "CORRECTNESS_ONLY", "paired": len(common), "exact": exact, "first_divergence": positions}


def phase_totals(roles):
    wall = sum(worker["wall_s"] for worker in roles.values())
    totals = {state: Counter() for state in STATES}
    episodes = []
    for worker in roles.values():
        episodes.extend(worker["single_decoder_episodes"])
        for state, values in worker["states"].items():
            totals[state].update(values)
    for values in totals.values():
        values["wall_fraction"] = values["ns"] / (wall * 1e9)
        if values["ns"]:
            values["mean_backlog_rows"] = values["backlog_rows_ns"] / values["ns"]
            values["scheduled_prefill_rows_s"] = values["prefill_rows"] / values["seconds"]
    total_rows = sum(state["prefill_rows"] for state in totals.values())
    return {"worker_wall_s": wall, "states": totals, "prefill_rows": total_rows,
            "covered_s": wall - totals["uncovered"]["seconds"],
            "singleton_bound_percent": 100 * totals["B"]["bound_seconds"] / wall,
            "pair_bound_percent": 100 * totals["C"]["bound_seconds"] / wall,
            "singleton_with_emissions_percent": totals["B"]["bound_with_output_ns"] / 1e7 / wall,
            "large_pure_row_percent": 100 * sum(state["large_pure_rows"] for state in totals.values()) / max(1, total_rows),
            "pure_ge_4096_row_percent": 100 * sum(state["pure_ge_4096_rows"] for state in totals.values()) / max(1, total_rows),
            "time_to_finish_ms": summary(e["remaining_engine_ms"] for e in episodes if e["remaining_engine_ms"] is not None),
            "episodes": len(episodes), "episodes_followed_by_large_pure": sum(
                e["first_large_pure_after_completion_ms"] is not None for e in episodes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--select", default="*")
    parser.add_argument("--timeline", action="store_true")
    args = parser.parse_args()
    online, observations = [], []
    for folder in sorted(args.root.glob(f"{args.select}/result")):
        control = load(folder / "controller.json")
        reduced = {}
        for record in sorted(folder.glob("*/run.json")):
            data = prepare_online(record.parent, control)
            reduced[data["name"]] = data
            online.append(data)
        if control.get("observer") != "phase_pressure":
            continue
        for record in sorted(folder.glob("*-observer.json")):
            case = record.stem.removesuffix("-observer")
            names = [case + suffix for suffix in ("_clean_before", "_observer", "_clean_after")]
            if not all(name in reduced for name in names):
                continue
            before, observed, after = (reduced[name] for name in names)
            amounts, passed = observer_guard(before, observed, after)
            clients = [rows(folder / name / "requests.jsonl") for name in names]
            request_by_index = {r["study_request_index"]: r for r in clients[1]}
            start = round(min(r["arrival"] for r in clients[1]) * 1e9)
            end = round(max(r["finish"] for r in clients[1]) * 1e9)
            observation = {"epoch": observed["epoch"], "case": case, "method": observed["method"],
                           "evidence": "TRACE_ANALYSIS" if passed else "DIAGNOSTIC", "guard_ratios": amounts,
                           "start_ns": start, "end_ns": end, "observed": observed,
                           "native_aa": compare_outputs(clients[0], clients[2]),
                           "observer_equivalence": compare_outputs(clients[0], clients[1]),
                           "workers": capture_summary(record, control, request_by_index, start, end, args.timeline)}
            for role, values in observation["workers"].items():
                if values["pending_at_close"]:
                    observation["evidence"] = "DIAGNOSTIC"
            observation["phase_totals"] = phase_totals(observation["workers"])
            observations.append(observation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps({"online": online, "observations": observations}, separators=(",", ":")) + "\n")
    temp.replace(args.out)
    print(f"{len(online)} complete cohort records and {len(observations)} bracketed phase captures")


if __name__ == "__main__":
    main()
