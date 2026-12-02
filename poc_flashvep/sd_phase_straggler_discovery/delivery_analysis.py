"""Align retirement and delivery clocks by verified output index."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
import json
from pathlib import Path
import re

from ..disaggregated_hybrid_inference_discovery.analyze import rows, summary
from ..pd_sd_composability_discovery.analyze import success
from ..speculation_aware_elastic_serving.analyze import observer_guard
from .analyze import load, prepare_online


ID = re.compile(r"^cmpl-pd-study-(\d+)(?::D)?(?:-\d+)?$")
ORDER = ("retirement", "processor_enter", "collector_put", "collector_get", "sse_begin",
         "parser_receive", "reader_line", "reader_tokens")


def index_rows(stage):
    return {int(match[1]): values for key, values in stage.items() if (match := ID.fullmatch(key))}


def cumulative(events, tokens):
    ends = list(accumulate(event[0] for event in events))
    if not ends or ends[-1] < len(tokens) or ends[-1] > len(tokens) + 1:
        return None
    if any(tokens[end - 1] != event[1] for end, event in zip(ends, events, strict=True) if end <= len(tokens)):
        return None
    return ends, events


def event(table, position):
    ends, events = table
    return events[bisect_right(ends, position)]


def request_path(client, engine, frontend):
    tokens = client["tokens"]
    if len(tokens) < 2 or not engine or not client.get("delivery_transport"):
        return None
    retire = [(row[1], row[6], row[0]) for row in engine]
    stages = {"retirement": retire, **frontend, "reader": client["delivery_transport"]}
    tables = {stage: cumulative(events, tokens) for stage, events in stages.items()}
    if any(value is None for value in tables.values()) or set(tables) != {
            "retirement", "processor_enter", "collector_put", "collector_get", "sse", "reader"}:
        return None
    if not all(event[2] is not None for event in stages["reader"]):
        return None

    def clock_set(position):
        arrival, line, delivered = event(tables["reader"], position)[2:]
        sse_begin, sse_done = event(tables["sse"], position)[2:]
        return {key: event(tables[key], position)[2] for key in ORDER[:4]} | {
            "sse_begin": sse_begin, "sse_done": sse_done, "parser_receive": arrival,
            "reader_line": line, "reader_tokens": delivered,
        }

    left = max(range(len(tokens) - 1), key=lambda i: client["token_times"][i + 1] - client["token_times"][i])
    first, last = clock_set(left), clock_set(left + 1)
    absolute = {key: (last[key] - first[key]) / 1e6 for key in (*ORDER, "sse_done")}
    increments = {f"{a}_to_{b}": absolute[b] - absolute[a] for a, b in zip(ORDER, ORDER[1:])}
    encode = lambda span: {f"{a}_to_{b}": (span[b] - span[a]) / 1e6 for a, b in zip(ORDER, ORDER[1:])}
    return {"request_index": client["study_request_index"], "after_output_index": left,
            "gap_ms": absolute, "gap_added_ms": increments, "late_token_path_ms": encode(last),
            "earlier_token_path_ms": encode(first),
            "request_max_engine_inter_commit_ms": max(((b[0] - a[0]) / 1e6 for a, b in zip(engine, engine[1:])),
                                                       default=0.0),
            "client_gaps_over_34": sum(gap > 34 for gap in client["itl_ms"]),
            "ttft_and_tpot_within_slo": client["arrival_ttft_ms"] <= 5000 and client["tpot_ms"] <= 33,
            "earlier_collector_put_ns": first["collector_put"],
            "late_collector_interval_ns": [last["collector_put"], last["collector_get"]],
            "previous_send_overlap_ms": max(0, min(first["sse_done"], last["collector_get"])
                                            - last["collector_put"]) / 1e6,
            "sse_send_wait_ms": (last["sse_done"] - last["sse_begin"]) / 1e6,
            "delivered_chunks": len(stages["reader"]), "collector_takes": len(stages["collector_get"]),
            "collector_merges": sum(bool(value[3]) for value in stages["collector_put"])}


def reduce(folder, case, control):
    phases = load(folder / f"{case}-observer.json")
    delivery = load(folder / f"{case}-delivery.json")
    observer = folder / (case + "_observer")
    clients = rows(observer / "requests.jsonl")
    args = load(observer / "run.json")
    ports = {f"{role}{member}": port for role, member, port in args["servers"]} if "servers" in args else {}
    if not ports:
        for name in delivery:
            argv = load(folder / f"{name}_command.json")["argv"]
            ports[name] = int(argv[argv.index("--port") + 1])
    roles = {port: name for name, port in ports.items()}
    records = {role: {stage: index_rows(events) for stage, events in receipt["events"].items()}
               for role, receipt in delivery.items()}
    engine = {role: index_rows(phases[role][0]["geometry"]["tokens"]) for role in delivery}
    loop_ticks = {role: {i: {put: (tick, cpu) for put, tick, cpu in stamps}
                         for i, stamps in index_rows(receipt.get("loop_ticks_ns", {})).items()}
                  for role, receipt in delivery.items()}
    submissions = defaultdict(list)
    for client in clients:
        if "d_submit" in client:
            submissions[client["D_port"]].append((round(client["d_submit"] * 1e9), client["study_request_index"]))
    joined, missing = [], Counter()
    for client in clients:
        if not success(client) or len(client["tokens"]) < 2:
            missing["failed_or_one_token"] += 1
            continue
        role = roles[client["D_port"]]
        idx = client["study_request_index"]
        chain = request_path(client, engine[role].get(idx), {s: d.get(idx, []) for s, d in records[role].items()})
        if chain is None:
            missing["unjoined"] += 1
            missing["unjoined_stall_over_34ms"] += max(client["itl_ms"], default=0) > 34
        else:
            chain["worker"] = role
            put, take = chain["late_collector_interval_ns"]
            near = [stamp for stamp, i in submissions[client["D_port"]] if i != idx and put - 20_000_000 <= stamp <= take]
            chain["other_decode_submissions_near_collect"] = len(near)
            chain["closest_other_submit_to_put_ms"] = (min(near, key=lambda s: abs(s - put)) - put) / 1e6 if near else None
            gc_intervals = delivery[role].get("gc_intervals_ns")
            chain["collector_gc_overlap_ms"] = sum(max(0, min(stop, take) - max(start, put))
                                                   for start, stop, *_ in gc_intervals) / 1e6 if gc_intervals is not None else None
            ticks = loop_ticks[role].get(idx, {})
            if (probe := ticks.get(put)) is not None:
                tick, cpu = probe
                chain["collector_put_to_loop_tick_ms"] = (tick - put) / 1e6
                chain["collector_loop_thread_cpu_ms"] = cpu / 1e6
                chain["loop_tick_to_collector_get_ms"] = (take - tick) / 1e6
                earlier = chain["earlier_collector_put_ns"]
                if (previous := ticks.get(earlier)) is not None:
                    chain["loop_tick_added_ms"] = ((tick - put) - (previous[0] - earlier)) / 1e6
            joined.append(chain)

    point = [prepare_online(folder / (case + suffix), control) for suffix in
             ("_clean_before", "_observer", "_clean_after")]
    change, qualified = observer_guard(*point)
    stalled = [request for request in joined if request["gap_ms"]["reader_tokens"] > 34]
    paths = defaultdict(list)
    host_paths = defaultdict(list)
    host_crossings = Counter()
    for row in stalled:
        for stage, value in row["gap_added_ms"].items():
            paths[stage].append(value)
            if row["gap_ms"]["retirement"] <= 34:
                host_paths[stage].append(value)
        if row["gap_ms"]["retirement"] <= 34:
            # Later boundaries can undo earlier gap increases. Attribute the
            # final crossing on this pair of delivered tokens.
            crossing = next(f"{a}_to_{b}" for a, b in reversed(list(zip(ORDER, ORDER[1:])))
                            if row["gap_ms"][a] <= 34 < row["gap_ms"][b])
            host_crossings[crossing] += 1
    delayed_loop = [r for r in joined if r["gap_added_ms"]["collector_put_to_collector_get"] > 10]
    loop_keys = ("collector_put_to_loop_tick_ms", "collector_loop_thread_cpu_ms", "loop_tick_to_collector_get_ms",
                 "loop_tick_added_ms")
    return {"epoch": folder.parent.name, "case": case, "method": control["method"], "mode": control["mode"],
            "n": len(clients), "qps": args["qps"], "gpus": args["prefill_workers"] + args["decode_workers"],
            "natural": args["natural"], "evidence": "TRACE_ANALYSIS" if qualified else "DIAGNOSTIC",
            "guard_ratios": change, "joined": len(joined), "missing": missing, "joined_stalls": len(stalled),
            "retirement_already_over_34": sum(row["gap_ms"]["retirement"] > 34 for row in stalled),
            "post_retirement_over_34": sum(row["gap_ms"]["retirement"] <= 34 for row in stalled),
            "stalled_with_all_engine_gaps_within_34": sum(row["request_max_engine_inter_commit_ms"] <= 34 for row in stalled),
            "stalled_with_engine_gaps_ttft_and_tpot_within_slo": sum(
                row["request_max_engine_inter_commit_ms"] <= 34 and row["ttft_and_tpot_within_slo"] for row in stalled),
            "request_max_client_gap_ms": summary(row["gap_ms"]["reader_tokens"] for row in joined),
            "same_token_retirement_gap_ms": summary(row["gap_ms"]["retirement"] for row in joined),
            "same_token_added_post_retirement_ms": summary(row["gap_ms"]["reader_tokens"] - row["gap_ms"]["retirement"]
                                                          for row in joined),
            "stall_added_ms": {stage: summary(deltas) for stage, deltas in paths.items()},
            "post_only_stall_added_ms": {stage: summary(deltas) for stage, deltas in host_paths.items()},
            "post_only_final_threshold_crossing": host_crossings,
            "collector_delay_over_10ms": {"count": len(delayed_loop), **{key: summary(r[key] for r in delayed_loop if key in r)
                                                                       for key in loop_keys}},
            "request_paths": joined}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    records = []
    for path in sorted(args.root.glob("*/result/*-delivery.json")):
        case = path.stem.removesuffix("-delivery")
        if (path.parent / (case + "_clean_after") / "run.json").exists():
            records.append(reduce(path.parent, case, load(path.parent / "controller.json")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, separators=(",", ":")) + "\n")
    print(f"{len(records)} paired delivery captures")


if __name__ == "__main__":
    main()
