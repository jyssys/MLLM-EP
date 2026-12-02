"""Compare fixed-width replicas over identical offered cohorts and arrival windows."""

import argparse
import math
from pathlib import Path

from .evidence import arrival_windows, carried_at, comparable_groups, placement, scan, write
from ..pd_sd_composability_discovery.analyze import success
from ..speculation_aware_elastic_serving.analyze import block_interval, read
from ..speculation_aware_elastic_serving.temporal import endpoints, ledger


def attainment(records, tpot=33, stall=34):
    return sum(success(r) and r["tpot_ms"] <= tpot and max(r["itl_ms"], default=0) <= stall for r in records)


def wilson(hits, n):
    if not n:
        return None
    fraction = hits / n
    z = 1.95996398454
    variance = fraction * (1 - fraction) / n + z**2 / (4 * n**2)
    center = fraction + z**2 / (2 * n)
    return [(center + sign * z * math.sqrt(variance)) / (1 + z**2 / n) for sign in (-1, 1)]


def intervals(phase_data):
    names = list(phase_data)
    output = []
    for i, name in enumerate(names):
        reference = phase_data[name]
        for other in names[i+1:]:
            compared = phase_data[other]
            pairs = []
            for a, b in zip(reference, compared, strict=True):
                if a["id"] != b["id"]:
                    raise ValueError("The phase comparison changed cohort membership")
                if success(a) and success(b):
                    pairs.append((1000 * (a["finish"] - a["arrival"]), 1000 * (b["finish"] - b["arrival"])))
            output.append({"left": name, "right": other, "joint_completed": len(pairs),
                           "p95_left_minus_right_e2e_ms_ci95": block_interval(pairs, (1, -1), 20261202 + i)})
    return output


def stalled_requests(group, records, clock):
    output = []
    for row in group:
        if not success(row) or max(row["itl_ms"], default=0) <= 34:
            continue
        stamps = row["token_times"]
        index = max(range(len(stamps) - 1), key=lambda i: stamps[i + 1] - stamps[i])
        first, last = stamps[index:index + 2]
        same = [r for r in records if r["D_port"] == row["D_port"] and r is not row]
        active = sum(bool(r["token_times"]) and r["token_times"][0] < first < r["finish"] for r in same)
        handoffs = sum(first < (r.get("d_submit") or -1) <= last and "p_finish" in r for r in same)
        output.append({"id": row["id"], "gap_begin_s": first - clock, "delivery_gap_ms": 1000 * (last - first),
                       "after_token_index": index, "other_delivering_on_worker": active,
                       "other_remote_submissions_in_gap": handoffs})
    return output


def phase_comparison(root, arms, trace):
    seconds = trace.get("phase_seconds") or trace.get("block_s")
    if not seconds:
        raise ValueError("The controlled replay needs registered phase boundaries")
    reference_qps = trace.get("offered_qps") or trace.get("offered") or arms[0]["qps"]
    seconds *= reference_qps / arms[0]["qps"]
    sequence = trace.get("sequence")
    nphases = len(sequence) if sequence else 1 + max(r["phase"] for r in trace["requests"])
    if sequence is None:
        labels = {row["phase"]: row["yield_stratum"] for row in trace["requests"]}
        sequence = [labels.get(index) for index in range(nphases)]
    traces = {arm["epoch"]: ledger(root, arm) for arm in arms}
    output = []
    for index in range(nphases):
        start = index * seconds
        samples = {key: [r for r in records if start <= r["arrival"] - clock < start + seconds]
                   for key, (clock, records) in traces.items()}
        scored = {}
        for arm in arms:
            key = arm["epoch"]
            group = samples[key]
            clock, records = traces[key]
            statistics = endpoints(group)
            statistics.update(
                architecture=placement(arm), carry=carried_at(records, clock + start),
                absolute_decode_ci95=wilson(statistics["decode"], len(group)),
                stall_sensitivity={stall: attainment(group, stall=stall) for stall in (30, 32, 34, 36, 40, 50)},
                decode_tpot_failed=sum(success(r) and r["tpot_ms"] > 33 for r in group),
                decode_stall_failed=sum(success(r) and max(r["itl_ms"], default=0) > 34 for r in group),
                stall_context=stalled_requests(group, records, clock),
                joint_per_offer_second=statistics["joint"] / seconds,
            )
            scored[key] = statistics
        feasible = [key for key, value in scored.items() if value["offered"] and value["decode"] / value["offered"] >= .95]
        ranked = min(feasible, key=lambda key: scored[key]["e2e"], default=None)
        best_goodput = max(scored, key=lambda key: scored[key]["joint_per_offer_second"])
        output.append({"phase": index, "label": sequence[index], "start_s": start,
                       "duration_s": seconds, "arms": scored, "absolute_e2e_winner": ranked,
                       "joint_goodput_winner": best_goodput, "e2e_paired": intervals(samples)})
    return output


def choose_group(groups, case, series, method):
    matches = [[a for a in group if any(a["series"].startswith(s) for s in series)]
               for group in groups if group[0]["name"] == case and (method is None or group[0]["decoder"] == method)]
    matches = [m for m in matches if len(m) > 1]
    if len(matches) != 1:
        raise ValueError(f"Expected one paired group for {case} and {series}, found {len(matches)}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--series", nargs="+", required=True)
    parser.add_argument("--method", choices=("dflash", "eagle3"))
    parser.add_argument("--controlled", type=Path)
    args = parser.parse_args()
    groups = comparable_groups(scan(args.root)[0])
    arms = choose_group(groups, args.case, args.series, args.method)
    if args.controlled:
        trace = read(args.controlled)
        reports = phase_comparison(args.root, arms, trace)
    else:
        reports = arrival_windows(args.root, arms)
    write(args.out, {"evidence": "TRACE_ANALYSIS", "case": args.case, "qps": arms[0]["qps"],
                     "architecture": {a["epoch"]: placement(a) for a in arms}, "windows": reports})


if __name__ == "__main__":
    main()
