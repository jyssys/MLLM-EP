"""Fit measured one-layer expert work into a qualified Native PD timeline."""

import argparse
from array import array
import json
from math import ceil, floor
from pathlib import Path
from shlex import quote

from ..pd_resource_complementary_parallelism import analysis_native as native
from . import motivation
from .expert_reduce import MODES, read_trials


COSTS = ("compute_only", "with_peer_transfer", "full_measured_path")
MARGINS_MS = (0.0, 0.25, 0.5, 1.0, 2.0)


class UnqualifiedTrace(ValueError):
    """A missing or unqualified trace cannot support an offline schedule."""

    def __init__(self, reason, diagnostic=None):
        super().__init__(reason)
        self.diagnostic = diagnostic


def source_inputs(epoch, label):
    complete = epoch / "state/complete.json"
    if not complete.is_file() or native.read_json(complete).get("status") != "COMPLETE":
        raise UnqualifiedTrace("N64 observer experiment did not complete")
    online = epoch / "online"
    candidates = [online / f"{label}_profile/run.json"] if label else list(online.glob("*_profile/run.json"))
    candidates = [path for path in candidates if path.is_file() and native.read_json(path).get("count") == 64]
    if len(candidates) != 1:
        raise UnqualifiedTrace(f"Expected one complete N64 profile candidate, found {len(candidates)}")
    measured = motivation.read_case(epoch, candidates[0])
    paths = [online / f"{measured['case']}_{arm}/run.json" for arm in ("clean_before", "clean_after")]
    if any(not path.is_file() for path in paths):
        raise UnqualifiedTrace("Missing paired Clean-before or Clean-after")
    controls = [motivation.read_case(epoch, path) for path in paths]
    if (any(ctrl["count"] != 64 for ctrl in controls) or measured["mode"] != "pd"
            or any(measured[field] != 1 for field in ("prefill_workers", "decode_workers", "p_tp"))):
        raise UnqualifiedTrace("The N64 comparison requires one physical prefill and one decode role")
    gate = native.profile_gate(measured, *controls)
    if not gate["all_requests_ok"]:
        collectors = {}
        for role in ("P0", "D0"):
            receipts = list((online / "activity" / role).glob("worker-*.json"))
            if len(receipts) == 1:
                clock = native.read_json(receipts[0])
                collectors[role] = {field: clock[field] for field in ("returncode", "exported", "dropped", "invalid")}
        raise UnqualifiedTrace(
            f"N64 lifecycle guard failed. Clean-before {controls[0]['ok']}/64, "
            f"profile {measured['ok']}/64, clean-after {controls[1]['ok']}/64.",
            {"profile_errors": measured["errors"], "observer": gate, "collector_reported": collectors})
    if not gate["contract_match"] or not gate["exact_tokens"]:
        raise UnqualifiedTrace("N64 input contract or exact greedy parity failed")
    if len(gate["relative_pct_profile_before_profile_after_after_before"]) != 4:
        raise UnqualifiedTrace("The N64 Observer guard is missing paired metrics")
    roles = {}
    for role in ("P0", "D0"):
        traces = [path for path in (online / "activity" / role).glob("worker-*.csv")
                  if path.with_suffix(".json").is_file()]
        if len(traces) != 1:
            raise UnqualifiedTrace(f"{role} requires exactly one matching CUPTI and clock receipt")
        trace = native.read_trace(traces[0], measured, role)
        if not trace.get("record_integrity_pass") or not trace.get("marker_covers_roi"):
            counters = trace.get("calibration_and_integrity", {})
            raise UnqualifiedTrace(f"{role} trace completeness or ROI marker failed. Dropped={counters.get('dropped')}.")
        roles[role] = trace
    return measured, roles, gate, paths


def eligible_windows(epoch, case, roles):
    begin, end = case["central_roi_mono"]
    case_root = epoch / case["path"]
    rows = native.read_jsonl(case_root / "requests.jsonl")
    if len(rows) != 64 or any(row["status"] != "OK" or "d_submit" not in row
                               or row["d_submit"] > row["finish"] for row in rows):
        raise UnqualifiedTrace("D HTTP request lifecycle is incomplete")
    d_idle = motivation.gaps(roles["D0"]["intervals"], begin, end)
    d_enclosures = native.union([(row["d_submit"], row["finish"]) for row in rows], begin, end)
    proxy_free = native.intersection(d_idle, motivation.gaps(d_enclosures, begin, end))
    p_sampled = [row for row in native.read_jsonl(case_root / "queues.jsonl") if row["rank"] == "P0"]
    cap_support, cap = motivation.sampled_intervals(p_sampled, motivation.CAPACITY, begin, end)
    deferred_support, deferred = motivation.sampled_intervals(p_sampled, motivation.DEFERRED, begin, end)
    support = native.intersection(cap_support, deferred_support)
    capacity_proxy = native.intersection(native.intersection(cap, support), motivation.gaps(deferred, begin, end))
    windows = {
        "kernel_idle": d_idle,
        "kernel_idle_and_http_free": proxy_free,
        "kernel_idle_http_free_and_sampled_P_capacity_wait":
            native.intersection(proxy_free, capacity_proxy),
    }
    p_active = roles["P0"]["intervals"]
    return windows, {name: 1000 * native.duration(native.intersection(intervals, p_active))
                     for name, intervals in windows.items()}


def match_physical(rows, workload, query):
    matched = [row for row in rows if row["source"].get("workload") == workload
               and row["source"].get("context") == query and row["geometry"][0] == query]
    if len(matched) != 1:
        raise ValueError(f"Expected one explicitly matched physical case for {workload}, Q{query:,}")
    case, = matched
    records = []
    for name, arm in case["arms"].items():
        if not arm["numerical_gate_pass"]:
            continue
        mode = next(mode for mode in reversed(MODES) if name.startswith(mode + "_"))
        samples = {key: [] for key in COSTS}
        for row in arm["raw_timing"]:
            compute = row["D_work_cuda_ms"]
            both_directions = row["P_to_D_cuda_ms"] + compute + row["D_to_P_cuda_ms"]
            samples["compute_only"].append(compute)
            samples["with_peer_transfer"].append(both_directions)
            # Charging the P join makes another D placement conservative at that boundary.
            samples["full_measured_path"].append(max(both_directions, row["cuda_ms"]))
        records.append({"arm": name, "mode": mode, "assignments": arm["plan"]["D_route_assignments"],
                        "remote_unique_input_rows": arm["plan"]["D_unique_token_rows"],
                        "p95_ms": {key: sorted(values)[ceil(.95 * len(values)) - 1]
                                   for key, values in samples.items()}})
    if not records or any(min(row["p95_ms"].values()) <= 0 for row in records):
        raise ValueError("No valid measured physical costs")
    return case, records


def nondominated(options):
    # An arm with more cost for no additional completed assignments is never selected.
    value_by_size = {}
    for ticks, value in options:
        value_by_size[ticks] = max(value_by_size.get(ticks, 0), value)
    best = 0
    kept = []
    for ticks, value in sorted(value_by_size.items()):
        if value > best:
            kept.append((ticks, value))
            best = value
    return kept


def dp(options, maximum):
    """Optimal unbounded combinations on a conservative integer time grid."""
    values = array("Q", [0]) * (maximum + 1)
    for weight, reward in options:
        for capacity in range(weight, maximum + 1):
            values[capacity] = max(values[capacity], values[capacity - weight] + reward)
    return values


def simulate(windows, physical, margins, tick_ms):
    durations = {name: [1000 * (right - left) for left, right in group] for name, group in windows.items()}
    limit = floor(max((d for group in durations.values() for d in group), default=0) / tick_ms)
    result = {}
    for tier in COSTS:
        comparisons = {}
        for mode in (*MODES, "any_eligible_arm"):
            chosen = [row for row in physical if row["mode"] == mode or mode == "any_eligible_arm"]
            options = nondominated((max(1, ceil(row["p95_ms"][tier] / tick_ms)), row["assignments"]) for row in chosen)
            if not options:
                continue
            throughput_upper = max(row["assignments"] / row["p95_ms"][tier] for row in chosen)
            values = dp(options, limit)
            scenario = {}
            for name, group in durations.items():
                cells = {}
                for margin in margins:
                    capacity = [max(0, width - margin) for width in group]
                    used = [values[floor(width / tick_ms)] for width in capacity]
                    cells[str(margin)] = {
                        "idle_ms_after_margin": sum(capacity), "windows_with_a_complete_quantum": sum(value > 0 for value in used),
                        "fragmented_assignment_capacity": sum(used),
                        "pooled_continuous_assignment_upper_bound": floor(sum(capacity) * throughput_upper),
                    }
                scenario[name] = cells
            comparisons[mode] = scenario
        result[tier] = comparisons
    return result


def render_report(path, result):
    lines = ["# Decode idle measured-cost oracle", ""]
    if "costs" not in result:
        lines += [f"**{result['evidence']}.** {result['reason']}"]
        if diagnostic := result.get("diagnostic"):
            errors = ", ".join(f"{message} ({count})" for message, count in diagnostic["profile_errors"].items())
            lines += ["", f"The profile recorded {errors}."]
            if (maximum := diagnostic["observer"]["max_abs_change_pct"]) is not None:
                lines += [f"The maximum paired Observer change was {maximum:.2f}% against the 5% guard."]
            lines += ["",
                      "| Collector | Exported kernels | Dropped | Invalid |",
                      "|---|---:|---:|---:|"]
            for role, counts in diagnostic["collector_reported"].items():
                lines.append(f"| {role} | {counts['exported']:,} | {counts['dropped']:,} | {counts['invalid']:,} |")
            lines += ["", "The oracle requires complete Native D request lifetimes and matched output sequences. "
                      "The separate N128 run contributes no windows. All work-budget and scheduling estimates remain unmeasured."]
    else:
        qualified = result["evidence"] == "OFFLINE_ORACLE"
        lines += [
            ("**OFFLINE_ORACLE with unlimited ready work.**" if qualified else
             "**DIAGNOSTIC OFFLINE_ORACLE with unlimited ready work on a profile-perturbed trace.**") + " "
            "N64 supplies observed eligibility intervals. "
            "Physical trials supply costs and original route assignments for one matched layer-0 geometry. "
            "The result is an optimistic capacity bound within that fixed-cost model. "
            "Future D slack and end-to-end TTFT remain unmeasured in this analysis.", "",
            f"N64 Observer maximum paired change was {result['observer']['max_abs_change_pct']:.2f}% "
            f"with a {result['observer']['status']} verdict at 5%. "
            f"The input was {result['input_tokens']:,} tokens at offered QPS {result['offered_qps']:.3f}. "
            f"Both kernel collectors are lossless and cover the {result['roi_duration_s']:.3f} s ROI. "
            "The D HTTP envelope excludes live submitted requests across KV import and decode. The kernel-only "
            "collector gives no independent native DMA coverage. Sampled P capacity wait is a retrospective proxy for demand. "
            "The separate N128 run contributes no timing windows or transfer intervals.",
            "",
            "| Retrospective D eligibility | Windows | Total ms | With P kernels, ms |",
            "|---|---:|---:|---:|",
        ]
        for label, row in result["windows"].items():
            lines.append(f"| {label.replace('_', ' ')} | {row['windows']:,} | {row['total_ms']:.1f} | "
                         f"{row['overlap_with_observed_P_kernels_ms']:.1f} |")
        lines += ["", "| Cost model for kernel-idle, HTTP-free D | Arm | 0 ms reserve | 0.5 ms reserve | 2 ms reserve |",
                  "|---|---|---:|---:|---:|"]
        for cost, modes in result["costs"].items():
            for mode, scenarios in modes.items():
                selected = scenarios["kernel_idle_and_http_free"]
                values = [selected[margin]["fragmented_assignment_capacity"] for margin in ("0.0", "0.5", "2.0")]
                lines.append(f"| {cost.replace('_', ' ')} | {mode.replace('_', ' ')} "
                             f"| {values[0]:,} | {values[1]:,} | {values[2]:,} |")
        lines += [
            "", "Each count is an optimal packing on a 10 μs grid with rounded-up indivisible costs and observed "
            "p95 inputs. Compute-only charges D expert execution. The peer tier adds both transfer directions. "
            "The full path also charges the measured P pack and join, including time spent waiting on the P branch. "
            "Every window pays its own reserve. The P-wait sensitivity and continuous pooled bounds are in "
            "the machine-readable output.", "",
            "Time rounding can slightly reduce the achievable count on the virtual grid. Runtime scheduling, dynamic "
            "plan construction, task availability, and attribution of removed work to an actual P request remain unmeasured.",
        ]
    if result.get("physical_source"):
        lines += [
            "", "## Reproduction", "", "~~~bash",
            "python -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.idle_oracle \\",
            f"  --epoch {quote(result['trace_epoch'])} --physical {quote(result['physical_source'])} \\",
            f"  --physical-workload {quote(result['physical_workload'])} \\",
            "  --out /tmp/moe-idle-oracle-replay.json --report /tmp/moe-idle-oracle-replay.md",
            "~~~",
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch", type=Path, required=True)
    parser.add_argument("--profile-label")
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--physical-workload", default="16384x16-n24.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        cohort, roles, gate, paired = source_inputs(args.epoch, args.profile_label)
        windows, overlap = eligible_windows(args.epoch, cohort, roles)
    except (OSError, KeyError, TypeError, ValueError) as error:
        result = {"evidence": "NOT_RUN", "trace_epoch": str(args.epoch), "reason": str(error),
                  "physical_source": str(args.physical),
                  "physical_workload": args.physical_workload,
                  "policy": "Complete lossless N64 P/D intervals and matched Observer controls are required. "
                            "An overhead-only guard failure permits a labeled diagnostic."}
        if getattr(error, "diagnostic", None):
            result["diagnostic"] = error.diagnostic
    else:
        if len(cohort["inputs"]) != 1:
            raise ValueError("Select an observer cohort with a single original input length")
        case, physical = match_physical(read_trials(args.physical), args.physical_workload, cohort["inputs"][0])
        begin, end = cohort["central_roi_mono"]
        result = {
            "evidence": "OFFLINE_ORACLE" if gate["status"] == "PASS" else "DIAGNOSTIC",
            "method": "OFFLINE_ORACLE", "trace_epoch": str(args.epoch), "profile_case": cohort["case"],
            "observer": gate, "roi_duration_s": end - begin, "observed_requests": cohort["count"],
            "input_tokens": cohort["inputs"][0], "offered_qps": cohort["qps"],
            "P_kernel_busy_fraction": roles["P0"]["kernel_busy_fraction"],
            "D_kernel_busy_fraction": roles["D0"]["kernel_busy_fraction"],
            "physical_case": case["source"], "physical_layer": case["layer"],
            "trace_sources": {
                name: {"path": str(Path(row["path"]).relative_to(args.epoch)), "receipt": row["raw_receipt"],
                       "clock": native.receipt(Path(row["path"]).with_suffix(".json")),
                       "copy_capture_available": row["copy_capture_available"]}
                for name, row in roles.items()
            },
            "profile_client_receipts": {name: cohort["raw_receipts"][name]
                                        for name in ("run.json", "requests.jsonl", "queues.jsonl")},
            "paired_run_receipts": {str(path.relative_to(args.epoch)): native.receipt(path) for path in paired},
            "physical_source": str(args.physical),
            "physical_workload": args.physical_workload,
            "physical_costs_receipt": native.receipt(args.physical),
            "physical_costs": physical,
            "oracle_source_receipt": native.receipt(Path(__file__)),
            "quantum_ticks_ms": .01, "deadline_margin_ms": MARGINS_MS,
            "windows": {name: {"windows": len(values), "total_ms": 1000 * native.duration(values),
                               "overlap_with_observed_P_kernels_ms": overlap[name]}
                        for name, values in windows.items()},
            "costs": simulate(windows, physical, MARGINS_MS, .01),
            "scope": "Past complete kernel intervals and unlimited identical ready jobs. P sampled waits are retrospective. "
                     "DMA-free time, safe online D slack, TTFT, tokens/s and goodput remain unmeasured here. "
                     "The packed numbers count original expert route assignments.",
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.report:
        render_report(args.report, result)
    print(result["evidence"], result.get("reason", result.get("profile_case")))


if __name__ == "__main__":
    main()
