"""Reduce native MoE stage calibration, online trials and aligned kernel activity on CPU."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
from statistics import mean

from ..pd_resource_complementary_parallelism import analysis_native as native


WAITING = "vllm:num_requests_waiting"
CAPACITY = "vllm:num_requests_waiting_by_reason:capacity"
DEFERRED = "vllm:num_requests_waiting_by_reason:deferred"
WINDOW_BUDGETS_MS = (5, 10, 25, 50, 100, 150, 250, 500, 750)
COLORS = ("#336F88", "#B85B2A", "#6962A0", "#55834B")


def metric(case, role, name, field="weighted_mean"):
    return native.sample_metric(case, role, name.removeprefix("vllm:"), field)


def gpm(case, role, key):
    return case["gpm"]["devices"].get(role, {}).get("metrics", {}).get(key, {}).get("weighted_mean")


def gaps(intervals, begin, end):
    boundaries = [[begin, begin], *intervals, [end, end]]
    return [(left[1], right[0]) for left, right in zip(boundaries, boundaries[1:]) if left[1] < right[0]]


def sampled_intervals(rows, field, begin, end):
    samples = sorted((row for row in rows if field in row), key=lambda row: row["s"])
    support = [(left["s"], right["s"]) for left, right in zip(samples, samples[1:])]
    positive = [(left["s"], right["s"]) for left, right in zip(samples, samples[1:]) if left[field] > 0]
    return native.union(support, begin, end), native.union(positive, begin, end)


def window_summary(intervals, width):
    windows = [1000 * (right - left) for left, right in intervals]
    total = sum(windows)
    return {
        "count": len(windows), "total_ms": total, "roi_fraction": total / (1000 * width),
        "p50_ms": native.quantile(windows, .5), "p95_ms": native.quantile(windows, .95),
        "max_ms": max(windows, default=None),
        "min_duration_ms": {str(budget): sum(window >= budget for window in windows)
                            for budget in WINDOW_BUDGETS_MS},
    }


def nixl_observation(root, case, client):
    path = root / Path(case["path"]).parent / f"{case['case']}_nixl_reads.jsonl"
    sidecar = path.with_suffix(".json")
    if not path.exists() and not sidecar.exists():
        return None
    summary = {"whole_cohort_accounted": False, "paired_requests": 0, "read_operations": 0,
               "receipts": {str(p.relative_to(root)): native.receipt(p) for p in (path, sidecar) if p.is_file()},
               "scope": "Native outstanding READ enclosure from host post to first observed DONE. The complement "
                        "excludes accounted native READs only. get_finished return is a D worker readiness witness."}
    try:
        observer = native.read_json(sidecar)
        records = native.read_jsonl(path)
        client = sorted(client, key=lambda row: row["arrival"])
        unique_arrivals = len({row["arrival"] for row in client}) == len(client)
        summary.update(expected_requests=len(client), observed_rows=len(records))
        no_loss_fields = ("tracked_requests", "tracked_handles", "tracked_read_rows", "buffered_request_rows",
                          "dropped_inflight_reads", "dropped_buffered_requests")
        lossless = all(observer.get(field) == 0 for field in no_loss_fields)
        summary["observer_no_drops_or_inflight"] = lossless
        if (not observer.get("enabled") or not lossless or not unique_arrivals or len(client) != case["count"]
                or observer.get("written_request_rows") != len(records)):
            raise ValueError("incomplete observer receipt or invalid client cohort")
        contract = re.compile(r"cmpl-pd-study-([0-9]+):D-0(?:-[0-9a-f]{8})?")
        paired = set()
        enclosures, ready_ages, ready_after_done, uncertainty, transfer_telemetry = [], [], [], [], []
        for record in records:
            match = contract.fullmatch(record["request_id"])
            if not match or not 0 <= (index := int(match[1])) < len(client) or index in paired:
                continue
            request = client[index]
            ready = record.get("worker_kv_ready_observed_ns")
            if (not ready or record.get("native_failures") or record.get("dropped_reads") or request["status"] != "OK"
                    or not record["reads"] or not request.get("remote_block_groups")):
                continue
            submit = request["d_submit"] * 1e9
            finish = request["finish"] * 1e9
            if not observer["installed_ns"] <= submit <= ready <= finish:
                continue
            windows, lower_upper_widths, telemetry = [], [], []
            for read in record["reads"]:
                start, finish_bound = read.get("possible_read_enclosure_ns") or (None, None)
                lower = read.get("completion_lower_bound_ns")
                if (start is None or finish_bound is None or lower is None or not submit <= start <= lower <= finish_bound <= ready
                        or start != read["post_begin_ns"] or finish_bound != read["completion_upper_bound_ns"]):
                    break
                windows.append((start, finish_bound))
                lower_upper_widths.append((finish_bound - lower) / 1e6)
                if details := read.get("native_telemetry"):
                    telemetry.append(details)
            if len(windows) != len(record["reads"]):
                continue
            paired.add(index)
            enclosures.extend((left / 1e9, right / 1e9) for left, right in windows)
            ready_ages.append((ready - min(left for left, _ in windows)) / 1e6)
            ready_after_done.append((ready - max(right for _, right in windows)) / 1e6)
            uncertainty.extend(lower_upper_widths)
            transfer_telemetry.extend(telemetry)
        complete = len(paired) == len(records) == len(client) > 0
        summary.update(whole_cohort_accounted=complete, paired_requests=len(paired), read_operations=len(enclosures),
                       first_post_to_worker_ready_p95_ms=native.quantile(ready_ages, .95),
                       observed_done_to_worker_ready_p95_ms=native.quantile(ready_after_done, .95),
                       read_completion_bracket_p95_ms=native.quantile(uncertainty, .95),
                       native_telemetry_reads=len(transfer_telemetry),
                       native_telemetry_bytes=sum(item["bytes"] for item in transfer_telemetry))
        if complete:
            summary["enclosures"] = enclosures
        return summary
    except (OSError, ValueError, KeyError, TypeError) as error:
        summary["issue"] = str(error)
        return summary


def idle_windows(root, case, p_active, d_active, enclosures):
    begin, end = case["central_roi_mono"]
    case_dir = root / case["path"]
    requests = native.read_jsonl(case_dir / "requests.jsonl")
    width = end - begin
    d_idle = gaps(d_active, begin, end)
    p_busy_d_idle = native.intersection(p_active, d_idle)
    categories = {"D kernel idle": d_idle}
    timeline = {"P kernel": p_active, "D kernel": d_active, "P kernel and D kernel idle": p_busy_d_idle}
    lifecycle_complete = (len(requests) == case["count"] and all(row["status"] == "OK"
                          and "d_submit" in row and "finish" in row for row in requests))
    result = {"duration_s": width, "request_lifecycle_complete": lifecycle_complete,
              "both_kernel_busy_fraction": native.duration(native.intersection(p_active, d_active)) / width,
              "p_busy_and_d_kernel_idle_fraction": native.duration(p_busy_d_idle) / width}
    if lifecycle_complete:
        d_busy_http = native.union([(row["d_submit"], row["finish"]) for row in requests], begin, end)
        d_proxy_free = native.intersection(d_idle, gaps(d_busy_http, begin, end))
        p_samples = [row for row in native.read_jsonl(case_dir / "queues.jsonl") if row["rank"] == "P0"]
        support, p_backlog = sampled_intervals(p_samples, WAITING, begin, end)
        cap_support, p_capacity = sampled_intervals(p_samples, CAPACITY, begin, end)
        deferred_support, p_deferred = sampled_intervals(p_samples, DEFERRED, begin, end)
        both_supported = native.intersection(cap_support, deferred_support)
        queue_ready_proxy = native.intersection(native.intersection(p_capacity, both_supported), gaps(p_deferred, begin, end))
        categories.update({"D kernel idle and proxy-free": d_proxy_free,
                           "D kernel idle, proxy-free and sampled P waiting": native.intersection(d_proxy_free, p_backlog),
                           "D kernel idle, proxy-free and sampled P capacity wait without deferred work":
                               native.intersection(d_proxy_free, queue_ready_proxy)})
        timeline.update({"D proxy-free kernel idle": d_proxy_free, "P waiting sampled": p_backlog})
        result.update(p_wait_sample_covered_fraction=native.duration(support) / width,
                      p_wait_reason_sample_covered_fraction=native.duration(both_supported) / width,
                      p_busy_and_d_kernel_idle_proxy_free_fraction=
                          native.duration(native.intersection(p_active, d_proxy_free)) / width)
        if enclosures:
            possible = native.union(enclosures, begin, end)
            read_free = native.intersection(d_idle, gaps(possible, begin, end))
            categories["D kernel idle outside measured NIXL READ enclosures"] = read_free
            categories["D kernel idle outside measured NIXL READ enclosures and sampled P waiting"] = (
                native.intersection(read_free, p_backlog))
    # ROI and queue sample endpoints can truncate windows.
    result["windows"] = {label: window_summary(intervals, width) for label, intervals in categories.items()}
    result["joint_bins"] = []
    for index in range(100):
        low, high = begin + width * index / 100, begin + width * (index + 1) / 100
        result["joint_bins"].append({"t_s": (low + high) / 2 - begin,
                                     **{label: native.duration(native.intersection(intervals, [(low, high)])) / (high - low)
                                        for label, intervals in timeline.items()}})
    return result


def expert_classification(name):
    name = name.lower()
    if any(fragment in name for fragment in ("fused_moe_kernel", "grouped_gemm_moe", "fused_experts_kernel")):
        return "Identified expert compute"
    if any(fragment in name for fragment in ("moe_align_block_size", "eplb", "grouped_topk", "fused_topk",
                                               "moe_sum", "moe_permute", "moe_unpermute")):
        return "Identified MoE routing / combine"
    return native.kernel_family(name)


def operator_intervals(csv, trace, begin, end):
    families = defaultdict(list)
    metadata = trace["calibration_and_integrity"]
    for _, name, left, right in native.kernel_activity_events(csv, metadata):
        if left < end and right > begin:
            families[expert_classification(name)].append((max(left, begin), min(right, end)))
    active = native.duration(trace["intervals"])
    merged = {label: native.union(intervals, begin, end) for label, intervals in families.items()}
    results = {}
    for label, intervals in sorted(merged.items()):
        own = native.duration(intervals)
        other = native.union([interval for key, values in merged.items() if key != label for interval in values], begin, end)
        exclusive = own - native.duration(native.intersection(intervals, other))
        results[label] = {
            "union_ms": 1000 * own, "exclusive_union_ms": 1000 * max(0, exclusive),
            "union_over_active": own / active, "events": len(families[label]),
        }
    return results


def read_case(root, path):
    rows = native.read_jsonl(path.with_name("requests.jsonl"))
    meta = native.read_json(path)
    if len(rows) < 2 or max(row["arrival"] for row in rows) <= min(row["arrival"] for row in rows):
        raise ValueError("fewer than two recorded arrivals")
    # A run manifest is normally written last. Protect partial diagnostic reads too.
    if len(rows) != meta["count"]:
        raise ValueError(f"incomplete cohort ({len(rows)}/{meta['count']})")
    return native.summarize(root, path)


def analyze_profile(root, case, cases):
    engine = root / Path(case["path"]).parent
    expected = tuple(case.get("profile_roles") or ("P0", "D0"))
    before, after = native.matched_observer_controls(case, cases)
    gate = native.profile_gate(case, before, after)
    if before is not None and after is not None:
        traces = [row["token_sequences"] for row in (case, before, after)]
        common = traces[0].keys() & traces[1].keys() & traces[2].keys()
        gate["common_success_count"] = len(common)
        gate["common_success_token_exact_count"] = sum(traces[0][key] == traces[1][key] == traces[2][key] for key in common)
    roles, operators, issues = {}, {}, []
    begin, end = case["central_roi_mono"]
    for role in expected:
        eligible = [path for path in sorted((engine / "activity" / role).glob("worker-*.csv"))
                    if path.with_suffix(".json").is_file()]
        if len(eligible) != 1:
            issues.append(f"{role}: expected one matching CUPTI CSV/clock pair, got {len(eligible)}")
            continue
        try:
            csv = eligible[0]
            clock = native.read_json(csv.with_suffix(".json"))
            if clock["returncode"] or clock["dropped"] or clock["invalid"]:
                # The sidecar already disproves completeness. Preserve its receipt without
                # attributing observed kernel unions from a known lossy stream.
                marker_start = clock["clock_start"]["mono_after_ns"] * 1e-9
                marker_stop = clock["clock_end"]["mono_before_ns"] * 1e-9
                trace = {
                    "path": str(csv), "raw_receipt": native.receipt(csv), "calibration_and_integrity": clock,
                    "record_integrity_pass": False, "marker_covers_roi": marker_start <= begin and marker_stop >= end,
                    "kernel_busy_fraction": None, "logical_kernel_count": None,
                }
            else:
                trace = native.read_trace(csv, case, role)
            if "error" in trace:
                issues.append(f"{role}: {trace['error']}")
                continue
            roles[role] = trace
            if trace["record_integrity_pass"] and trace["marker_covers_roi"]:
                operators[role] = operator_intervals(csv, trace, begin, end)
            else:
                clock = trace["calibration_and_integrity"]
                issues.append(f"{role} incomplete record/ROI coverage: {clock['dropped']} dropped, "
                              f"{clock['invalid']} invalid, collector status {clock['returncode']}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            issues.append(f"{role}: {error}")
    integrity = set(roles) == set(expected) and all(row["record_integrity_pass"] for row in roles.values())
    coverage = set(roles) == set(expected) and all(row["marker_covers_roi"] for row in roles.values())
    qualified = gate["status"] == "PASS" and integrity and coverage
    result = {"path": case["path"], "observer": gate, "integrity_pass": integrity, "roi_covered": coverage,
              "evidence": "TRACE_ANALYSIS" if qualified else ("DIAGNOSTIC" if roles else "NOT_RUN"),
              "load_qps": case["qps"], "count": case["count"], "inputs": case["inputs"],
              "outputs": case["output_contract"], "window": [begin, end], "roles": {}, "issues": issues}
    client = native.read_jsonl(root / case["path"] / "requests.jsonl")
    result["failures_before_d_submit"] = sum(row["status"] != "OK" and "d_submit" not in row for row in client)
    nixl = nixl_observation(root, case, client)
    enclosures = nixl.pop("enclosures", []) if nixl else []
    if enclosures:
        nixl["read_possible_enclosure_fraction_of_roi"] = native.duration(native.union(enclosures, begin, end)) / (end - begin)
    result["nixl_observation"] = nixl
    if {"P0", "D0"} <= set(roles) and integrity and coverage and case["complete_contract"]:
        result["idle"] = idle_windows(root, case, roles["P0"]["intervals"], roles["D0"]["intervals"], enclosures)
    for role, trace in roles.items():
        clock = trace["calibration_and_integrity"]
        result["roles"][role] = {
            "kernel_busy": trace["kernel_busy_fraction"] if role in operators else None,
            "kernel_count": trace["logical_kernel_count"],
            "csv_path": str(Path(trace["path"]).relative_to(root)), "csv_receipt": trace["raw_receipt"],
            "clock_receipt": native.receipt(Path(trace["path"]).with_suffix(".json")),
            "counter_drops": clock["dropped"], "exported_kernel_count": clock["exported"],
            "clock_bracket_ns": {boundary: clock[f"clock_{boundary}"]["mono_after_ns"]
                                 - clock[f"clock_{boundary}"]["mono_before_ns"] for boundary in ("start", "end")},
            "top_kernels_event_sum_ms": trace["top_kernel_names_by_event_sum_ms"] if role in operators else [],
            "operators": operators.get(role, {}),
        }
    return result


def same_reference(case, reference):
    fields = ("model", "inputs", "p_tp", "cache_gib_per_device", "apc", "chunked")
    return all(case.get(key) == reference.get(key) for key in fields)


def reference_for(case, references, match_batch):
    matches = [ref for ref in references if same_reference(case, ref)
               and (not match_batch or ref["batch_tokens"] == case["batch_tokens"])]
    # Fixed-shape runs match exact lengths. A varying cohort also needs the same frozen prompt set.
    if len(case["inputs"]) > 1:
        matches = [ref for ref in matches if ref["trace_sha256"] == case["trace_sha256"]]
    return max(matches, key=lambda ref: ref["prompt_tokens_per_s"], default=None)


def summarize_decode(root, path):
    repeats = defaultdict(list)
    for row in native.read_json(path):
        repeats[row["batch"]].append(row)
    summary = []
    for batch, rows in sorted(repeats.items()):
        requests = [request for row in rows for request in row["requests"]]
        spans = [max(request["last"] for request in row["requests"]) - row["start"] for row in rows]
        trace_hashes = sorted({row["source_sha256"] for row in rows})
        summary.append({"path": str(path.relative_to(root)), "batch": batch, "repeats": len(rows),
                        "inputs": sorted({request["input"] for request in requests}),
                        "outputs": sorted({request["output"] for request in requests}),
                        "decoded": len(requests), "qualified": sum(request["decode_slo"] for request in requests),
                        "transferred_prompt_tokens": sum(request["imported_prompt_tokens"] for request in requests),
                        "finite_request_rate": len(requests) / sum(spans), "source_sha256": trace_hashes,
                        "tpot_p95_ms": native.quantile([request["tpot_ms"] for request in requests], .95),
                        "itl_p99_ms": native.quantile([gap for request in requests for gap in request["itl_ms"]], .99),
                        "receipt": native.receipt(path)})
    return summary


def case_fields(row, references, profile):
    fields = ("path", "case", "mode", "model", "inputs", "output_contract", "count", "logged", "ok", "failed", "batch_tokens",
              "cache_gib_per_device", "qps", "realized_arrival_qps", "profiled", "shape_observed", "natural", "trace_sha256",
              "deflect_at", "deflected_count", "prefix_fraction",
              "gpu_budget", "complete_contract", "slo", "offered_span_s", "drain_s", "request_throughput", "prompt_tokens_per_s",
              "p_completion_roi_tokens_per_s", "central_roi_mono", "ttft_ms_p95", "tpot_ms_p95", "itl_ms_p99", "max_itl_ms",
              "e2e_ms_p95", "decode_slo_ok", "slo_ok", "goodput", "raw_receipts", "native_transfer_bytes",
              "native_transfer_count", "mean_nixl_xfer_ms", "mean_nixl_post_ms", "transferred_prompt_tokens",
              "grouped_sse_events", "mean_ttft_host_segments_ms", "p_preemptions", "d_preemptions")
    result = {key: row.get(key) for key in fields}
    result["evidence"] = "DIAGNOSTIC" if row["profiled"] or row["shape_observed"] else "MEASURED_ONLINE"
    if profile is not None:
        result["evidence"] = profile["evidence"]
    if row["mode"] not in ("pd", "prefill"):
        return result
    role = "PREF0" if row["mode"] == "prefill" else "P0"
    for key, source in (("p_wait", WAITING), ("p_capacity_wait", CAPACITY), ("p_deferred_wait", DEFERRED)):
        result[key] = {"mean": metric(row, role, source), "max": metric(row, role, source, "max_sample"),
                       "positive_fraction": metric(row, role, source, "positive_fraction")}
    for key in ("sm_util_pct", "tensor_util_pct", "dram_bw_pct", "nvlink_rx_mib_s", "nvlink_tx_mib_s"):
        result[key] = {"P": gpm(row, role, key), "D": gpm(row, "D0", key)}
    if row["mode"] == "prefill":
        return result
    result["d_capacity_wait_max"] = metric(row, "D0", CAPACITY, "max_sample")
    result["d_deferred_wait_max"] = metric(row, "D0", DEFERRED, "max_sample")
    if row.get("deflect_at") or row.get("prefix_fraction") is not None:
        return result
    for label, match_batch in (("matched_batch", True), ("best", False)):
        ref = reference_for(row, references, match_batch)
        rate = row.get("p_completion_roi_tokens_per_s")
        result[f"p_reference_{label}"] = ({"path": ref["path"], "input_tokens_s": ref["prompt_tokens_per_s"],
                                            "p_roi_over_finite_ref": rate / ref["prompt_tokens_per_s"]}
                                           if ref and rate is not None else None)
    p_ref = result.get("p_reference_best")
    roles = profile["roles"] if profile else {}
    result["gate_components"] = {
        "observer_qualified": profile["evidence"] == "TRACE_ANALYSIS" if profile else None,
        "p_kernel_busy_ge_80pct": roles["P0"]["kernel_busy"] >= .8 if roles.get("P0", {}).get("kernel_busy") is not None else None,
        "d_kernel_busy_le_30pct": roles["D0"]["kernel_busy"] <= .3 if roles.get("D0", {}).get("kernel_busy") is not None else None,
        "p_roi_ge_85pct_fastest_finite_p_reference": p_ref["p_roi_over_finite_ref"] >= .85 if p_ref else None,
        "p_sampled_capacity_backlog": result["p_capacity_wait"]["max"] > 0
            if result["p_capacity_wait"]["max"] is not None else None,
        "no_sampled_d_capacity_wait": result["d_capacity_wait_max"] == 0
            if result["d_capacity_wait_max"] is not None else None,
        "decode_slo_ge_95pct": row["decode_slo_ok"] >= .95 * row["count"],
        "p_compute_ready_directly_observed": None,
        "d_admission_or_transfer_credit_bottleneck_excluded": None,
        "deadline_safe_d_useful_work": None,
    }
    return result


def scheduler_geometry(root, case, cases):
    path = root / case["path"] / "shapes.json"
    roles = native.shape_roles(path, *case["central_roi_mono"])
    gate = native.profile_gate(case, *native.matched_observer_controls(case, cases))
    covered = {"P0", "D0"} <= set(roles) and all(role["roi_samples"] for role in roles.values())
    geometry = []
    for name, role in roles.items():
        batches, query_rows, kv_rows = [], [], []
        for entry in role["schedule_geometry"]:
            batches += [len(entry["query_rows"])] * entry["samples"]
            query_rows += [sum(entry["query_rows"])] * entry["samples"]
            kv_rows += [sum(entry["kv_rows"])] * entry["samples"]
        geometry.append({"role": name, "roi_samples": role["roi_samples"], "stride": role["observer_stride"],
                         "batch_sizes_observed": sorted(set(batches)), "query_rows_observed": sorted(set(query_rows)),
                         "kv_rows_p50": native.quantile(kv_rows, .5), "kv_rows_p95": native.quantile(kv_rows, .95)})
    return {"path": case["path"], "evidence": "TRACE_ANALYSIS" if covered and gate["status"] == "PASS" else "DIAGNOSTIC",
            "geometry": geometry, "observer": gate, "receipt": native.receipt(path)}


def collect(root):
    cases, errors, decode = {}, {}, []
    for path in sorted(root.glob("*/online/*/run.json")):
        try:
            row = read_case(root, path)
            cases[row["path"]] = row
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
            errors[str(path.relative_to(root))] = str(error)
    for path in sorted(root.glob("*/online/*_decode_calibration.json")):
        try:
            decode.extend(summarize_decode(root, path))
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
            errors[str(path.relative_to(root))] = str(error)
    profiles = {path: analyze_profile(root, case, cases) for path, case in cases.items()
                if case["profiled"] and case.get("profiler") == "cupti_kernel_only"}
    shapes = []
    for path, case in cases.items():
        if not case["shape_observed"]:
            continue
        try:
            shapes.append(scheduler_geometry(root, case, cases))
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors[str(Path(path) / "shapes.json")] = str(error)
    references = [case for case in cases.values() if case["mode"] == "prefill" and case["complete_contract"]
                  and case["failed"] == 0 and not case["profiled"] and not case["shape_observed"]]
    evidence = [case_fields(case, references, profiles.get(case["path"])) for case in cases.values()]
    return {"cases": evidence, "profiles": list(profiles.values()), "decode_calibration": decode,
            "scheduler_geometry": shapes, "incomplete_or_unreadable": errors}


def fmt(value, decimals=2):
    return "—" if value is None else f"{value:.{decimals}f}"


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def window_time(value):
    if value is None:
        return "—"
    return f"{1000 * value:.3f} µs" if value < .1 else f"{value:.2f} ms"


def shape(values):
    if not values:
        return "—"
    return str(values[0]) if len(values) == 1 else f"{len(values)} lengths ({values[0]}–{values[-1]})"


def render_figures(evidence, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "svg.hashsalt": "moe-pd-native-motivation", "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    paths = defaultdict(list)

    def save(fig, name):
        fig.savefig(out / name, bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)

    sweep = [row for row in evidence["cases"] if row["path"].startswith("pd-sweep/")
             and row["evidence"] == "MEASURED_ONLINE" and row["output_contract"] == [16]
             and row.get("gate_components") and row["sm_util_pct"]["P"] is not None
             and row["sm_util_pct"]["D"] is not None]
    groups = defaultdict(list)
    for row in sweep:
        label = str(row["inputs"][0]) if len(row["inputs"]) == 1 else "Natural varied"
        groups[label].append(row)
    if groups:
        longest = max(map(len, groups.values()))
        fig, ax = plt.subplots(figsize=(max(6.5, longest * 1.55), 1.25 + .69 * len(groups)))
        for index, (label, rows) in enumerate(groups.items()):
            for load, row in enumerate(sorted(rows, key=lambda case: case["qps"])):
                metrics = row["sm_util_pct"]
                passed = row["decode_slo_ok"] >= .95 * row["count"]
                tail = "pass" if passed else "fail"
                draw = "#DFECDC" if passed else "#F9E2DA"
                ax.text(load, index, f"{row['qps']:g} req/s\nP {metrics['P']:.0f}% / D {metrics['D']:.0f}%\nDecode {tail}",
                        ha="center", va="center", bbox={"boxstyle": "round,pad=.32", "facecolor": draw, "edgecolor": "none"})
        ax.set(xlim=(-.6, longest - .4), ylim=(len(groups) - .45, -.65), xticks=[],
               yticks=list(range(len(groups))), yticklabels=list(groups), ylabel="Input tokens",
               title="Native MoE PD sweep | unprofiled NVML SM activity")
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        save(fig, "native_pd_operating_grid.svg")
        paths["motivation"].append("native_pd_operating_grid.svg")

    for index, profile in enumerate(evidence["profiles"], 1):
        category = profile["evidence"]
        title = f"{profile['load_qps']:g} req/s · N{profile['count']} · {category}"
        if idle := profile.get("idle"):
            fig, axes = plt.subplots(2, 1, figsize=(9.8, 5), constrained_layout=True)
            bins = idle["joint_bins"]
            axis = axes[0]
            for key, color in zip((key for key in bins[0] if key != "t_s"), (*COLORS, "#495260")):
                axis.plot([row["t_s"] for row in bins], [100 * row[key] for row in bins], label=key, color=color, lw=1.5)
            axis.set(title=f"Same central window: {title}", ylabel="Time per bin (%)", xlabel="Offset in ROI (s)", ylim=(-3, 106))
            axis.legend(loc="lower right", ncol=2, fontsize=8)
            axis = axes[1]
            for (key, stats), color in zip(idle["windows"].items(), (*COLORS, "#495260", "#AE5684")):
                counts = stats["min_duration_ms"]
                axis.plot([int(ms) for ms in counts], list(counts.values()), label=key, marker="o", lw=1.5, color=color)
            axis.set(xlabel="Minimum window duration (ms)", ylabel="Window count", xscale="log")
            axis.set_xticks(WINDOW_BUDGETS_MS, labels=WINDOW_BUDGETS_MS)
            axis.legend(loc="upper right", fontsize=7.5)
            name = f"joint_idle_{index}.svg"
            save(fig, name)
            paths["motivation"].append(name)
        valid_roles = {role: stats for role, stats in profile["roles"].items() if stats["operators"]}
        if not valid_roles:
            continue
        fig, axes = plt.subplots(len(valid_roles), 1, figsize=(9.2, 2.5 * len(valid_roles)), squeeze=False,
                                 constrained_layout=True, sharex=True)
        for axis, (role, stats) in zip(axes[:, 0], valid_roles.items()):
            operators = sorted(stats["operators"].items(), key=lambda item: item[1]["union_over_active"])[-9:]
            axis.barh([key for key, _ in operators], [100 * value["union_over_active"] for _, value in operators], color=COLORS[0])
            axis.set(title=f"{role} | {title}", xlim=(0, 100))
        axes[-1, 0].set_xlabel("Own kernel-family union / all active-kernel time (%)")
        name = f"operator_unions_{index}.svg"
        save(fig, name)
        paths["operators"].append(name)
    return paths


def tables_header(columns):
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]


def line(*cells):
    return "| " + " | ".join(str(cell).replace("|", "/") for cell in cells) + " |"


def write_reports(evidence, reports, out, figures):
    artifact = Path(os.path.relpath(out, reports)).as_posix()
    reproduce = (
        "`python -m poc_flashvep.moe_pd_prefill_heavy_idle_compute_discovery.motivation "
        "--raw-root ../h200_moe_idle_runs --out "
        "poc_flashvep/moe_pd_prefill_heavy_idle_compute_discovery/results/motivation --reports poc_flashvep/reports`"
    )
    evidence_link = f"[요약 JSON 및 원시 자료 SHA-256]({artifact}/native_motivation.json)"
    motivation = [
        "# H200 Qwen3-30B-A3B의 Prefill-heavy PD Motivation", "",
        "모델은 Qwen3-30B-A3B BF16이다. Native 1P/1D는 각 GPU에 독립된 모델 복제본을 두고 NIXL로 Prefix KV를 전달한다. 요청 도착은 고정 seed의 open-loop Poisson이며, 측정 구간은 첫/마지막 예정 도착에서 양쪽 `min(2초, 도착 구간의 10%)`를 제외한 중앙 구간이다. Prompt 완료율과 커널·SM·대기 추정은 이 구간을 사용한다. 아래 finite req/s는 첫 도착부터 마지막 완료까지의 평균이다.", "",
        "## P와 D 독립 서비스 보정", "",
        "P는 높은 offered load의 독립 cohort에서 실제 KV를 생성하고 내부 first-token을 반환한다. 실행마다 P 토큰 처리율 최댓값을 부하 설정에 사용했다. 이 P-only HTTP probe는 별도 NIXL 소비자를 포함하지 않는다. D는 P가 미리 생성한 유효 KV를 NIXL로 불러오고 fixed output을 생성한다. D req/s는 제출부터 각 batch의 마지막 token까지이며 KV import 비용이 포함된다. 두 값은 유한 cohort 기준이며 P 포화 및 지속 가능 처리량은 별도 검증이 필요하다.", "",
        *tables_header(("P 실행", "Input", "B", "QPS", "OK", "Finite req/s", "Finite in tok/s", "ROI in tok/s")),
    ]
    for row in evidence["cases"]:
        if row["mode"] == "prefill" and row["evidence"] == "MEASURED_ONLINE":
            motivation.append(line(row["path"], shape(row["inputs"]), row["batch_tokens"], f"{row['qps']:g}",
                                   f"{row['ok']}/{row['count']}", fmt(row["request_throughput"]),
                                   fmt(row["prompt_tokens_per_s"], 0), fmt(row["p_completion_roi_tokens_per_s"], 0)))
    if not any(row["mode"] == "prefill" for row in evidence["cases"]):
        motivation.append(line("NOT_RUN", "—", "—", "—", "—", "—", "—", "—"))
    motivation.extend(["", *tables_header(("D 실행", "Input/Output", "Batch × 반복", "Decode SLO", "Finite req/s", "TPOT p95 ms", "ITL p99 ms"))])
    for row in evidence["decode_calibration"]:
        motivation.append(line(row["path"], f"{shape(row['inputs'])}/{shape(row['outputs'])}", f"{row['batch']} × {row['repeats']}",
                               f"{row['qualified']}/{row['decoded']}", fmt(row["finite_request_rate"]),
                               fmt(row["tpot_p95_ms"]), fmt(row["itl_p99_ms"])))
    if not evidence["decode_calibration"]:
        motivation.append(line("NOT_RUN", "—", "—", "—", "—", "—", "—"))
    motivation.extend(["", "## Native PD operating region", "",
        "P의 `capacity`는 scheduler가 게시한 실행 용량 대기이고, `deferred`에는 전송·blocked 상태 등이 포함될 수 있다. 수치는 관측 표본의 시간 가중 평균이다. P compute-ready event와 P를 되막는 D transfer credit을 직접 식별하지 못한 경우 그 조건은 미확인으로 남긴다. NIXL byte와 sampler 증거는 요약 JSON에서 각각 확인할 수 있다. Decode SLO는 각 요청의 TPOT ≤33 ms 및 모든 관측 ITL ≤34 ms를 사용한다. SSE 이벤트로 여러 token이 함께 들어온 횟수는 요약 JSON에 기록했다. 실행 이름 `natural_*`의 입력은 원래 문서를 사용하고 출력은 Fixed16이다.", "",
        *tables_header(("Native PD 실행", "Input/Output", "QPS", "OK", "P/D SM%", "P cap./deferred 대기 평균", "D cap. 최대", "P ROI / 최선 독립 P", "Decode SLO", "증거")),
    ])
    native_pd = [row for row in evidence["cases"] if row["mode"] == "pd" and row.get("gate_components") and not row["shape_observed"]]
    for row in native_pd:
        cap_reference = row.get("p_reference_best") or {}
        motivation.append(line(row["path"], f"{shape(row['inputs'])}/{shape(row['output_contract'])}", f"{row['qps']:g}",
                               f"{row['ok']}/{row['count']}", f"{fmt(row['sm_util_pct']['P'])}/{fmt(row['sm_util_pct']['D'])}",
                               f"{fmt(row['p_capacity_wait']['mean'])}/{fmt(row['p_deferred_wait']['mean'])}", fmt(row["d_capacity_wait_max"], 0),
                               percent(cap_reference.get("p_roi_over_finite_ref")), f"{row['decode_slo_ok']}/{row['count']}", row["evidence"]))
    if not native_pd:
        motivation.append(line("NOT_RUN", "—", "—", "—", "—", "—", "—", "—", "—", "—"))
    load_controls = [row for row in native_pd if row["case"] in ("steady_16k", "stress_16k")]
    if load_controls:
        p_reference = load_controls[0].get("p_reference_best") or {}
        p_reference_rate = next((row["request_throughput"] for row in evidence["cases"]
                                 if row["path"] == p_reference.get("path")), None)
        motivation.extend(["", "## 저부하 대조와 Offered Overload", "",
            f"독립 P reference는 {fmt(p_reference_rate, 3)} req/s였다. 각 cohort는 유한하며, 완료율은 마지막 요청의 drain을 포함한다. 지속 가능 처리량은 추가 검증이 필요하다.", "",
            *tables_header(("실행", "Offered / realized arrival req/s", "Finite 완료 req/s", "P cap. 대기 평균/최대", "TTFT p95 ms", "Decode SLO")),
        ])
        for row in load_controls:
            waiting = row["p_capacity_wait"]
            motivation.append(line(row["case"], f"{fmt(row['qps'], 3)}/{fmt(row['realized_arrival_qps'], 3)}",
                                   fmt(row["request_throughput"], 3), f"{fmt(waiting['mean'], 3)}/{fmt(waiting['max'], 0)}",
                                   fmt(row["ttft_ms_p95"]), f"{row['decode_slo_ok']}/{row['count']}"))
    motivation.extend(["", "## 동일 구간 CUPTI 계측과 D Idle", "",
        "Kernel-only CUPTI의 worker clock affine alignment, record integrity, ROI coverage를 검사했다. 같은 prompt SHA·load·configuration·output token sequence의 Clean–Profile–Clean에서 TTFT p95, TPOT p95, ITL p99 및 완료 throughput의 세 쌍 최대 절대 변화가 5% 이하일 때 `TRACE_ANALYSIS`를 부여한다. CUPTI kernel-idle은 NIXL DMA, engine readiness 또는 물리적으로 사용할 수 있는 작업 시간을 확정하지 않는다. Proxy-free는 실제 D HTTP 제출부터 응답 종료까지의 interval을 뺀다. P waiting 조건은 표본을 이전 값으로 유지한 추정이며 양 끝에서 window가 잘릴 수 있다.", "",
        *tables_header(("프로파일", "Observer 최대 변화", "기록/ROI", "P/D kernel busy", "P kernel ∩ D idle", "P kernel ∩ D idle & proxy-free", "증거")),
    ])
    for profile in evidence["profiles"]:
        idle = profile.get("idle") or {}
        role_busy = [percent(profile["roles"].get(role, {}).get("kernel_busy")) for role in ("P0", "D0")]
        motivation.append(line(profile["path"], f"{profile['observer']['status']} / {fmt(profile['observer']['max_abs_change_pct'])}%",
                               f"{profile['integrity_pass']}/{profile['roi_covered']}", "/".join(role_busy),
                               percent(idle.get("p_busy_and_d_kernel_idle_fraction")),
                               percent(idle.get("p_busy_and_d_kernel_idle_proxy_free_fraction")), profile["evidence"]))
    if not evidence["profiles"]:
        motivation.append(line("NOT_RUN", "—", "—", "—", "—", "—", "—"))
    for profile in evidence["profiles"]:
        motivation.extend(["", f"`{profile['path']}` · {profile['evidence']}"])
        if idle := profile.get("idle"):
            motivation.extend(["", *tables_header(("D idle 범주", "Windows", "ROI 시간", "p50/p95/max", "≥50/100/250/500ms"))])
            for label, item in idle["windows"].items():
                motivation.append(line(label, item["count"], percent(item["roi_fraction"]),
                                       " / ".join(window_time(item[key]) for key in ("p50_ms", "p95_ms", "max_ms")),
                                       "/".join(str(item["min_duration_ms"][key]) for key in ("50", "100", "250", "500"))))
            motivation.extend(["", f"같은 {idle['duration_s']:.3f}초 중앙 구간에서 P와 D 커널이 동시에 실행된 비율은 "
                               f"{percent(idle['both_kernel_busy_fraction'])}이었다."])
            if idle["request_lifecycle_complete"]:
                motivation.extend(["", f"P queue 표본 coverage {percent(idle['p_wait_sample_covered_fraction'])}. "
                                   f"Queue reason coverage {percent(idle['p_wait_reason_sample_covered_fraction'])}."])
            else:
                motivation.extend(["", "실패 요청이 포함되어 전체 request lifecycle, proxy-free·P-backlog 조건부 window, "
                                   "Decode deadline 및 사용 가능한 작업 시간은 확인할 수 없다."])
                if not profile["nixl_observation"]:
                    motivation.append("이 epoch에는 NIXL READ 계측이 없다.")
        observer = profile["observer"]
        if observer.get("all_requests_ok") is False and observer.get("common_success_count") is not None:
            motivation.extend(["", f"D 제출 전 실패 {profile['failures_before_d_submit']}건. 세 arm 모두 성공한 "
                               f"{observer['common_success_count']}건 중 전체 출력 토큰이 일치한 요청은 "
                               f"{observer['common_success_token_exact_count']}건이었다."])
        if profile["issues"]:
            motivation.extend(["", "원본 계측 상태 " + ", ".join(f"`{issue}`" for issue in profile["issues"]) + "."])
        if nixl := profile.get("nixl_observation"):
            motivation.extend(["", f"NIXL READ cohort join {nixl['paired_requests']}/{nixl.get('expected_requests', '—')}, "
                f"{nixl['read_operations']}개 operation. 전체 계정 완료 {nixl['whole_cohort_accounted']}. "
                f"READ 가능 구간 union {percent(nixl.get('read_possible_enclosure_fraction_of_roi'))}. "
                f"D worker KV-ready까지 첫 post 기준 p95 {fmt(nixl.get('first_post_to_worker_ready_p95_ms'))} ms. "
                f"READY witness는 consumer worker의 반환으로 기록했으며 실제 DMA에는 host enclosure를 적용했다."])
            if nixl.get("issue"):
                motivation.append(f"Collector 상태 `{nixl['issue']}`.")
    profile_cases = [row for row in native_pd if row["profiled"]]
    if profile_cases:
        motivation.extend(["", "## Motivation Gate 상태", "",
            *tables_header(("계측 실행", "P busy ≥80%", "D busy ≤30%", "P rate ≥85%", "P sampled backlog", "D cap. 대기 없음", "Decode ≥95%", "Observer")),
        ])
        keys = ("p_kernel_busy_ge_80pct", "d_kernel_busy_le_30pct", "p_roi_ge_85pct_fastest_finite_p_reference",
                "p_sampled_capacity_backlog", "no_sampled_d_capacity_wait", "decode_slo_ge_95pct", "observer_qualified")
        for row in profile_cases:
            values = row["gate_components"]
            checks = ["미확인" if values[key] is None else ("충족" if values[key] else "미충족") for key in keys]
            motivation.append(line(row["path"], *checks))
        motivation.extend(["", "P-ready backlog와 P가 받는 D admission·transfer-credit의 영향은 직접 측정한 근거가 필요하다. D가 추가 작업을 안전하게 완료한 시간은 별도의 물리·온라인 실험에 해당한다."])
    for name in figures["motivation"]:
        motivation.extend(["", f"![{name}]({artifact}/{name})"])
    motivation.extend(["", evidence_link, "", reproduce])
    (reports / "moe_pd_prefill_heavy_motivation.md").write_text("\n".join(motivation) + "\n")

    operators = ["# H200 MoE PD Operator 및 Prefill Critical Path", "",
        "같은 Native PD 중앙 구간에서 CUPTI GPU kernel을 역할·이름별로 분류했다. `Identified expert compute`는 `fused_moe_kernel`, `grouped_gemm_moe`, `fused_experts_kernel` 이름을 가진 GPU 작업이다. 일반 GEMM에는 QKV·O·router·이름으로 분리되지 않은 Expert kernel이 함께 있을 수 있다. MoE routing/combine 분류에 해당하는 이름은 파일의 분류 규칙에 명시했다. `exclusive`는 다른 분류의 GPU kernel과 겹치지 않은 관측 시간이다. Kernel 이름과 interval만으로 causal critical path, routing shape, Expert 이동의 실행 절약량을 확정할 수 없다.", "",
        *tables_header(("프로파일", "Role", "분류", "Kernel union ms", "Exclusive ms", "Active 대비", "증거")),
    ]
    for profile in evidence["profiles"]:
        for role, stats in profile["roles"].items():
            for kind, value in stats["operators"].items():
                operators.append(line(profile["path"], role, kind, fmt(value["union_ms"]), fmt(value["exclusive_union_ms"]),
                                      percent(value["union_over_active"]), profile["evidence"]))
    if not any(role["operators"] for profile in evidence["profiles"] for role in profile["roles"].values()):
        operators.append(line("NOT_RUN", "—", "—", "—", "—", "—", "—"))
    operators.extend(["", "## Scheduler geometry", "",
        "이 자료는 매 네 번째 실행 요청의 scheduler output을 추출해 실제 query와 KV 행을 셌다. 대조가 없는 계측은 `DIAGNOSTIC`으로 분류했다.", "",
        *tables_header(("실행", "Role", "ROI samples", "Batch sizes", "Total query rows", "Total KV p50/p95", "증거")),
    ])
    for entry in evidence["scheduler_geometry"]:
        for role in entry["geometry"]:
            operators.append(line(entry["path"], role["role"], role["roi_samples"], role["batch_sizes_observed"],
                                  role["query_rows_observed"], f"{fmt(role['kv_rows_p50'], 0)}/{fmt(role['kv_rows_p95'], 0)}",
                                  entry["evidence"]))
    if not evidence["scheduler_geometry"]:
        operators.append(line("NOT_RUN", "—", "—", "—", "—", "—", "—"))
    operators.extend(["", "## Host 측 TTFT 경로 및 NIXL", "",
        "Host segment는 성공한 native handoff 요청의 평균이다. `Client start → P result`는 P 대기와 prefill·내부 first-token·프록시 비용을 포함한다. `D submit → first token`은 D 대기와 handoff, first token을 포함한다. NIXL transfer counter는 별도의 계측 경계이며 TTFT segment와 합치지 않는다.", "",
        *tables_header(("실행", "N", "TTFT p95 ms", "Arrival→Client 평균 ms", "Client→P 평균 ms", "P→D submit 평균 ms",
                         "D submit→First 평균 ms", "NIXL bytes", "NIXL Xfer 평균 ms")),
    ])
    controls = [row for row in native_pd if row["mean_ttft_host_segments_ms"] and not row["profiled"]]
    for row in controls:
        stages = row["mean_ttft_host_segments_ms"]
        operators.append(line(row["path"], row["count"], fmt(row["ttft_ms_p95"]),
                              *(fmt(stages.get(key)) for key in ("arrival_to_start", "start_to_p_finish", "p_finish_to_d_submit",
                                                                "d_submit_to_first_token")),
                              fmt(row["native_transfer_bytes"], 0), fmt(row["mean_nixl_xfer_ms"], 3)))
    if not controls:
        operators.append(line("NOT_RUN", "—", "—", "—", "—", "—", "—", "—", "—"))
    for name in figures["operators"]:
        operators.extend(["", f"![{name}]({artifact}/{name})"])
    operators.extend(["", evidence_link, "", reproduce])
    (reports / "moe_pd_operator_critical_path.md").write_text("\n".join(operators) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if not args.raw_root.is_dir():
        parser.error(f"raw directory does not exist: {args.raw_root}")
    evidence = collect(args.raw_root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "native_motivation.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    figures = defaultdict(list) if args.no_figures else render_figures(evidence, args.out)
    if args.reports:
        write_reports(evidence, args.reports, args.out, figures)


if __name__ == "__main__":
    main()
