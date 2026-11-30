"""Reduce matched native served requests and measured stage timelines."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from random import Random
import re
from statistics import mean

from ..disaggregated_hybrid_inference_discovery.analyze import counter_snapshot, quantile, rows, summary
from .decode_capacity import resident_budget


REQUEST = re.compile(r"^cmpl-pd-study-(\d+)(?::[PD])?-\d+$")
METRICS = {
    "ttft": ("ttft_ms", "p95"), "tpot": ("tpot_ms", "p95"), "stall": ("positive_gap_ms", "p99"),
    "tbt": ("itl_ms", "p99"), "e2e": ("e2e_ms", "p95"),
}
NIXL = ("nixl_bytes_transferred_sum", "nixl_xfer_time_seconds_sum",
        "nixl_xfer_time_seconds_count", "nixl_post_time_seconds_sum",
        "nixl_num_descriptors_sum", "nixl_num_failed_transfers_total",
        "nixl_num_failed_notifications_total", "nixl_num_kv_expired_reqs_total")
PHASE_COUNTERS = ("request_queue_time_seconds", "request_prefill_time_seconds", "request_decode_time_seconds",
                  "request_inference_time_seconds", "time_to_first_token_seconds", "e2e_request_latency_seconds")
SGLANG_COUNTERS = tuple(f"sglang:{name}_{suffix}" for name in (
    "queue_time_seconds", "kv_transfer_latency_ms", "kv_transfer_total_mb", "kv_transfer_bootstrap_ms",
    "kv_transfer_alloc_ms",
) for suffix in ("sum", "count"))


def success(row):
    return row["status"] == "OK" and bool(row["tokens"])


def decode_pass(row):
    return success(row) and row["tpot_ms"] <= 33 and max(row["itl_ms"], default=0) <= 34


def all_slo(row):
    return decode_pass(row) and row["arrival_ttft_ms"] <= 5000


def counters(folder, prefixes, roles):
    report = {}
    for after in sorted(folder.glob("after_*.prom")):
        role = after.stem.removeprefix("after_")
        if not role.startswith(roles):
            continue
        before = after.with_name(f"before_{role}.prom")
        first, last = (counter_snapshot(p, prefixes) for p in (before, after))
        if last:
            report[role] = {key: last[key] - first[key] for key in last if not key.endswith("_created")}
    return report


def stage_path(row):
    if not success(row):
        return {}
    first = row["first_token"]
    path = {"generation_ms": (row["finish"] - first) * 1000}
    if "p_submit" in row:
        path.update(dispatch_ms=(row["p_submit"] - row["arrival"]) * 1000,
                    p_http_ms=(row["p_finish"] - row["p_submit"]) * 1000,
                    handoff_client_ms=(row["d_submit"] - row["p_finish"]) * 1000,
                    d_to_first_ms=(first - row["d_submit"]) * 1000)
    else:
        wait_label = "gateway_to_first_ms" if row.get("execution") == "SGLang_gateway" else "agg_to_first_ms"
        path.update(dispatch_ms=(row["d_submit"] - row["arrival"]) * 1000,
                    **{wait_label: (first - row["d_submit"]) * 1000})
    return path


def engine_rollup(folder, roles):
    terms = tuple(f"vllm:{phase}_{suffix}" for phase in PHASE_COUNTERS for suffix in ("sum", "count"))
    phases = counters(folder, terms + ("vllm:num_preemptions_total",), roles)
    return {role: {"mean_ms": {phase: 1000 * values[f"vllm:{phase}_sum"] / values[f"vllm:{phase}_count"]
                               for phase in PHASE_COUNTERS if values.get(f"vllm:{phase}_count")},
                   "requests": {phase: values[f"vllm:{phase}_count"] for phase in PHASE_COUNTERS
                                if f"vllm:{phase}_count" in values},
                   "preemptions": values.get("vllm:num_preemptions_total")}
            for role, values in phases.items()}


def speculation_rollup(role_counters):
    output = {}
    for role, values in role_counters.items():
        drafts = values.get("vllm:spec_decode_num_drafts_total", 0)
        proposed = values.get("vllm:spec_decode_num_draft_tokens_total", 0)
        accepted = values.get("vllm:spec_decode_num_accepted_tokens_total", 0)
        by_pos = {int(re.search(r'position="(\d+)"', k)[1]): value for k, value in values.items()
                  if k.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total") and 'position="' in k}
        output[role] = {"verification_rounds": drafts, "scheduled_proposals": proposed, "accepted": accepted,
                        "mean_scheduled_proposals": proposed / drafts if drafts else None,
                        "acceptance_per_scheduled_proposal": accepted / proposed if proposed else None,
                        "accepted_by_position": by_pos}
    return output


def cohort(folder, control, epoch, requests):
    args = json.loads((folder / "run.json").read_text())
    valid = [row for row in requests if success(row)]
    times = [t for row in valid for t in row["itl_ms"]]
    clock = [r["arrival"] for r in requests]
    sent = [r["start"] for r in requests]
    wall = max(r["finish"] for r in requests) - min(clock)
    enabled = counters(folder, ("vllm:spec_decode_",), ("P", "D", "R"))
    path = defaultdict(list)
    for row in valid:
        for key, value in stage_path(row).items():
            path[key].append(value)
    p_probes = [r for r in valid if "p_probe_token" in r]
    arrival_order = sorted(requests, key=lambda row: row["arrival"])
    first, last = arrival_order[:max(1, len(requests) // 4)], arrival_order[-max(1, len(requests) // 4):]
    chunks = [group for row in valid for group in row.get("sse_groups", ()) if group]
    sglang = control.get("runtime") == "sglang+smg"
    return {
        "epoch": epoch, "model": epoch.split("-")[0], "mode": control["mode"], "method": control["method"],
        "runtime": control.get("runtime", "vllm"),
        "suite": epoch.removeprefix(f'{epoch.split("-")[0]}-{control["mode"]}-{control["method"]}-'),
        "name": folder.name, "trace_sha256": args["trace_sha256"], "natural": args["natural"], "apc": args["apc"],
        "qps": args["qps"], "realized_qps": (len(clock) - 1) / (max(clock) - min(clock)) if len(clock) > 1 else None,
        "client_dispatch_qps": (len(sent) - 1) / (max(sent) - min(sent)) if len(sent) > 1 else None,
        "requests_by_decode_port": dict(Counter(str(r["D_port"]) for r in requests)),
        "evidence": ("DIAGNOSTIC" if folder.name.endswith("_observer") else
                     "MEASURED_PHYSICAL" if control["mode"] == "prefill" else "MEASURED_ONLINE"),
        "n": len(requests), "completed": len(valid), "wall_s": wall,
        "trace_inputs": summary(r["input"] for r in requests),
        "output_tokens": summary(len(r["tokens"]) for r in valid),
        "reached_output_cap": sum(len(r["tokens"]) == r["expected_output"] for r in valid),
        "ttft_ms": summary(r["arrival_ttft_ms"] for r in valid),
        "tpot_ms": summary(r["tpot_ms"] for r in valid if len(r["tokens"]) > 1),
        "itl_ms": summary(times), "positive_gap_ms": summary(t for t in times if t > 0),
        "e2e_ms": summary((r["finish"] - r["arrival"]) * 1000 for r in valid),
        "decoded_pass": sum(decode_pass(r) for r in requests), "joint_pass": sum(all_slo(r) for r in requests),
        "goodput": sum(all_slo(r) for r in requests) / wall, "request_throughput": len(valid) / wall,
        "input_tokens_per_s": sum(r["input"] for r in valid) / wall,
        "output_tokens_per_s": sum(len(r["tokens"]) for r in valid) / wall,
        "sse_tokens_per_chunk": summary(chunks), "sse_multi_token_chunks": sum(n > 1 for n in chunks),
        "sse_observed_chunks": len(chunks),
        "ttft_first_arrival_quartile_ms": summary(r["arrival_ttft_ms"] for r in first if success(r)),
        "ttft_last_arrival_quartile_ms": summary(r["arrival_ttft_ms"] for r in last if success(r)),
        "p_probe_and_first_match": [sum(r["p_probe_token"] == r["tokens"][0] for r in p_probes), len(p_probes)],
        "serialized_handoff_metadata_bytes": summary(r["serialized_kv_handoff_metadata_bytes"]
                                                      for r in valid if "serialized_kv_handoff_metadata_bytes" in r),
        "path_ms": {key: summary(values) for key, values in path.items()},
        "nixl": counters(folder, tuple(f"vllm:{key}" for key in NIXL), ("P", "D")),
        "engine_metrics": engine_rollup(folder, ("P", "D", "R")),
        "speculation": enabled,
        "speculation_rollup": speculation_rollup(enabled),
        "sglang_speculation": {
            key: sum(r.get("native_meta", {}).get(key, 0) for r in valid)
            for key in ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts")
        } if sglang else {},
        "sglang_stage_counters": counters(folder, SGLANG_COUNTERS, ("P", "D", "R")) if sglang else {},
        "apc_metrics": counters(folder, ("vllm:prefix_cache_",), ("P", "D", "R")) if args["apc"] else {},
    }


def decode_bursts(root):
    results = []
    for file in sorted(root.glob("*/result/*-decode-capacity.json")):
        data = json.loads(file.read_text())
        records = data["requests"]
        case = file.name.removesuffix("-decode-capacity.json")
        legacy_inputs = {"burst4": 4096, "burst16": 16384}
        inputs = [r["input_tokens"] if "input_tokens" in r else legacy_inputs[case.split("-")[0]]
                  for r in records]
        layouts = json.loads((file.parent / "kv_layout.json").read_text())
        spec = json.loads((file.parent / "controller.json").read_text())["loaded_spec"] or {}
        budget = resident_budget(layouts, inputs, [r["output_tokens"] for r in records],
                                 spec.get("num_speculative_tokens", 0))
        release = re.compile(rf"Releasing expired KV blocks for request cmpl-pdsd-{re.escape(case)}-\d+:P-\d+")
        expirations = len(release.findall((file.parent / "P0.log").read_text(errors="replace")))
        transfer = counters(file.parent / f"{case}-decode-metrics", tuple(f"vllm:{key}" for key in NIXL), ("D",))
        valid = [r for r in records if not r["error"] and len(r["tokens"]) == r["output_tokens"]]
        gaps = [[(b - a) * 1000 for a, b in zip(r["times"], r["times"][1:])] for r in valid]
        tpot = [mean(row) if row else 0 for row in gaps]
        results.append({
            "epoch": file.parent.parent.name, "case": case, "n": data["n"], "residency": budget,
            "completed": len(valid), "source_lease_expirations": expirations, "nixl": transfer,
            "evidence": "MEASURED_PHYSICAL" if budget["resident"] and not expirations else "DIAGNOSTIC",
            "rps": len(valid) / data["elapsed_s"],
            "tps": sum(len(r["tokens"]) for r in valid) / data["elapsed_s"],
            "tpot_ms": summary(tpot), "itl_ms": summary(t for row in gaps for t in row),
            "positive_gap_ms": summary(t for row in gaps for t in row if t > 0),
            "decode_pass": sum(time <= 33 and max(row, default=0) <= 34 for time, row in zip(tpot, gaps, strict=True)),
        })
    return results


def contrasts(arms, metric):
    agg_ar, agg_sd, pd_ar, pd_sd = arms
    if metric == "goodput":
        if min(arms) <= 0:
            return None
        sd_agg, sd_pd = agg_sd / agg_ar, pd_sd / pd_ar
        pd_without, pd_with = pd_ar / agg_ar, pd_sd / agg_sd
        ideal = pd_ar * sd_agg
    else:
        sd_agg, sd_pd = agg_ar / agg_sd, pd_ar / pd_sd
        pd_without, pd_with = agg_ar / pd_ar, agg_sd / pd_sd
        ideal = pd_ar / sd_agg
    return {"sd_given_agg": sd_agg, "sd_given_pd": sd_pd, "retention": sd_pd / sd_agg,
            "pd_given_ar": pd_without, "pd_given_sd": pd_with, "multiplicative_reference": ideal,
            "sd_delta_agg": agg_sd - agg_ar, "sd_delta_pd": pd_sd - pd_ar,
            "additive_interaction": (pd_sd - pd_ar) - (agg_sd - agg_ar)}


def bootstrap_records(series, metrics, block, repeats=400):
    """Resample aligned contiguous arrival windows to retain within-cohort dependence."""
    n = len(series[0])
    rng = Random(734833)
    bands = defaultdict(list)
    for _ in range(repeats):
        sample = [((first + j) % n) for first in (rng.randrange(n) for _ in range(math.ceil(n / block)))
                  for j in range(block)][:n]
        for label, key, percentile in metrics:
            obs = [quantile([r[i][key] for i in sample], percentile) for r in series]
            if min(obs) > 0:
                bands[label].append(contrasts(obs, label)["retention"])
    return {key: [quantile(vals, .025), quantile(vals, .975)] for key, vals in bands.items()}


def compare(cohorts, raw):
    groups = defaultdict(dict)
    for arm in cohorts:
        if arm["mode"] not in ("pd", "dp") or arm["evidence"] != "MEASURED_ONLINE":
            continue
        suites = ("capacity-pd2", "capacity-pd3") if arm["suite"] == "capacity-dp4" else (arm["suite"],)
        if arm["model"] == "moe" and arm["suite"] == "generalize" and arm["method"] == "ar":
            suites += ("k1-matched",)
        if arm["model"] == "dense" and ((arm["suite"] == "main" and arm["method"] == "ar")
                                        or (arm["suite"] == "budget-match" and arm["mode"] == "dp")):
            suites += (("budget-match", "budget-contextonly") if arm["suite"] == "main" else ("budget-contextonly",))
        for suite in suites:
            identity = (arm["model"], suite, arm["name"], arm["trace_sha256"], arm["qps"], arm["n"])
            groups[identity][arm["mode"], arm["method"]] = arm
    output = []
    for (model, suite, name, identity, qps, n), group in sorted(groups.items()):
        for method in ("eagle3", "dflash"):
            keys = ("dp", "ar"), ("dp", method), ("pd", "ar"), ("pd", method)
            if not all(k in group for k in keys):
                continue
            arms = [group[k] for k in keys]
            estimates = {}
            for metric, (field, percentile) in METRICS.items():
                values = [arm[field][percentile] for arm in arms]
                if all(v is not None and v > 0 for v in values):
                    estimates[metric] = contrasts(values, metric)
            goodput = contrasts([a["goodput"] for a in arms], "goodput")
            if goodput:
                estimates["goodput"] = goodput
            by_id = [{r["id"]: r for r in raw[a["epoch"], a["name"]]} for a in arms]
            common = [r["id"] for r in sorted(by_id[0].values(), key=lambda row: row["arrival"])
                      if all(r["id"] in table and success(table[r["id"]]) for table in by_id)]
            series = [[by_id[i][key] | {"e2e": (by_id[i][key]["finish"] - by_id[i][key]["arrival"]) * 1000}
                       for key in common] for i in range(4)]
            intervals = {}
            if len(common) == n and n >= 24:
                usable = [("e2e", "e2e", .95), ("ttft", "arrival_ttft_ms", .95)]
                if all(len(r["tokens"]) > 1 for arm in series for r in arm):
                    usable.append(("tpot", "tpot_ms", .95))
                intervals = bootstrap_records(series, usable, 8 if n < 256 else 16)
            deltas = {}
            counterfactual = {}
            for phase, i, j in (("agg", 0, 1), ("pd", 2, 3)):
                pairs = list(zip(series[i], series[j], strict=True))
                for stat, field in (("ttft", "arrival_ttft_ms"), ("e2e", "e2e"), ("tpot", "tpot_ms")):
                    deltas[f"{phase}_{stat}_ms"] = summary(b[field] - a[field] for a, b in pairs)
                if phase == "pd":
                    a, b = (map(stage_path, seq) for seq in (series[i], series[j]))
                    per_request = list(zip(a, b, strict=True))
                    if per_request:
                        deltas["pd_path_ms"] = {phase: summary(y[phase] - x[phase] for x, y in per_request)
                                                for phase in per_request[0][0]}
                        for name_of_stage in ("p_http_ms", "d_to_first_ms"):
                            if name_of_stage in per_request[0][0]:
                                ce = [r["e2e"] - max(0, after[name_of_stage] - before[name_of_stage])
                                      for r, (before, after) in zip(series[j], per_request, strict=True)]
                                actual = quantile([r["e2e"] for r in series[j]], .95)
                                projected = quantile(ce, .95)
                                counterfactual[name_of_stage] = {"evidence": "OFFLINE_ORACLE",
                                                                "actual_e2e_p95_ms": actual,
                                                                "projected_e2e_p95_ms": projected,
                                                                "reduction": 1 - projected / actual}
            output.append({"model": model, "suite": suite, "case": name, "trace_sha256": identity, "qps": qps, "n": n,
                           "method": method, "complete_on_all_arms": len(common), "port_effects": estimates,
                           "paired_retention_ci95": intervals, "paired_delta": deltas,
                           "stage_replacement_oracle": counterfactual,
                           "measured_arm_order": [arm["epoch"] for arm in arms]})
    return output


def request_number(name):
    match = REQUEST.fullmatch(name)
    return int(match[1]) if match else None


def interval_union(path, start, stop):
    with path.open(newline="") as source:
        intervals = sorted((max(start, int(line["start_ns"])), min(stop, int(line["end_ns"])))
                           for line in csv.DictReader(source))
    occupied, right = 0, start
    for left, end in intervals:
        occupied += max(0, end - max(left, right))
        right = max(right, end)
    return occupied / (stop - start)


def engine_profile(run, name, instruments, clients):
    role_outputs = {}
    for role, captures in instruments.items():
        cuda = defaultdict(list)
        prefill_geometry = defaultdict(list)
        features = []
        incoming, first_schedule, first_forward = {}, {}, {}
        receive_seen, kv_ready = {}, {}
        commits, proposal_lengths, committed_per_round = defaultdict(list), [], []
        observed_rounds, accepted, rejected = 0, [], []
        waiting, running, overhead, kernels = [], [], [], []
        for capture in captures:
            for row in capture["events"]:
                phase = row["phase"]
                if phase == "target":
                    for req in row["rows"]:
                        first_forward.setdefault(request_number(req), row["start_ns"])
                    verification = row.get("verifier_draft_rows", row["reserved_slots"]) > 0
                    prefill = role.startswith("P") or (role.startswith("R") and max(row["rows"].values(), default=0) > 16)
                    phase = ("mixed_prefill_verification" if prefill and verification else "prefill" if prefill else
                             "verification" if verification else "ar")
                cuda[phase].append(row["cuda_ms"])
                if role.startswith("P") and len(row["rows"]) == 1 and phase in ("prefill", "draft", "context_kv_projection"):
                    prefill_geometry[f'{phase}_q{row["queries"]}'].append(row["cuda_ms"])
                if "materialized_aux_bytes" in row:
                    features.append(row["materialized_aux_bytes"])
            for row in capture["engine"].get("events") or ():
                if row["event"] == "engine_arrival":
                    incoming.setdefault(request_number(row["request"]), row["ns"])
                elif row["event"] == "kv_receive_seen":
                    for req in row["requests"]:
                        receive_seen.setdefault(request_number(req), row["ns"])
                elif row["event"] == "kv_ready":
                    kv_ready.setdefault(request_number(row["request"]), row)
                elif row["event"] == "schedule":
                    waiting.append(row["waiting"])
                    running.append(row["running"])
                    overhead.append((row["ns"] - row["start_ns"]) / 1e6)
                    for req in row["query_rows"]:
                        first_schedule.setdefault(request_number(req), row["start_ns"])
                elif row["event"] == "commit":
                    for req, count in row["tokens"].items():
                        commits[request_number(req)].append((row["ns"], count))
                        widths = row.get("reserved_proposals", row["valid_proposals"])
                        if widths.get(req, 0):
                            committed_per_round.append(count)
                elif row["event"] == "spec_round":
                    observed_rounds += 1
                    proposal_lengths.append(row["eligible"])
                    accepted.append(row["accepted"])
                    rejected.append(row["eligible"] - row["accepted"])
            receipt = capture.get("kernel_activity")
            files = list((run / "result" / "activity" / role).glob("*.csv"))
            if receipt and len(files) == 1 and not (receipt["returncode"] or receipt["dropped"] or receipt["invalid"]):
                kernels.append(interval_union(files[0], receipt["clock_start"]["cupti_ns"], receipt["clock_end"]["cupti_ns"]))
        joined, engine_gaps, output_edges = [], [], []
        for client in clients:
            index = client["study_request_index"]
            events = commits[index]
            tokens = sum(count for _, count in events)
            if not events or index not in incoming or index not in first_forward or index not in first_schedule:
                continue
            point = {"id": client["id"], "engine_enter_ns": incoming[index], "first_schedule_ns": first_schedule[index],
                     "first_target_host_ns": first_forward[index], "first_commit_ns": events[0][0],
                     "last_commit_ns": events[-1][0], "committed_tokens": tokens}
            if index in receive_seen:
                point["kv_receive_seen_ns"] = receive_seen[index]
            if index in kv_ready:
                point.update(kv_ready_ns=kv_ready[index]["ns"], kv_recomputed=kv_ready[index]["recomputed"],
                             remote_ready_prefix_tokens=kv_ready[index]["useful_prefix_tokens"])
            joined.append(point)
            if not role.startswith("P") and tokens == len(client["tokens"]):
                engine_gaps.extend((b[0] - a[0]) / 1e6 for a, b in zip(events, events[1:]))
                output_edges.append((client["finish"] - events[-1][0] / 1e9) * 1000)
        role_outputs[role] = {
            "cuda_ms": {key: summary(vals) for key, vals in cuda.items()}, "cuda_steps": {k: len(v) for k, v in cuda.items()},
            "single_request_prefill_cuda_ms_by_query_rows": {k: summary(v) for k, v in sorted(prefill_geometry.items())},
            "feature_materialization_bytes": summary(features), "engine_commit_gap_ms": summary(engine_gaps),
            "request_boundaries": joined, "matching_client_output_tails": len(output_edges),
            "engine_to_final_delivery_ms": summary(output_edges),
            "engine_arrival_to_first_schedule_ms": summary((v["first_schedule_ns"] - v["engine_enter_ns"]) / 1e6
                                                           for v in joined),
            "engine_scheduler_wall_ms": summary(overhead), "waiting": summary(waiting), "running": summary(running),
            "engine_arrival_to_kv_receive_seen_ms": summary((v["kv_receive_seen_ns"] - v["engine_enter_ns"]) / 1e6
                                                           for v in joined if "kv_receive_seen_ns" in v),
            "kv_seen_to_schedulable_ms": summary((v["kv_ready_ns"] - v["kv_receive_seen_ns"]) / 1e6
                                                for v in joined if "kv_receive_seen_ns" in v and "kv_ready_ns" in v),
            "actually_recomputed_after_remote_failure": sum(v.get("kv_recomputed", False) for v in joined),
            "proposals_per_round": summary(proposal_lengths), "committed_per_round": summary(committed_per_round),
            "counted_spec_rounds": observed_rounds, "accepted_proposals_per_round": summary(accepted),
            "rejected_proposals_per_round": summary(rejected),
            "kernel_busy_fraction": kernels,
        }
    gpu = run / "result" / f"{name}_observer" / "gpu.jsonl"
    resources = defaultdict(lambda: defaultdict(list))
    if gpu.exists():
        for row in rows(gpu):
            if "uuid" in row:
                for key, value in row.items():
                    if key.endswith(("_pct", "_mib_s", "_B")):
                        resources[row["uuid"]][key].append(value)
    return role_outputs, {uuid: {key: summary(values) for key, values in series.items()} for uuid, series in resources.items()}


def joined_host_path(roles, clients):
    if not {"P0", "D0"} <= roles.keys():
        return {}
    prefill, decode = ({row["id"]: row for row in roles[key]["request_boundaries"]} for key in ("P0", "D0"))
    usable, misaligned = 0, 0
    exclusive = defaultdict(list)
    for client in clients:
        key = client["id"]
        if key not in prefill or key not in decode or not success(client):
            continue
        p, d = prefill[key], decode[key]
        if p["committed_tokens"] != 1 or d["committed_tokens"] != len(client["tokens"]):
            misaligned += 1
            continue
        elapsed = lambda field: round(client[field] * 1e9)
        spans = (
            ("dispatch", elapsed("arrival"), elapsed("p_submit")),
            ("p_http_ingress", elapsed("p_submit"), p["engine_enter_ns"]),
            ("p_engine_queue", p["engine_enter_ns"], p["first_schedule_ns"]),
            ("p_schedule_to_model_call", p["first_schedule_ns"], p["first_target_host_ns"]),
            ("p_model_call_to_probe_commit", p["first_target_host_ns"], p["first_commit_ns"]),
            ("p_commit_to_http_response", p["first_commit_ns"], elapsed("p_finish")),
            ("client_handoff", elapsed("p_finish"), elapsed("d_submit")),
            ("d_http_ingress", elapsed("d_submit"), d["engine_enter_ns"]),
            ("d_engine_wait_including_kv", d["engine_enter_ns"], d["first_schedule_ns"]),
            ("d_schedule_to_model_call", d["first_schedule_ns"], d["first_target_host_ns"]),
            ("d_model_call_to_first_commit", d["first_target_host_ns"], d["first_commit_ns"]),
            ("d_first_commit_to_delivery", d["first_commit_ns"], elapsed("first_token")),
        )
        if any(right < left for _, left, right in spans) or d["last_commit_ns"] > elapsed("finish"):
            misaligned += 1
            continue
        usable += 1
        for label, left, right in spans:
            exclusive[label].append((right - left) / 1e6)
        exclusive["d_delivered_generation"].append((elapsed("finish") - elapsed("first_token")) / 1e6)
        exclusive["d_final_commit_to_end"].append((elapsed("finish") - d["last_commit_ns"]) / 1e6)
    return {"joined": usable, "incomplete_or_nonmonotonic": misaligned,
            "ms": {key: summary(values) for key, values in exclusive.items()}}


def observations(root, cohorts, raw):
    indexed = {(a["epoch"], a["name"]): a for a in cohorts}
    output = []
    for trace in sorted(root.glob("*/result/*-observer.json")):
        run = trace.parent.parent
        name = trace.name.removesuffix("-observer.json")
        keys = [(run.name, f"{name}_{suffix}") for suffix in ("clean_before", "observer", "clean_after")]
        if not all(k in indexed for k in keys):
            continue
        before, observed, after = (indexed[k] for k in keys)
        stage_only = observed["mode"] == "prefill"
        metrics = (("ttft_ms", "p95"), ("e2e_ms", "p95"))
        if not stage_only:
            metrics += (("tpot_ms", "p95"), ("positive_gap_ms", "p99"))
        values = []
        for field, p in metrics:
            for clean in (before, after):
                a, b = observed[field][p], clean[field][p]
                if a is not None and b:
                    values.append(abs(a / b - 1))
        if stage_only:
            values.extend(abs(observed["request_throughput"] / clean["request_throughput"] - 1)
                          for clean in (before, after) if clean["request_throughput"])
        clients = [{r["id"]: r["tokens"] for r in raw[k] if success(r)} for k in keys]
        telemetry = json.loads(trace.read_text())
        complete = all(not capture["truncated"] and not capture["engine"]["truncated"]
                       for group in telemetry.values() for capture in group)
        guard = max(values, default=1.0)
        token_counts = [{key: len(tokens) for key, tokens in cohort.items()} for cohort in clients]
        certified = (len(values) == 2 * (len(metrics) + stage_only) and guard <= .05
                     and token_counts[0] == token_counts[1] == token_counts[2]
                     and len(clients[1]) == observed["n"] and complete)
        requests = raw[keys[1]]
        roles, resources = engine_profile(run, name, telemetry, requests)
        output.append({"epoch": run.name, "case": name, "observer_max_delta": guard,
                       "same_output": clients[0] == clients[1] == clients[2],
                       "evidence": "TRACE_ANALYSIS" if certified else "DIAGNOSTIC", "roles": roles, "gpm": resources,
                       "joined_pd_path": joined_host_path(roles, requests)})
    return output


def parity(cohorts, raw):
    groups = defaultdict(dict)
    repeats = defaultdict(dict)
    for data in cohorts:
        if data["mode"] in ("dp", "pd") and data["evidence"] == "MEASURED_ONLINE":
            key = tuple(data[field] for field in ("model", "suite", "name", "n", "qps", "trace_sha256"))
            groups[key][data["mode"], data["method"]] = data
            if data["suite"] in ("main", "confirm2", "confirm3"):
                repetition = tuple(data[k] for k in ("model", "mode", "method", "name", "n", "qps", "trace_sha256"))
                repeats[repetition][data["suite"]] = data
    result = []
    comparisons = []
    for _, group in sorted(groups.items()):
        comparisons += [(data, group[mode, "ar"], "speculation")
                        for (mode, method), data in group.items() if method != "ar" and (mode, "ar") in group]
        comparisons += [(data, group["dp", method], "placement")
                        for (mode, method), data in group.items() if mode == "pd" and ("dp", method) in group]
    comparisons += [(arms[suite], arms["main"], "native_restart") for arms in repeats.values()
                    for suite in ("confirm2", "confirm3") if "main" in arms and suite in arms]
    for data, control, kind in comparisons:
        a, b = [{r["id"]: r["tokens"] for r in raw[x["epoch"], x["name"]] if success(r)} for x in (control, data)]
        common = a.keys() & b.keys()
        differences = []
        for key in sorted(common):
            if a[key] != b[key]:
                first = next((i for i, (x, y) in enumerate(zip(a[key], b[key])) if x != y),
                             min(len(a[key]), len(b[key])))
                differences.append({"id": key, "position": first, "baseline": a[key][first:first+1],
                                    "candidate": b[key][first:first+1]})
        result.append({"evidence": "CORRECTNESS_ONLY", "kind": kind, "arm": data["epoch"],
                       "baseline": control["epoch"], "case": data["name"], "n": data["n"],
                       "paired": len(common), "exact": len(common) - len(differences), "differences": differences})
    return result


def intervention_pairs(cohorts, raw):
    compared_by = ("model", "mode", "method", "trace_sha256", "qps", "n")
    main = {tuple(r[k] for k in compared_by): r for r in cohorts
            if r["suite"] in ("main", "generalize", "long-confirm")}
    report = []
    for candidate in cohorts:
        if candidate["suite"] not in ("unpacked", "prefillk1", "contextonly", "contextonly-long", "practical",
                                      "budget-match", "budget-contextonly", "budget-long"):
            continue
        key = tuple(candidate[k] for k in compared_by)
        if key not in main:
            continue
        baseline = main[key]
        tables = [{r["id"]: r for r in raw[x["epoch"], x["name"]] if success(r)} for x in (baseline, candidate)]
        common = sorted(tables[0].keys() & tables[1].keys())
        deltas = defaultdict(list)
        for req in common:
            old, new = [t[req] for t in tables]
            a, b = stage_path(old), stage_path(new)
            for stage in a.keys() & b.keys():
                deltas[stage].append(b[stage] - a[stage])
        report.append({"model": candidate["model"], "suite": candidate["suite"], "case": candidate["name"],
                       "method": candidate["method"],
                       "mode": candidate["mode"], "paired": len(common), "baseline": baseline["epoch"], "arm": candidate["epoch"],
                       "evidence": "MEASURED_ONLINE",
                       "exact_output_matches": sum(tables[0][req]["tokens"] == tables[1][req]["tokens"] for req in common),
                       "first_token_matches": sum(tables[0][req]["tokens"][0] == tables[1][req]["tokens"][0] for req in common),
                       "paired_path_delta_ms": {key: summary(s) for key, s in sorted(deltas.items())},
                       "relative": {name: candidate[field][p] / baseline[field][p] - 1
                                    for name, (field, p) in METRICS.items() if candidate[field][p] and baseline[field][p]}})
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    raw, cohorts, layouts = {}, [], {}
    for path in sorted(args.root.glob("*/result/controller.json")):
        control = json.loads(path.read_text())
        directory = path.parent
        epoch = directory.parent.name
        if (directory / "kv_layout.json").exists():
            layouts[epoch] = json.loads((directory / "kv_layout.json").read_text())
        for run in sorted(directory.glob("*/run.json")):
            if (file := run.with_name("requests.jsonl")).exists():
                records = rows(file)
                raw[epoch, run.parent.name] = records
                cohorts.append(cohort(run.parent, control, epoch, records))
    data = {"cohorts": cohorts, "layouts": layouts, "d_bursts": decode_bursts(args.root),
            "factorial": compare(cohorts, raw), "observer": observations(args.root, cohorts, raw),
            "parity": parity(cohorts, raw), "interventions": intervention_pairs(cohorts, raw)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
