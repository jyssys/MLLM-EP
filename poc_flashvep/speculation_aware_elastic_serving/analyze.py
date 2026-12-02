"""Reconstruct matched architecture comparisons from the original ledgers."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
import re

from ..pd_sd_composability_discovery.analyze import cohort, decode_bursts, rows, summary, success
from ..disaggregated_hybrid_inference_discovery.analyze import quantile


ARM = re.compile(r"(?P<series>.+)-(?P<model>dense|moe)-(?P<mode>dp|pd|prefill|hybrid)-"
                 r"(?P<decoder>ar|eagle3|dflash)-k(?P<width>\d+)(?:-(?P<config>.+))?$")
TAILS = {"ttft_ms": "p95", "tpot_ms": "p95", "positive_gap_ms": "p99", "e2e_ms": "p95"}


def read(path):
    return json.loads(path.read_text())


def scan(root):
    online, failed = [], []
    for item in sorted(root.iterdir()):
        arm = ARM.fullmatch(item.name)
        if not arm:
            continue
        state = item / "state"
        if (state / "failure.json").exists():
            failed.append({"epoch": item.name, "failure": read(state / "failure.json")})
        result = item / "result"
        if not (result / "controller.json").is_file():
            continue
        control = read(result / "controller.json")
        layout = read(result / "kv_layout.json") if (result / "kv_layout.json").is_file() else {}
        actual = {label: records[0]["scheduled_target_tokens"] for label, records in layout.items()}
        selected = sorted(read(state / "environment.json")["selected_uuids"].values())
        for run in sorted(result.glob("*/run.json")):
            folder = run.parent
            data = rows(folder / "requests.jsonl")
            settings = read(run)
            if len(data) != settings["count"] or len({r["id"] for r in data}) != len(data):
                raise ValueError(f"Request ledger has missing or duplicate entries: {folder}")
            report = cohort(folder, control, item.name, data)
            report.update(arm.groupdict())
            report["width"] = int(report["width"])
            report["gpus"] = len(layout) or settings["prefill_workers"] + settings["decode_workers"]
            report["device_uuids"] = selected
            report["caps"] = actual
            report["role_cap_matched"] = bool(actual) and len(set(actual.values())) == 1
            report["mixed_cap"] = control.get("mixed_chunk_cap")
            report["target_blocks"] = {role: values[0]["cache_num_blocks"] for role, values in layout.items()}
            report["memory_bytes"] = {role: {key: values[0][key] for key in (
                "target_parameter_bytes", "extra_draft_parameter_bytes", "allocated_cache_bytes")}
                for role, values in layout.items()}
            report["runtime_speculation"] = {role: {key: values[0].get(key) for key in (
                "configured_speculative_tokens", "dynamic_verification", "adaptive_verification")}
                for role, values in layout.items()}
            report["pack"] = {role: values[0].get("packed_allocated") for role, values in layout.items()}
            report["producer_width"] = producer_width(result)
            report["hybrid_pd_pct"] = control.get("hybrid_pd_pct")
            if report["mode"] == "hybrid":
                report["route_cost_ns"] = summary(r["route_decision_ns"] for r in data)
                report["num_pd_routed"] = sum(r["hybrid_route"] == "pd" for r in data)
            report["ledger"] = str((folder / "requests.jsonl").relative_to(root))
            report["finished"] = (state / "complete.json").exists()
            report["decode_fraction"] = report["decoded_pass"] / report["n"]
            # Engine acceptance counters provide a clean reference. The exact
            # number emitted, including final-round truncation, comes from the observer.
            roles = tuple(r for r in report["speculation_rollup"] if r.startswith(("D", "R")))
            native = [report["speculation_rollup"][role] for role in roles]
            rounds = sum(value["verification_rounds"] for value in native)
            proposed = sum(value["scheduled_proposals"] for value in native)
            accepted = sum(value["accepted"] for value in native)
            report["verify_rounds"] = rounds
            report["scheduled_proposals"] = proposed
            report["accepted"] = accepted
            report["accepted_plus_seed_per_round"] = 1 + accepted / rounds if rounds else None
            report["acceptance_rate"] = accepted / proposed if proposed else None
            online.append(report)
    return online, failed


def producer_width(result):
    path = result / "P0_command.json"
    if path.is_file():
        args = read(path)["argv"]
        if "--speculative-config" in args:
            return json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"]
    return None


def clean(online):
    return [r for r in online if r["finished"] and r["evidence"] == "MEASURED_ONLINE"
            and not r["name"].endswith(("_clean_before", "_clean_after"))]


def score(row):
    feasible = row["decode_fraction"] >= .95
    return feasible, row["goodput"] if feasible else row["decode_fraction"], -row["e2e_ms"]["p95"]


def paired_data(root, a, b, successful_only=True):
    records = [sorted(rows(root / record["ledger"]), key=lambda r: r["arrival"]) for record in (a, b)]
    left, right = records
    starters = left[0]["arrival"], right[0]["arrival"]
    pairs = []
    for p, q in zip(left, right, strict=True):
        if (p["id"], p["input"], p["expected_output"]) != (q["id"], q["input"], q["expected_output"]):
            raise ValueError(f"Different request identities or contract for {a['epoch']} vs {b['epoch']}")
        if abs((p["arrival"] - starters[0]) - (q["arrival"] - starters[1])) > 1e-5:
            raise ValueError(f"Unmatched scheduled arrivals: {a['epoch']} vs {b['epoch']}")
        if not successful_only or (success(p) and success(q)):
            pairs.append((p, q))
    return pairs


def block_interval(values, weights, seed):
    if not values:
        return None
    rng = Random(seed)
    block = min(len(values), 8)
    blocks = [values[i:i + block] for i in range(len(values) - block + 1)]
    measured = []
    for _ in range(480):
        sample = [r for chosen in rng.choices(blocks, k=(len(values) + block - 1) // block)
                  for r in chosen][:len(values)]
        measured.append(sum(weight * quantile(list(arm), .95) for arm, weight in zip(zip(*sample), weights, strict=True)))
    return [quantile(measured, .025), quantile(measured, .975)]


def paired_summary(pairs, seed):
    e2e = [(1000 * (p["finish"] - p["arrival"]), 1000 * (q["finish"] - q["arrival"])) for p, q in pairs]
    first_differences = []
    for p, q in pairs:
        if p["tokens"] != q["tokens"]:
            first_differences.append(next((pos for pos, (a, b) in enumerate(zip(p["tokens"], q["tokens"])) if a != b),
                                          min(len(p["tokens"]), len(q["tokens"]))))
    return {"joint_completions": len(pairs), "greedy_agreement": len(pairs) - len(first_differences),
            "first_difference": summary(first_differences),
            "e2e_p95_delta_ci95_ms": block_interval(e2e, (1, -1), seed)}


def matched_comparisons(root, online):
    groups = defaultdict(list)
    for record in clean(online):
        if record["mode"] in {"dp", "pd"}:
            key = tuple(record[k] for k in ("trace_sha256", "qps", "n", "model", "runtime", "decoder", "width",
                                           "gpus", "apc", "natural")) + (tuple(record["device_uuids"]),)
            groups[key].append(record)
    comparisons = []
    for group in groups.values():
        for dp in (r for r in group if r["mode"] == "dp"):
            for pd in (r for r in group if r["mode"] == "pd"):
                same_series = dp["series"] == pd["series"] or pd["series"].startswith(dp["series"] + "-")
                if not same_series and dp["series"] not in {"short-fixed", "mid-fixed", "pressure-fixedc256", "pressure-fixedc512"}:
                    continue
                pairs = paired_data(root, dp, pd)
                deltas = {key: dp[key][tail] - pd[key][tail] for key, tail in TAILS.items()
                          if dp[key][tail] is not None and pd[key][tail] is not None}
                valid = [r["mode"] for r in (dp, pd) if r["decode_fraction"] >= .95]
                feasible = [r for r in (dp, pd) if r["mode"] in valid]
                relative = {key: deltas[key] / pd[key][TAILS[key]] for key in deltas if pd[key][TAILS[key]] > 0}
                control = dp["role_cap_matched"] and pd["role_cap_matched"]
                packed = bool(pd["pack"]) and all(pd["pack"].values())
                comparisons.append({"case": dp["name"], "dp": dp["epoch"], "pd": pd["epoch"],
                                    "evidence": "MEASURED_ONLINE" if control and packed else "DIAGNOSTIC", "width": dp["width"],
                                    "method": dp["decoder"], "model": dp["model"], "n": dp["n"],
                                    "trace_sha256": dp["trace_sha256"],
                                    "qps": dp["qps"], "gpus": dp["gpus"], "series": dp["series"],
                                    "same_role_cap": control and set(dp["caps"].values()) == set(pd["caps"].values()),
                                    "same_target_pages": set(dp["target_blocks"].values()) == set(pd["target_blocks"].values()),
                                    "valid_architectures": valid, "delta_dp_minus_pd_ms": deltas,
                                    "fraction_change_from_pd": relative,
                                    "fastest_feasible": min(feasible, key=lambda r: r["e2e_ms"]["p95"])["mode"] if feasible else None,
                                    "goodput_delta": dp["goodput"] - pd["goodput"],
                                    "score_choice": max((dp, pd), key=score)["mode"],
                                    **paired_summary(pairs, 358)})
    return comparisons


def crossed_widths(root, online, comparisons):
    """Compare the architecture gap across width changes on identical arrivals."""
    index = {(arm["epoch"], arm["name"]): arm for arm in online}
    groups = defaultdict(dict)
    for row in comparisons:
        arms = [index[row[role], row["case"]] for role in ("dp", "pd")]
        if (row["series"] not in {"primary", "secondary", "mid-r1", "mid-r2", "mid-pressure", "pressure-r2"} or row["gpus"] != 2
                or row["model"] != "dense" or row["method"] not in {"ar", "eagle3"}
                or row["evidence"] != "MEASURED_ONLINE" or not row["same_role_cap"]
                or any(x["series"] != row["series"] for x in arms)):
            continue
        key = tuple(row[field] for field in ("series", "case", "qps", "n", "trace_sha256"))
        groups[key][row["width"]] = row, arms

    result = []
    for (series, case, qps, n, trace_hash), group in groups.items():
        for low, high in ((0, 3), (1, 3), (3, 5), (1, 5)):
            if low not in group or high not in group:
                continue
            a, a_arms = group[low]
            b, b_arms = group[high]
            by_request = {r[0]["id"]: r for r in paired_data(root, *b_arms)}
            values = []
            for pair in paired_data(root, *a_arms):
                if other := by_request.get(pair[0]["id"]):
                    values.append(tuple(1000 * (r["finish"] - r["arrival"]) for r in pair + other))
            wa, wb = a["delta_dp_minus_pd_ms"]["e2e_ms"], b["delta_dp_minus_pd_ms"]["e2e_ms"]
            result.append({"series": series, "case": case, "qps": qps, "n": n, "trace_sha256": trace_hash,
                           "widths": [low, high], "evidence": "TRACE_ANALYSIS", "joint_completions": len(values),
                           "gaps_ms": [wa, wb], "change_in_gap_ms": wb - wa,
                           "change_ci95_ms": block_interval(values, (-1, 1, 1, -1), 819),
                           "both_decode_feasible": all(len(r["valid_architectures"]) == 2 for r in (a, b))})
    return result


def restarts(root, online):
    stable = clean(online)
    contract = ("name", "mode", "method", "model", "width", "trace_sha256", "n", "qps", "apc", "natural", "runtime")
    indexed = {(r["series"], *(r[key] for key in contract)): r
               for r in stable if r["series"] in {"primary", "fixed-long", "mid-pressure"}}
    pairs = []
    for trial in stable:
        if trial["series"].startswith("repeat-"):
            source = "primary"
        elif trial["series"] == "fixed-check":
            source = "fixed-long"
        elif trial["series"] == "pressure-r2":
            source = "mid-pressure"
        else:
            continue
        baseline = indexed.get((source, *(trial[key] for key in contract)))
        if baseline is None or any(baseline[key] != trial[key] for key in ("caps", "device_uuids", "pack", "target_blocks")):
            continue
        pairs.append({"reference": baseline["epoch"], "repeat": trial["epoch"], "method": trial["method"],
                      "mode": trial["mode"], "width": trial["width"], "case": trial["name"], "evidence": "CORRECTNESS_ONLY",
                      **paired_summary(paired_data(root, baseline, trial), 358)})
    return pairs


def clean_brackets(root, online):
    records = {(row["epoch"], row["name"]): row for row in online if row["finished"] and row["series"] == "geometry"}
    results = []
    for (epoch, name), before in records.items():
        if not name.endswith("_clean_before"):
            continue
        case = name.removesuffix("_clean_before")
        after = records.get((epoch, case + "_clean_after"))
        if after:
            results.append({"epoch": epoch, "case": case, "mode": before["mode"], "method": before["decoder"],
                            "width": before["width"], "evidence": "CORRECTNESS_ONLY",
                            **paired_summary(paired_data(root, before, after), 358)})
    return results


def observer_guard(before, observed, after):
    shifts = {}
    for name, tail in TAILS.items():
        a, sample, b = (row[name][tail] for row in (before, observed, after))
        if sample is not None and a is not None and b is not None and a + b:
            shifts[name] = abs(sample * 2 / (a + b) - 1)
    shifts["wall_s"] = abs(2 * observed["wall_s"] / (before["wall_s"] + after["wall_s"]) - 1)
    qualified = max(shifts.values()) <= .05 and all(r["completed"] == r["n"] for r in (before, observed, after))
    return shifts, qualified


def observer_checks(root, online):
    records = {(a["epoch"], a["name"]): a for a in online}
    tests, scopes = [], []
    for file in sorted(root.glob("*/result/*-observer.json")):
        epoch = file.parent.parent.name
        case = file.stem.removesuffix("-observer")
        if any((epoch, case + suffix) not in records for suffix in ("_clean_before", "_observer", "_clean_after")):
            continue
        geometry = read(file)
        before, observed, after = (records[epoch, case + name]
                                   for name in ("_clean_before", "_observer", "_clean_after"))
        guards, qualified = observer_guard(before, observed, after)
        if not all(worker and "geometry" in worker[0] for worker in geometry.values()):
            if all(worker and "events" in worker[0] for worker in geometry.values()):
                scopes.append(scope_receipt(file, root, geometry, observed, guards, qualified))
            continue
        roles = {role: workers[0]["geometry"] for role, workers in geometry.items()}
        totals = defaultdict(float)
        role_info = {}
        for role, values in roles.items():
            phases = values["phases"]
            pure = phases.get("pure", {})
            requests = values["requests"].values()
            commit_rows = sum(r.get("verify_tokens", 0) for r in requests)
            commit_rounds = sum(r.get("verify_commits", 0) for r in requests)
            role_info[role] = {"phases": phases, "observed_requests": len(requests),
                               "verify_tokens": commit_rows, "verify_commits": commit_rounds,
                               "active_decoders": values["active_decoders"],
                               "large_pure_spells": summary((r[1] - r[0]) / 1e6 for r in values["pure_prefill_spells"] if r[3] > 128),
                               "pure_spells_ms": summary((r[1] - r[0]) / 1e6 for r in values["pure_prefill_spells"]),
                               "engine_inter_commit_ms": summary(v / 1e6 for v in values["inter_commit_gap_ns"]),
                               "pending": values["pending"]}
            totals["prefill_rows"] += sum(v["prefill_rows"] for v in phases.values())
            totals["pure_rows"] += pure.get("prefill_rows", 0)
            totals["large_rows"] += pure.get("large_rows", 0)
            totals["attempted_tokens"] += sum(r.get("tokens", 0) for r in requests)
            if role.startswith(("D", "R")):
                totals["delivery_tokens"] += sum(r.get("tokens", 0) for r in requests)
                totals["verify_tokens"] += commit_rows
                totals["verify_commits"] += commit_rounds
                totals["accepted"] += sum(r.get("accepted", 0) for r in requests)
                totals["proposals"] += sum(r.get("proposals", 0) for r in requests)
        active = totals["verify_commits"]
        emitted = round(observed["wall_s"] * observed["output_tokens_per_s"])
        complete_counter = totals["delivery_tokens"] == emitted and not any(v["pending"] for v in roles.values())
        tests.append({"epoch": epoch, "case": case, "decoder": observed["decoder"], "model": observed["model"],
                      "mode": observed["mode"], "width": observed["width"], "qps": observed["qps"], "n": observed["n"],
                      "evidence": "TRACE_ANALYSIS" if qualified and complete_counter else "DIAGNOSTIC",
                      "guards": guards, "complete_counter": complete_counter,
                      "totals": dict(totals), "roles": role_info,
                      "exact_committed_per_verify_round": totals["verify_tokens"] / active if active else None,
                      "pure_prefill_share": totals["pure_rows"] / totals["prefill_rows"] if totals["prefill_rows"] else None,
                      "large_pure_share": totals["large_rows"] / totals["prefill_rows"] if totals["prefill_rows"] else None,
                      "path": str(file.relative_to(root))})
    return tests, scopes


def scope_receipt(file, root, device, observed, shifts, qualified):
    costs = {}
    for role, ranks in device.items():
        grouped = defaultdict(list)
        for event in ranks[0]["events"]:
            if not event["queries"]:
                continue
            prefill = sum(event.get("prefill_rows", {}).values())
            verification = bool(event.get("verifier_draft_rows", 0))
            if prefill == event["queries"]:
                phase = "pure-large" if prefill > 128 else "pure-small"
            elif prefill:
                phase = "mixed-verify" if verification else "mixed-ar"
            else:
                phase = "verify" if verification else "ar"
            grouped[phase, event["phase"]].append(event["cuda_ms"])
        costs[role] = {f"{phase}/{scope}": summary(values) for (phase, scope), values in grouped.items()}
    return {"epoch": observed["epoch"], "case": observed["name"].removesuffix("_observer"), "mode": observed["mode"],
            "decoder": observed["decoder"], "width": observed["width"], "roles": costs,
            "evidence": "TRACE_ANALYSIS" if qualified else "DIAGNOSTIC", "guards": shifts,
            "sample_stride": [rank[0].get("sample_stride", 1) for rank in device.values()],
            "path": str(file.relative_to(root))}


def capacity(root):
    results = decode_bursts(root)
    for trial in results:
        item = root / trial["epoch"] / "result" / f"{trial['case']}-decode-capacity.json"
        source = read(item)
        valid = [r for r in source["requests"] if not r["error"] and len(r["tokens"]) == r["output_tokens"]]
        trial["first_token_ms"] = summary((r["times"][0] - r["d_submit"]) * 1000 for r in valid)
        trial["generation_span_ms"] = summary((r["times"][-1] - r["times"][0]) * 1000 for r in valid)
        trial["post_first_tokens_per_s"] = ((sum(len(r["tokens"]) - 1 for r in valid) /
                                             (max(r["times"][-1] for r in valid) - min(r["times"][0] for r in valid)))
                                            if valid and len(valid[0]["tokens"]) > 1 else None)
    return results


def switches(root):
    result = []
    for file in sorted(root.glob("*/result/switch-timings.json")):
        for record in read(file):
            new = record["new_startup"]
            queued = record["queued_request"]
            result.append({"epoch": file.parent.parent.name, "direction": f"{record['old_mode']}-to-{record['new_mode']}",
                           "index": record["switch_index"], "evidence": record["evidence"],
                           "resident": record.get("resident", False),
                           "drain_s": record["drain_finished"] - record["close_admission"],
                           "cleanup_s": record["old_engines_stopped"] - record["drain_finished"],
                           "startup_s": new["health_ready"] - new["spawn_begin"],
                           "layout_s": new["layout_ready"] - new["health_ready"],
                           "queued_ttft_ms": queued["arrival_ttft_ms"], "queued_tpot_ms": queued["tpot_ms"],
                           "queued_max_gap_ms": max(queued["itl_ms"]),
                           "admission_delay_s": record["admission_delay_s"], "same_first_sequence": record["same_first_sequence"],
                           "received_kv_bytes_since_last_snapshot": record.get("received_kv_bytes_since_last_snapshot"),
                           "migrated_live_kv_bytes": record["migrated_live_kv_bytes"],
                           "placements": new["placements"], "path": str(file.relative_to(root))})
    return result


def correctness(root):
    quality_path = root / "task-quality.json"
    quality = [{k: v for k, v in r.items() if k != "requests"} for r in read(quality_path)] if quality_path.is_file() else []
    replay = []
    for path in sorted(root.glob("logits-*-k*/physical.jsonl")):
        complete = (path.parent / "state" / "complete.json").is_file()
        replay.append({"epoch": path.parent.name, "complete": complete, "path": str(path.relative_to(root)),
                       "evidence": "CORRECTNESS_ONLY" if complete else "DIAGNOSTIC",
                       "records": [r for r in rows(path) if r["kind"] == "divergence"]})
    return {"task_quality": quality, "teacher_forced": replay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    online, failures = scan(args.root)
    observers, scopes = observer_checks(args.root, online)
    pairs = matched_comparisons(args.root, online)
    result = {"online": online, "failed": failures, "paired": pairs, "crossed_widths": crossed_widths(args.root, online, pairs),
              "observers": observers, "scopes": scopes, "decode_bursts": capacity(args.root),
              "switches": switches(args.root), "restarts": restarts(args.root, online),
              "clean_brackets": clean_brackets(args.root, online), "correctness": correctness(args.root)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
