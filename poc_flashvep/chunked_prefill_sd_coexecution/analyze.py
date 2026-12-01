"""Report same-load serving, matched forwards and request-level interference."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
import re
from statistics import median

from ..pd_sd_composability_discovery.analyze import (
    cohort, decode_pass, request_number, rows, success, summary,
)


def load(path):
    return json.loads(path.read_text())


def online(root):
    results, failures = [], []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        state = directory / "state"
        if (state / "failure.json").exists():
            failures.append({"epoch": directory.name, "status": load(state / "failure.json")})
        result = directory / "result"
        if not (result / "controller.json").exists():
            continue
        contract = load(result / "controller.json")
        layout = load(result / "kv_layout.json") if (result / "kv_layout.json").exists() else {}
        target = {
            role: workers[0]["scheduled_target_tokens"]
            for role, workers in layout.items() if "scheduled_target_tokens" in workers[0]
        }
        budget = re.search(r"-c(\d+)(?:-|$)", directory.name)
        if budget and target and contract["mode"] == "dp" and set(target.values()) != {int(budget[1])}:
            raise ValueError(f"{directory.name} target cap differs from its registered control")
        for path in sorted(result.glob("*/run.json")):
            records = rows(path.with_name("requests.jsonl"))
            suite = load(path)
            if len(records) != suite["count"] or len({r["id"] for r in records}) != len(records):
                raise ValueError(f"Incomplete or duplicate raw requests at {path}")
            report = cohort(path.parent, contract, directory.name, records)
            report.update(model="moe" if "-moe-" in directory.name else "dense",
                          gpus=len(layout) or suite["prefill_workers"] + suite["decode_workers"],
                          target_caps=target, mixed_cap=contract.get("mixed_chunk_cap"),
                          routing=contract.get("replica_routing", "least-requests"),
                          status="complete" if (state / "complete.json").exists() else "partial",
                          decode_fraction=report["decoded_pass"] / report["n"],
                          actual_cache={role: worker[0].get("effective_cache_tokens")
                                        for role, worker in layout.items()},
                          cache_layout={role: {k: worker[0].get(k) for k in ("kv_layout", "packed_allocated",
                                                                            "allocated_cache_bytes", "connector")}
                                        for role, worker in layout.items()},
                          observer_path=f"{directory.name}/result/{path.parent.name}")
            by_port = defaultdict(list)
            for row in records:
                by_port[row["D_port"]].append(row)
            report["replicas"] = {
                str(port): {"requests": len(group), "decode_pass": sum(decode_pass(r) for r in group),
                            "input_tokens": sum(r["input"] for r in group),
                            "committed_tokens": sum(len(r["tokens"]) for r in group if success(r)),
                            "ttft": summary(r["arrival_ttft_ms"] for r in group if success(r)),
                            "positive_gap": summary(gap for r in group if success(r) for gap in r["itl_ms"] if gap > 0)}
                for port, group in by_port.items()
            }
            results.append(report)
    return results, failures


def selection(arms):
    grouped = defaultdict(list)
    for arm in arms:
        if arm["epoch"].startswith("pilot-") and arm["status"] == "complete":
            grouped[arm["method"], arm["name"]].append(arm)
    best = {}
    for (method, name), candidates in grouped.items():
        # If no control met the stall SLO, use the best attainment control.
        cand = max(candidates, key=lambda c: (
            c["decode_fraction"] >= .95,
            c["goodput"] if c["decode_fraction"] >= .95 else c["decode_fraction"],
            c["goodput"], -c["positive_gap_ms"]["p99"],
        ))
        best[f"{method}/{name}"] = {
            "epoch": cand["epoch"], "target": next(iter(cand["target_caps"].values())),
            "fraction": cand["decode_fraction"], "goodput": cand["goodput"],
        }
    return best


def finite_rate_limits(arms):
    groups = defaultdict(list)
    for arm in arms:
        if arm["epoch"].startswith("ladder-") and arm["status"] == "complete":
            group = (arm["mode"], arm["method"], arm["name"].split("-", 1)[0])
            groups[group].append(arm)
    output = []
    for (mode, method, workload), records in sorted(groups.items()):
        valid = [arm for arm in records if arm["decode_fraction"] >= .95 and arm["completed"] == arm["n"]]
        point = max(valid, key=lambda a: a["qps"]) if valid else None
        output.append({
            "mode": mode, "method": method, "workload": workload, "evidence": "MEASURED_ONLINE",
            "tested_rates": sorted(a["qps"] for a in records),
            "highest_passing": ({k: point[k] for k in ("epoch", "qps", "realized_qps", "decoded_pass", "n",
                                                        "e2e_ms", "goodput", "request_throughput",
                                                        "input_tokens_per_s", "output_tokens_per_s")}
                                if point else None),
            "finite_cohort": True,
        })
    return output


def paired_result(root, a, b):
    left, right = ({r["id"]: r for r in rows(root / arm["observer_path"] / "requests.jsonl")} for arm in (a, b))
    if left.keys() != right.keys():
        raise ValueError("A paired control must use the identical request identities")
    keys = sorted(left, key=lambda r: left[r]["arrival"])
    paired = [(left[k], right[k]) for k in keys if success(left[k]) and success(right[k])]
    disagreements = []
    first = []
    for ref, trial in paired:
        if ref["tokens"] == trial["tokens"]:
            continue
        n = min(len(ref["tokens"]), len(trial["tokens"]))
        index = next((i for i in range(n) if ref["tokens"][i] != trial["tokens"][i]), n)
        first.append(index)
        disagreements.append({"id": ref["id"], "position": index,
                              "reference": ref["tokens"][index] if index < len(ref["tokens"]) else None,
                              "trial": trial["tokens"][index] if index < len(trial["tokens"]) else None})
    delta = [(t["finish"] - t["arrival"] - r["finish"] + r["arrival"]) * 1000 for r, t in paired]
    rng = Random(531)
    block = min(8, len(delta))
    means = []
    if block:
        snippets = [delta[i:i + block] for i in range(len(delta) - block + 1)]
        for _ in range(500):
            sample = [d for chosen in rng.choices(snippets, k=(len(delta) + block - 1) // block) for d in chosen]
            means.append(sum(sample[:len(delta)]) / len(delta))
    means.sort()
    return {"reference": a["epoch"], "trial": b["epoch"], "case": b["name"],
            "n": len(left), "paired_complete": len(paired), "equal_sequences": len(paired) - len(first),
            "first_divergence": summary(first), "divergences": disagreements[:12],
            "e2e_paired_delta_ms": summary(delta), "e2e_mean_delta_ci95_ms":
                [means[int(.025 * len(means))], means[int(.975 * len(means))]] if means else None}


def comparable_pairs(root, arms):
    by_contract = defaultdict(list)
    for arm in arms:
        if arm["evidence"] == "MEASURED_ONLINE" and arm["status"] == "complete" and not any(
            part in arm["name"] for part in ("_clean_before", "_clean_after", "_observer")
        ):
            key = tuple(arm[k] for k in ("trace_sha256", "n", "qps", "model", "runtime", "gpus", "apc", "natural"))
            by_contract[key].append(arm)
    pairs = []
    for group in by_contract.values():
        for mode in ("dp", "pd"):
            ar = [a for a in group if a["mode"] == mode and a["method"] == "ar"]
            references = ar or [a for a in group if a["method"] == "ar"]
            if not references:
                continue
            reference = max(references, key=lambda a: (a["decode_fraction"] >= .95, a["goodput"]))
            for trial in group:
                if trial["mode"] == mode and trial is not reference:
                    pairs.append(paired_result(root, reference, trial))
    return pairs


def matched_restart_pairs(root, arms):
    """Keep the fixed-cap comparison distinct from per-cell baseline selection."""
    records = {(arm["epoch"], arm["name"]): arm for arm in arms if arm["status"] == "complete"}
    output = []
    work = {
        "long": ("matched-dense-dp-ar-c128-long", [
            ("ladder-dense-dp-ar-c128-long", "long-1.85", "Native A/A"),
        ]),
        "short": ("matched-dense-dp-ar-c256-short", [
            ("matched-dense-dp-eagle3-c256-short", "short", "Same cap"),
            ("matched-dense-dp-dflash-c256-short", "short", "Same cap"),
            ("confirm-dense-dp-ar-c256-r2", "short", "Native A/A"),
            ("confirm-dense-dp-ar-c256-r3", "short", "Native A/A"),
        ]),
    }
    for case, (epoch, trials) in work.items():
        ref = records.get((epoch, case))
        if ref is None:
            continue
        for trial_epoch, trial_case, label in trials:
            trial = records.get((trial_epoch, trial_case))
            if trial is not None and ref["trace_sha256"] == trial["trace_sha256"]:
                output.append(paired_result(root, ref, trial) | {"comparison": label})
    native = records.get(("confirm-dense-dp-dflash-c256-native-long512", "long"))
    intervention = records.get(("confirm-dense-dp-dflash-c256-contextonly-long512", "long"))
    if native and intervention and native["trace_sha256"] == intervention["trace_sha256"]:
        output.append(paired_result(root, native, intervention) | {"comparison": "Matched-skip intervention"})
    for method in ("eagle3", "dflash"):
        standard = records.get((f"matched-dense-dp-{method}-c128-long", "long"))
        adaptive = records.get((f"phaseaware-dense-dp-{method}-c8192-mixed128-long", "long"))
        if standard and adaptive and standard["trace_sha256"] == adaptive["trace_sha256"]:
            output.append(paired_result(root, standard, adaptive) | {"comparison": "Identical SD, phase-aware chunking"})
    pd = records.get(("confirm-dense-pd-dflash-c8192-contextonly-long512", "long512"))
    aggregate = records.get(("phaseaware-dense-dp-eagle3-c8192-mixed128-long-r3", "long512"))
    if pd and aggregate and pd["trace_sha256"] == aggregate["trace_sha256"]:
        output.append(paired_result(root, pd, aggregate) | {"comparison": "Matched workload N512"})
    return output


def profile_guard(before, profile, after):
    metrics = (
        ("ttft_ms", "p95"), ("tpot_ms", "p95"), ("e2e_ms", "p95"),
        ("positive_gap_ms", "p99"), ("wall_s", None),
    )
    difference = {}
    for key, rank in metrics:
        a, b, c = [value[key][rank] if rank else value[key] for value in (before, profile, after)]
        if a is None and b is None and c is None:
            continue
        if any(value is None for value in (a, b, c)):
            difference[key] = 1
            continue
        average = (a + c) / 2
        difference[key] = abs(b / average - 1) if average > 0 else 1
    return {"maximum": max(difference.values()), "absolute_fractional_change": difference,
            "qualified": max(difference.values()) <= .05 and
            before["completed"] == profile["completed"] == after["completed"] == profile["n"]}


def iteration_mix(capture, clients):
    """Match worker CUDA events and engine commits using the recorded batch identity."""
    steps = {event["iteration"]: event for event in capture["engine"]["events"] or ()
             if event["event"] == "schedule" and event["query_rows"]}
    gpu = defaultdict(dict)
    phase_counts = Counter()
    for event in capture["events"]:
        index = event.get("iteration")
        if index in steps:
            gpu[index][event["phase"]] = event
        phase_counts[event["phase"]] += 1
    measures = defaultdict(lambda: defaultdict(list))
    by_index = {}
    for index, stages in gpu.items():
        target = stages.get("target")
        if not target or "prefill_rows" not in target or target["rows"] != steps[index]["query_rows"]:
            continue
        p = sum(target["prefill_rows"].values())
        d = target["queries"] - p
        effective = target["verifier_draft_rows"]
        tag = ("prefill_verify" if p and effective else "prefill_ar" if p and d else
               "prefill" if p else "verify" if effective else "ar")
        point = {"iteration": index, "tag": tag, "prefill_rows": p, "decode_rows": d,
                 "verification_draft_rows": effective, "graph": target["graph"],
                 "target_ms": target["cuda_ms"], "target_host_ns": target["start_ns"],
                 "scheduled_ns": steps[index]["start_ns"],
                 "draft_ms": stages.get("draft", {}).get("cuda_ms", 0),
                 "context_kv_ms": stages.get("context_kv_projection", {}).get("cuda_ms", 0),
                 "feature_fusion_ms": stages.get("draft_feature_fusion", {}).get("cuda_ms", 0),
                 "unfinished_prefill_requests": len(target.get("unfinished_prefills", ())),
                 "request_count": len(target["rows"]),
                 "sampler_ms": stages.get("sample", {}).get("cuda_ms", 0)}
        by_index[index] = point
        for key in ("prefill_rows", "decode_rows", "verification_draft_rows", "target_ms", "draft_ms",
                    "sampler_ms", "context_kv_ms", "feature_fusion_ms", "unfinished_prefill_requests", "request_count"):
            measures[tag][key].append(point[key])
        measures[tag]["graphs"].append(point["graph"])
    commits = defaultdict(list)
    batch_commits = {}
    actual_rounds = defaultdict(list)
    rounds_by_tag = defaultdict(lambda: defaultdict(list))
    waiting_rounds = []
    commit_per_request = defaultdict(list)
    for event in capture["engine"]["events"] or ():
        if event["event"] == "spec_round":
            for key in ("eligible", "scheduled", "accepted"):
                actual_rounds[key].append(event[key])
            waiting_rounds.append(event)
        elif event["event"] == "commit":
            index = event.get("iteration")
            batch_commits[index] = (event["ns"], sum(event["tokens"].values()))
            if (point := by_index.get(index)) is not None:
                tag = point["tag"]
                for record in waiting_rounds:
                    for key in ("eligible", "scheduled", "accepted"):
                        rounds_by_tag[tag][key].append(record[key])
                commit_per_request[tag].extend(event["tokens"].values())
            waiting_rounds.clear()
            for rid, count in event["tokens"].items():
                commits[request_number(rid)].append((event["ns"], count, index))
    gaps = defaultdict(list)
    waited = defaultdict(list)
    combined_cost = defaultdict(float)
    combined_commits = Counter()
    standalone_gaps = []
    audit = []
    for client in clients:
        seq = commits[client["study_request_index"]]
        if not seq or sum(count for _, count, _ in seq) != len(client["tokens"]):
            continue
        for a, b in zip(seq, seq[1:]):
            step = by_index.get(b[2])
            if step is None:
                continue
            delta = (b[0] - a[0]) / 1e6
            gaps[step["tag"]].append(delta)
            wait = (step["target_host_ns"] - a[0]) / 1e6
            waited[step["tag"]].append(wait)
            audit.append({"request": client["id"], "commit_ns": b[0], "previous_commit_ns": a[0],
                          "tokens": b[1], "gap_ms": delta, "host_forward_start_delta_ms": wait, **step})
            standalone_gaps.append(delta)
    for key, step in by_index.items():
        ns, committed = batch_commits.get(key, (None, 0))
        step.update(commit_ns=ns, committed=committed)
        combined_cost[step["tag"]] += step["target_ms"] + step["draft_ms"] + step["sampler_ms"]
        combined_commits[step["tag"]] += committed
    big = sorted(audit, key=lambda r: r["gap_ms"], reverse=True)
    ordered = sorted(by_index.values(), key=lambda x: x["target_host_ns"])
    center = next((i for i, step in enumerate(ordered) if step["tag"] in ("prefill_verify", "prefill_ar")), 8)
    draft_pool = [step for step in ordered if step["draft_ms"] > 0]
    with_partial = [step for step in draft_pool if step["unfinished_prefill_requests"]]
    pure_partial = [step for step in with_partial
                    if step["unfinished_prefill_requests"] == step["request_count"]]
    native_cost = sum(step["target_ms"] + step["draft_ms"] + step["sampler_ms"] for step in ordered)

    def exclusive_after_context(steps):
        return sum(max(0, step["draft_ms"] - step["context_kv_ms"] - step["feature_fusion_ms"]) for step in steps)

    return {
        "joined_target_steps": len(by_index), "recorded_target_steps": phase_counts["target"],
        "truncated": capture["truncated"] or capture["engine"]["truncated"],
        "mix": {tag: {
            field: dict(Counter(values)) if field == "graphs" else summary(values)
            for field, values in record.items()
        } | {"steps": len(record["target_ms"]), "committed_tokens": combined_commits[tag],
             "prefill_rows_total": sum(record["prefill_rows"]), "decode_rows_total": sum(record["decode_rows"]),
             "prefill_rows_from_steps_above_128": sum(n for n in record["prefill_rows"] if n > 128),
             "tokens_per_nonempty_request_commit": summary(commit_per_request[tag]),
             "speculative_rounds": {key: summary(values) for key, values in rounds_by_tag[tag].items()},
             "gpu_ms_per_commit": combined_cost[tag] / combined_commits[tag] if combined_commits[tag] else None,
             "engine_commit_gap_ms": summary(gaps[tag]), "engine_commit_gaps": len(gaps[tag]),
             "pre_forward_host_delta_ms": summary(waited[tag])}
                for tag, record in measures.items()},
        "actual_speculation": {key: summary(vals) for key, vals in actual_rounds.items()},
        "draft_context_analysis": {
            "steps_with_a_draft_scope": len(draft_pool),
            "all_unfinished_prefill_steps": len(pure_partial),
            "mixed_steps_with_unfinished_prefill": len(with_partial) - len(pure_partial),
            "pure_partial_draft_ms": sum(step["draft_ms"] for step in pure_partial),
            "pure_partial_dflash_upper_ms": exclusive_after_context(pure_partial),
            "mixed_dflash_upper_ms": exclusive_after_context(step for step in with_partial
                                                               if step["tag"] in ("prefill_ar", "prefill_verify")),
            "observed_target_draft_sample_ms": native_cost,
        },
        "engine_inter_commit_ms": summary(standalone_gaps), "tail_examples": big[:8],
        "timeline": ordered[max(0, center - 8):center + 32],
    }


def light_engine(data, clients):
    ids = {row["study_request_index"]: len(row["tokens"]) for row in clients}
    schedules, commits, categories = {}, defaultdict(list), Counter()
    retired, prefill, large = set(), Counter(), Counter()
    for event in data["events"] or ():
        if event["event"] == "schedule" and event["query_rows"]:
            p = sum(event["prefill_rows"].values())
            d = sum(event["query_rows"].values()) - p
            reserved = sum(event["reserved_proposals"].values())
            label = ("prefill_verify_slots" if p and reserved else "prefill_ar" if p and d else
                     "prefill" if p else "verify_slots" if reserved else "ar")
            schedules[event["iteration"]] = (label, p)
            categories[label] += 1
        elif event["event"] == "commit":
            index = event["iteration"]
            if index in schedules and index not in retired:
                label, p = schedules[index]
                retired.add(index)
                prefill[label] += p
                if p > 128:
                    large[label] += p
            for req, count in event["tokens"].items():
                commits[request_number(req)].append((event["ns"], count, event["iteration"]))
    groups = defaultdict(list)
    for req, tokens in ids.items():
        seq = commits[req]
        if sum(q for _, q, _ in seq) != tokens:
            continue
        for before, after in zip(seq, seq[1:]):
            if after[2] in schedules:
                label = schedules[after[2]][0]
                groups[label].append((after[0] - before[0]) / 1e6)
    return {"scheduled_batches": dict(categories), "inter_commit_ms": {k: summary(v) for k, v in groups.items()},
            "committed_gaps": {k: len(v) for k, v in groups.items()}, "truncated": data["truncated"],
            "retired_batches": len(retired), "scheduled_prefill_rows": dict(prefill),
            "prefill_rows_from_steps_above_128": dict(large)}


def worker_samples(path):
    queue_path = path / "queues.jsonl"
    gpu_path = path / "gpu.jsonl"
    queues, gpus = defaultdict(list), defaultdict(list)
    if queue_path.exists():
        for sample in rows(queue_path):
            queues[sample["rank"]].append(sample)
    if gpu_path.exists():
        for sample in rows(gpu_path):
            gpus[sample["uuid"]].append(sample)
    queue_fields = ("num_requests_running", "num_requests_waiting", "num_requests_waiting_by_reason:capacity",
                    "kv_cache_usage_perc")
    report = {}
    for role, queue in queues.items():
        command = path.parent / f"{role}_command.json"
        device = load(command).get("physical") if command.exists() else None
        raw = gpus.get(device, [])
        gpu_fields = ("sm_util_pct", "tensor_util_pct", "dram_bw_pct", "nvlink_rx_mib_s", "nvlink_tx_mib_s")
        report[role] = {
            "queue_samples": len(queue), "gpu_samples": len(raw), "gpu_uuid": device,
            "queue": {field: summary(sample[f"vllm:{field}"] for sample in queue if f"vllm:{field}" in sample)
                      for field in queue_fields},
            "gpu": {f: summary(v[f] for v in raw if isinstance(v.get(f), (int, float))) for f in gpu_fields},
        }
    return report


def observations(root, online_results):
    by_epoch_case = {(arm["epoch"], arm["name"]): arm for arm in online_results}
    results = []
    for arm in online_results:
        if not arm["name"].endswith("_observer"):
            continue
        original = arm["name"].removesuffix("_observer")
        epoch = arm["epoch"]
        clean = (by_epoch_case.get((epoch, original + "_clean_before")),
                 by_epoch_case.get((epoch, original + "_clean_after")))
        out = root / epoch / "result"
        observer = out / f"{original}-observer.json"
        if not all(clean) or not observer.exists():
            continue
        guard = profile_guard(clean[0], arm, clean[1])
        reports = load(observer)
        clients = list(filter(success, rows(out / arm["name"] / "requests.jsonl")))
        if any("v2_draft" in rank[0] for rank in reports.values()):
            v2 = {}
            for role, rank in reports.items():
                phases = defaultdict(list)
                for step in rank[0]["v2_draft"]:
                    name = ("context_only" if step["proposal_budget"] == 0 else "mixed_query"
                            if 0 < step["prefilling_reqs"] < step["requests"] else "prefill_query"
                            if step["prefilling_reqs"] else "decode_query")
                    phases[name].append(step["cuda_ms"])
                v2[role] = {tag: {"count": len(values), "draft_cuda_ms": summary(values)}
                            for tag, values in phases.items()}
            results.append({"epoch": epoch, "name": original, "guard": guard, "v2_draft": v2,
                            "evidence": "TRACE_ANALYSIS" if guard["qualified"] and
                            not any(rank[0]["truncated"] for rank in reports.values()) else "DIAGNOSTIC"})
            continue
        if any("light_engine" in rank[0] for rank in reports.values()):
            data = {role: light_engine(rank[0]["light_engine"], clients) for role, rank in reports.items()}
            results.append({"epoch": epoch, "name": original, "guard": guard, "light_engine": data,
                            "method": arm["method"],
                            "evidence": "TRACE_ANALYSIS" if guard["qualified"] and
                            all(not value["truncated"] and sum(value["scheduled_batches"].values()) > 0 and
                                value["retired_batches"] / sum(value["scheduled_batches"].values()) >= .99
                                for value in data.values()) else "DIAGNOSTIC"})
            continue
        devices = {role: iteration_mix(rank[0], clients) for role, rank in reports.items() if role.startswith("R")}
        joined = sum(d["joined_target_steps"] for d in devices.values())
        target = sum(d["recorded_target_steps"] for d in devices.values())
        worker_observations = worker_samples(out / arm["name"])
        qualified = guard["qualified"] and target > 0 and joined / target >= .99 and not any(
            item["truncated"] for item in devices.values()
        )
        results.append({"epoch": epoch, "name": original, "guard": guard, "devices": devices,
                        "evidence": "TRACE_ANALYSIS" if qualified else "DIAGNOSTIC",
                        "joined": joined, "target": target, "qps": arm["qps"], "method": arm["method"],
                        "gpus": arm["gpus"], "clients": arm["completed"], "target_caps": arm["target_caps"],
                        "worker_samples": worker_observations})
    return results


def physical(root):
    output = []
    for path in sorted(root.glob("physical-*/physical.jsonl")):
        records = rows(path)
        environment, *data = records
        for record in data:
            if record["kind"] != "comparison":
                continue
            row = {key: record[key] for key in ("prefill", "context", "batch", "width")}
            cycles = record["clean"]
            measures = defaultdict(list)
            marginal, extra, displace = [], [], []
            for cycle in cycles:
                for key, value in cycle.items():
                    measures[key].append(value["target_sample_gpu_ms"])
                if "M4" in cycle:
                    marginal.append(measures["M4"][-1] - measures["M0"][-1])
                    extra.append(measures["M3"][-1] - measures["M0"][-1])
                if "F4" in cycle:
                    displace.append(measures["F4"][-1] - measures["M0"][-1])
            matches, tested = 0, 0
            for cycle in cycles:
                if "M4" in cycle:
                    matches += sum(cycle["M2"]["greedy"][rid] == tokens for rid, tokens in cycle["M4"]["greedy"].items())
                    tested += len(cycle["M4"]["greedy"])
            row.update(epoch=path.parent.name, model="moe" if "-moe-" in path.parent.name else "dense",
                       method=environment["kwargs"]["method"], eager=environment["kwargs"]["eager_operators"],
                       evidence="MEASURED_PHYSICAL", shapes={name: data["graph"] for name, data in cycles[-1].items()},
                       ms={key: summary(values) for key, values in measures.items()},
                       marginal_verify_ms=summary(marginal), marginal_ar_ms=summary(extra),
                       fixed_total_delta_ms=summary(displace), equal_commit_sequences=[matches, tested],
                       commits_per_decoder={name: summary(len(result) for cycle in cycles
                                                         for result in cycle[name]["greedy"].values())
                                            for name in measures if name != "M0"})
            if "operators" in record:
                clean_medians = {name: median(measures[name]) for name in measures}
                after = {name: median(cycle[name]["target_sample_gpu_ms"] for cycle in record["clean_after"])
                         for name in measures}
                guard = {
                    name: abs(median(cycle[name]["target_sample_gpu_ms"] for cycle in record["operators"]) /
                              ((clean_medians[name] + after[name]) / 2) - 1)
                    for name in measures
                }
                row["qualified_operators"] = max(guard.values()) <= .05
                row["operator_observer_change"] = guard
                row["operator_ms"] = {
                    name: {phase: summary(cycle[name]["phases_ms"][phase] for cycle in record["operators"])
                           for phase in record["operators"][0][name]["phases_ms"]}
                    for name in measures
                }
            output.append(row)
    return output


def gpm_and_residual(root, online_results):
    counters, residual = [], []
    for path in sorted(root.glob("physical-*/physical.jsonl")):
        for record in rows(path):
            if record["kind"] != "gpm":
                continue
            key = record["name"]
            control = (median(c[key]["target_sample_gpu_ms"] for c in record["before"]) +
                       median(c[key]["target_sample_gpu_ms"] for c in record["after"])) / 2
            observed = median(c[key]["target_sample_gpu_ms"] for c in record["sampled"])
            delta = abs(observed / control - 1)
            counters.append({
                "epoch": path.parent.name, **{k: record[k] for k in ("name", "context", "prefill", "batch", "width")},
                "observer_change": delta, "evidence": "MEASURED_PHYSICAL" if delta <= .05 else "DIAGNOSTIC",
                "nvml_gpm": record["nvml_gpm"], "duration_ms": record["duration_ms"],
            })
    for path in sorted(root.glob("residual-*/result/prefill16-observer.json")):
        epoch = path.parent.parent.name
        references = {r["name"]: r for r in online_results if r["epoch"] == epoch}
        labels = ["prefill16" + suffix for suffix in ("_clean_before", "_observer", "_clean_after")]
        if not all(name in references for name in labels):
            continue
        guard = profile_guard(*(references[name] for name in labels))
        perf = defaultdict(list)
        for rank in load(path).values():
            for worker in rank:
                for event in worker["events"]:
                    if event["queries"] == 8192 and len(event["rows"]) == 1:
                        perf[event["phase"]].append(event["cuda_ms"])
                        if "materialized_aux_bytes" in event:
                            perf["materialized_aux_bytes"].append(event["materialized_aux_bytes"])
        residual.append({"epoch": epoch, "guard": guard, "scope_ms": {k: summary(v) for k, v in perf.items()},
                         "evidence": "TRACE_ANALYSIS" if guard["qualified"] else "DIAGNOSTIC"})
    return counters, residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    online_results, failed = online(args.root)
    chosen = selection(online_results)
    if args.select:
        for name, value in sorted(chosen.items()):
            method, case = name.split("/")
            print(method, case, value["target"])
        return
    counters, residual = gpm_and_residual(args.root, online_results)
    summary_data = {"online": online_results, "failures": failed, "selection": chosen,
                    "observations": observations(args.root, online_results), "physical": physical(args.root),
                    "paired": comparable_pairs(args.root, online_results), "gpm": counters, "residual": residual,
                    "finite_rate_limits": finite_rate_limits(online_results),
                    "matched_restart_pairs": matched_restart_pairs(args.root, online_results)}
    body = json.dumps(summary_data, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body)
    else:
        print(body, end="")


if __name__ == "__main__":
    main()
