"""Preserve observer gates, explicit physical denominators, and streaming metrics."""

from collections import Counter
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from ..pd_prefill_acceleration_composability.benchmark import quantiles
from ..sd_pdv_motivation_discovery.analyze import (
    compare_gate, counters, device_fast, greedy, perf, read,
)
from ..sd_pdv_motivation_discovery.serve import summarize
from .activity import physical


def measured_window(path):
    files = sorted(path.glob("0*_*.json"))
    if len(files) != 3:
        raise ValueError("Clean/Profile/Clean receipts are incomplete")
    before, profile, after = map(read, files)
    if not all(x.get("summary") for x in (before, profile, after)):
        raise ValueError("A paired observer arm has no timing receipts")
    traces = sorted(path.glob("gpu*.csv"))
    plan=read(path/"plan.json")
    if len(traces) != len(plan["servers"]):
        raise ValueError("A worker did not produce a trace")
    tags = [read(f.with_suffix(".ranges.json")) for f in traces]
    lo, hi = profile["window"]
    left = max(lo, max(tag["clock_start"][1]*1e-9 for tag in tags))
    right = min(hi, min(tag["clock_end"][1]*1e-9 for tag in tags))
    if left >= right:
        raise ValueError("No common measured interval")
    coverage = (right-left)/(hi-lo)
    interval = {"zero": left, "rows": [{"done": right}]}
    mapped = all("activity_device_uuid" in tag for tag in tags)
    combined = physical(traces,left,right,with_samples=True,
                        focus_overlap=profile["layout"]=="pv_d2") if mapped else None
    devices = (combined["devices"] if combined else
               {trace.stem: device_fast(trace, interval) for trace in traces})
    if len(devices)!=2 or (profile.get("runtime")=="split_device_v2" and not mapped):
        raise ValueError("Both physical GPU identities must be available")
    active = Counter()
    for measure in devices.values():
        active.update(measure["active_ns"])
    total = sum(active.values())
    if not total:
        raise ValueError("No GPU activity in the capture interval")
    shares = {name: active[name]/total for name in ("P", "D", "V")}
    unknown = active["UNCLASSIFIED"]/total
    whole = compare_gate(before, profile, after)
    indices = profile["window_request_indices"]
    brief = None
    if len(indices) >= 4:
        cohorts = []
        for payload in (before, profile, after):
            data = payload | {"rows": [payload["rows"][i] for i in indices]}
            data["summary"] = summarize(data["rows"], data["rows"][0]["scheduled"])
            cohorts.append(data)
        brief = compare_gate(*cohorts)
    same_completions = all(x["summary"]["completed"] == x["summary"]["offered"]
                           for x in (before, profile, after))
    device_ok = (not combined["trace_errors"] if combined else
                 not any(d["invalid_timestamps"] or d["trace_errors"] for d in devices.values()))
    # Require the full offered cohort gate. The shorter cohort is a sensitivity check.
    valid = whole["passed"] and same_completions and device_ok and unknown <= .05 and coverage >= .98
    deployed = [x for x in profile["rows"] if left <= x["done"] < right and x["status"] == "OK"]
    emissions = sum(left <= t < right for row in profile["rows"] for t in row["token_times"])
    peer_bytes=(sum(combined["peer_copy_activity_bytes"].values())
                if combined and not combined["trace_errors"] and not tags[0].get("kernel_only")
                else None)
    regime = [name+"-heavy" for name,s in shares.items() if s >= .5]
    if all(.20 <= share <= .45 for share in shares.values()):
        regime.append("balanced")
    for a,b in (("P","D"),("P","V"),("D","V")):
        if min(shares[a],shares[b]) >= .25 and shares[a]+shares[b] >= .75:
            regime.append(a+"+"+b+"-heavy")
    return dict(
        evidence="QUALIFIED_PHYSICAL_PROFILE" if valid else "DIAGNOSTIC_PROFILE",
        workload=profile["workload"], qps=profile["qps"], k=profile["k"],
        method=profile["method"], layout=profile["layout"], source=str(path),
        collector=tags[0].get("collector","full_api"),
        kernel_only=tags[0].get("kernel_only",False),
        expected_seconds=hi-lo, measured_seconds=right-left, overlap_coverage=coverage,
        complete_offered_cohorts=same_completions, exact_tokens=whole["same_tokens"],
        full_gate=whole, optional_window_cohort_gate=brief, window_offered=len(indices),
        unknown=unknown, devices=devices, trace_gate=device_ok, stage_exclusive_ns=dict(active),
        physical_shares=shares, exclusive_gpu_ns=total, regimes=regime,
        completed_in_same_time_window=len(deployed), committed_in_same_time_window=emissions,
        gpu_ms_per_emitted_token={role: active[role]/emissions/1e6 for role in shares} if emissions else None,
        gpu_ms_per_window_completion={role: active[role]/len(deployed)/1e6 for role in shares}
        if deployed else None,
        peer_bytes_per_window_emitted_token=peer_bytes/emissions
        if emissions and peer_bytes is not None else None,
        cohort_speculation=counters(profile), source_run=perf(profile),
        cross_device=(dict(kernel_wall_overlap_ns=combined["kernel_wall_overlap_ns"],
                           short_actual_timeline=combined["short_actual_timeline"],
                           excerpt_offset_ns=combined["excerpt_offset_ns"],
                           peer_copy_activity_bytes=combined["peer_copy_activity_bytes"],
                           cross_engine_dv_overlap_ns=combined["cross_engine_dv_overlap_ns"],
                           trace_errors=combined["trace_errors"]) if combined else None),
    )


def summarize_run(path, data):
    result = perf(data)
    for field in ("ttft_ms", "tpot_ms", "e2e_ms", "inter_emission_ms"):
        result.update({field+"_"+k:v for k,v in data["summary"][field].items()})
    rows=data["rows"]
    completed=[r for r in rows if r["status"]=="OK"]
    inputs=[row["input_tokens"] for row in rows]
    outputs=[len(row["output_ids"]) for row in completed]
    token_gaps=[(b-a)*1000 for row in completed for a,b in
                zip(row["token_times"],row["token_times"][1:])]
    result.update(
        input_mean=mean(inputs) if inputs else None,
        output_mean=mean(outputs) if outputs else None,
        input_p50=quantiles(inputs)["p50"],input_p95=quantiles(inputs)["p95"],
        output_p50=quantiles(outputs)["p50"],output_p95=quantiles(outputs)["p95"],
        committed_gap_p99_ms=quantiles(token_gaps,(.99,))["p99"],
        zero_token_gaps=sum(x==0 for x in token_gaps),
        offered_window_s=data["summary"]["offered_last_arrival_s"],
        drain_inclusive_s=data["summary"]["first_arrival_to_drain_s"],
        failures=data["summary"]["failed"])
    result.update(
        source=str(path), method=data["method"], k=data.get("k"),
        workload=data["workload"], layout=data["layout"], qps=data["qps"],
        status=data["status"], runtime=data.get("runtime","native_or_legacy"),
        concurrent=data.get("peak_concurrent_client_requests"),
        manifest_sha256=data.get("manifest_sha256"),
    )
    if data.get("metrics_before") is not None:
        count = counters(data)
        result.update(acceptance=count["acceptance"], verify_rounds=count["rounds"],
                      proposed_tokens=count["proposed"], accepted_tokens=count["accepted"])
        if result["committed"] and count["rounds"]:
            result.update(proposed_per_committed=count["proposed"]/result["committed"],
                          verify_rounds_per_committed=count["rounds"]/result["committed"])
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def for_release(capture):
    # Keep all statistics. Publish a few complete 350 ms excerpts, not every
    # internal range list. Raw CSV and range receipts remain in the run root.
    devices={key:{k:v for k,v in dev.items() if k not in ("ranges","segments")}
             for key,dev in capture["devices"].items()}
    cross=capture["cross_device"]
    examples={"A1_callbacks_deferred","A2_callbacks","A3_callbacks_deferred",
              "ind_overlap_capture","p32_short_kernel_only","dflash_w4_medium_split_retry"}
    if cross and (Path(capture["source"]).parent.name not in examples
                  or capture["evidence"]!="QUALIFIED_PHYSICAL_PROFILE"):
        cross={k:v for k,v in cross.items() if k!="short_actual_timeline"}
    return capture | {"devices":devices,"cross_device":cross}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", action="store_true",
                   help="Keep all statistics and representative actual timeline excerpts.")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    profiles, failed, online = [], [], []
    for path in sorted(args.runs.glob("*/*")):
        if not path.is_dir():
            continue
        if list(path.glob("gpu*.csv")):
            try:
                outcome = measured_window(path)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                failed.append(dict(path=str(path), error=str(exc)))
            else:
                profiles.append(outcome)
        for f in sorted(path.glob("0*_0.json")):
            data = read(f)
            if data.get("summary") and "method" in data:
                online.append(summarize_run(f,data))
    legacy_paths=set(args.runs.glob("mine*/result.json"))|set(args.runs.glob("mine*/*/result.json"))
    for path in sorted(legacy_paths):
        data = read(path)
        if data.get("summary"):
            online.append(summarize_run(path,data))
    write_json(args.out/"profiles.json",dict(
        captures=[for_release(x) for x in profiles] if args.release else profiles,
        processing_failures=failed))
    write_csv(args.out/"online.csv",online)
    write_csv(args.out/"profiles.csv",[
        dict(source=x["source"],method=x["method"], layout=x["layout"],qps=x["qps"],k=x["k"],
             evidence=x["evidence"], seconds=x["measured_seconds"],
             observer_max=max(abs(v) for v in x["full_gate"]["observer_delta"].values()),
             clean_max=max(x["full_gate"]["clean_delta"].values()), exact=x["exact_tokens"],
             kernel_gpu_s=x["exclusive_gpu_ns"]/1e9, unknown=x["unknown"], **x["physical_shares"])
        for x in profiles
    ])


if __name__ == "__main__":
    main()
