"""Aggregate measured online arms, queue drift, and paired correctness."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from ..sd_pdv_motivation_discovery.analyze import greedy, read
from ..sd_pdv_motivation_discovery.config import SLO
from ..sd_pdv_phase2.review import summarize_run, write_csv, write_json
from ..pd_prefill_acceleration_composability import benchmark as bench


JIT = re.compile(r"WARNING (\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*"
                 r"Triton kernel JIT compilation during inference:")


def warm_jit(path, data):
    warmed=data.get("warmups",[])
    counts=dict(warmup_offered=len(warmed),warmup_completed=sum(
        row["status"]=="OK" for row in warmed))
    offset=data.get("epoch_minus_monotonic")
    if offset is None:
        return counts
    zero=data["zero"]+offset
    first_warm=min((row["sent"]+offset for row in warmed if "sent" in row),default=zero)
    end=max(row["done"]+offset for row in data["rows"])
    zone=ZoneInfo("Asia/Seoul")
    year=datetime.fromtimestamp(zero,zone).year
    counts.update(jit_in_warmup=0,jit_in_first_arrival_second=0,jit_during_measurement=0)
    for log in path.parent.glob("*.log"):
        with log.open(errors="replace") as stream:
            for line in stream:
                if not (match:=JIT.search(line)):
                    continue
                sec=datetime.strptime(f"{year}-{match[1]}","%Y-%m-%d %H:%M:%S"
                                     ).replace(tzinfo=zone).timestamp()
                if int(first_warm)<=sec<int(zero):
                    counts["jit_in_warmup"]+=1
                elif sec==int(zero):
                    counts["jit_in_first_arrival_second"]+=1
                elif int(zero)<sec<=int(end):
                    counts["jit_during_measurement"]+=1
    return counts


def slope(samples):
    if len(samples) < 4:
        return None
    x = sum(t for t, _ in samples)/len(samples)
    y = sum(q for _, q in samples)/len(samples)
    sxx = sum((t-x)**2 for t, _ in samples)
    return sum((t-x)*(q-y) for t, q in samples)/sxx if sxx else None


def queue_metrics(data):
    zero = data["zero"]
    arrival_span = max(row["scheduled"] for row in data["rows"]) - zero
    samples = {"native_waiting": [], "native_running": [], "unfinished_users": []}
    work = []
    for lease in data.get("queue", ()):
        if not lease:
            continue
        t = min(snapshot["time"] for snapshot in lease)
        if not .30*arrival_span <= t-zero <= .95*arrival_span:
            continue
        # For PD both scheduling sides count different stage visits, not
        # distinct users. Keep this sum separate from the client backlog.
        by_name = Counter()
        for snapshot in lease:
            for line in snapshot["lines"]:
                for name in ("waiting", "running"):
                    if line.startswith(f"vllm:num_requests_{name}{{"):
                        by_name[name] += float(line.rsplit(" ", 1)[-1])
        for name in ("waiting", "running"):
            samples["native_"+name].append((t-zero, by_name[name]))
        samples["unfinished_users"].append((t-zero, sum(
            row["sent"] <= t < row["done"] for row in data["rows"])))
        work.append(dict(t=t-zero, native_waiting=by_name["waiting"],
                         native_running=by_name["running"], users=samples["unfinished_users"][-1][1]))
    lo, hi = zero+.3*arrival_span, zero+.95*arrival_span
    completed = sum(r["status"] == "OK" and lo <= r["done"] < hi for r in data["rows"])
    emissions = sum(lo <= t < hi for r in data["rows"] for t in r["token_times"])
    return dict(
        queue_sample_count=len(work), queue_sample_window="30% to 95% of the arrival window",
        offered_arrival_s=arrival_span,
        completed_req_s_during_arrivals=completed/(hi-lo) if hi > lo else None,
        committed_tok_s_during_arrivals=emissions/(hi-lo) if hi > lo else None,
        native_waiting_peak=max((x for _, x in samples["native_waiting"]), default=None),
        unfinished_user_peak=max((x for _, x in samples["unfinished_users"]), default=None),
        **{name+"_slope_req_s":slope(series) for name, series in samples.items()},
    ), work


def reasons(row):
    if row["status"] != "OK":
        return {"incomplete_or_error"}
    stat = bench.request_metrics(row)
    if stat["ttft_ms"] is None:
        return {"no_token_timing"}
    bad = set()
    if stat["ttft_ms"] > SLO["ttft_ms"]:
        bad.add("ttft")
    if stat["tpot_ms"] is None or stat["tpot_ms"] > SLO["tpot_ms"]:
        bad.add("tpot")
    gap = bench.percentile(stat["positive_delivery_gaps_ms"], .95)
    if gap is None or gap > SLO["burst_gap_ms"]:
        bad.add("burst")
    if stat["e2e_ms"] > SLO["e2e_fixed_s_slack"]*1000 + row["expected_output_tokens"]*SLO["tpot_ms"]:
        bad.add("e2e")
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    attempts, rows, queues = [], [], []
    correctness_refs, tokens, grouped = {}, {}, {}
    for path in sorted(a.runs.glob("*/*/plan.json")):
        plan = read(path)
        files = sorted(path.parent.glob("0*_0.json"))
        if not files:
            attempts.append(dict(path=str(path.parent), outcome="NO_SUCCESSFUL_RECEIPT"))
        for f in files:
            data = read(f)
            if not data.get("summary") or not data.get("rows"):
                attempts.append(dict(path=str(f), outcome=data.get("status","UNKNOWN")))
                continue
            row = summarize_run(f, data)
            token_key = sha256(json.dumps([x["prompt_sha256"] for x in data["rows"]])
                               .encode()).hexdigest()
            arrival_key = sha256(json.dumps([round(x["scheduled"]-data["zero"], 5)
                                             for x in data["rows"]]).encode()).hexdigest()
            group = (token_key, arrival_key, tuple(x["expected_output_tokens"] for x in data["rows"]))
            key = str(f)
            row.update(transport=plan["servers"][0]["env"].get("SD3_TRANSPORT"),
                       arrival=data.get("arrival"), arrival_seed=data.get("arrival_seed"),
                       split=data.get("split"), run=path.parent.parent.name,
                       profile_peer="gpu*.csv" if list(path.parent.glob("gpu*.csv")) else None,
                       prompt_order_sha256=token_key, arrival_schedule_sha256=arrival_key,
                       gpus=";".join(sorted(set(str(worker["gpu"]).partition("-")[0]
                                                for worker in plan["servers"]) |
                                            {str(worker["draft_physical_gpu"])
                                             for worker in plan["servers"]
                                             if "draft_physical_gpu" in worker})),
                       target_context=plan.get("servers", [{}])[0].get("cmd", []))
            cmd = row.pop("target_context")
            row["cpu_async"] = (True if "--async-scheduling" in cmd else
                                False if "--no-async-scheduling" in cmd else None)
            row["maximum_output_tokens"] = max(x["expected_output_tokens"] for x in data["rows"])
            row["cap"] = row["maximum_output_tokens"]
            burst = data["summary"].get("request_burst_p95_ms") or {}
            row["request_burst_p95_across_requests_p95_ms"] = burst.get("p95")
            row["request_burst_p95_across_requests_p99_ms"] = burst.get("p99")
            row["mean_tokens_per_emission"] = data["summary"].get("mean_tokens_per_emission")
            mem_path = path.parent/"device_memory.json"
            memory = Counter()
            if mem_path.is_file():
                for reading in read(mem_path).get("rows",()):
                    gpu = reading["gpu"]
                    memory[gpu] = max(memory[gpu],reading["memory_used_bytes"])
            row["peak_sampled_vram_gib"] = ";".join(
                f"{gpu}={peak/2**30:.4f}" for gpu,peak in sorted(memory.items()))
            row.update(warm_jit(path,data))
            qs, series = queue_metrics(data)
            row.update(qs)
            queues.extend(dict(source=key, **x) for x in series)
            failures = Counter(reason for request in data["rows"] for reason in reasons(request))
            row.update({f"failed_{reason}":failures[reason] for reason in
                        ("incomplete_or_error","ttft","tpot","burst","e2e","no_token_timing")})
            tokens[key] = dict(rows=[dict(id=x["id"], prompt_sha256=x["prompt_sha256"],
                                         output_ids=x["output_ids"], status=x["status"])
                                     for x in data["rows"]])
            grouped[key] = group
            if row["method"] == "ar" and row["completed"] == row["offered"]:
                correctness_refs.setdefault(group, key)
            rows.append(row)
    for row in rows:
        key = row["source"]
        ref = correctness_refs.get(grouped[key])
        if ref is not None:
            result = greedy(tokens[key], tokens[ref])
            row.update(ar_ref=ref, paired_ar=result["paired"], exact_ar=result["exact"])
        else:
            row.update(ar_ref=None, paired_ar=None, exact_ar=None)
    write_csv(a.out/"online.csv", rows)
    write_csv(a.out/"queue.csv", queues)
    write_json(a.out/"failed_or_missing.json", attempts)


if __name__ == "__main__":
    main()
