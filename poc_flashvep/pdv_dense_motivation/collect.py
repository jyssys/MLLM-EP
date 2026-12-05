"""Summarize measured native runs without treating host intervals as GPU demand."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
from functools import lru_cache
from itertools import repeat
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

from ..pd_tts_salience_workload_reduction.profile_b import length, union
from ..pdv_feedback_aware_placement import feedback_metrics, native_counters, steady, summarize
from ..pdv_feedback_aware_placement.jit_audit import JIT
from ..pd_verification_disaggregation.run import good_decode
from ..pd_tts_salience_workload_reduction.serve import sha
from .run import verification_complete


DEADLINES = (30, 60, 120)
POLICY_FIELDS = (*summarize.SEARCH_FIELDS, "verifier", "verify_every", "arrival_seed")


def partition_rows(data):
    valid = [r for r in data["rows"] if r["status"] == "OK"]
    verified = [r for r in valid if verification_complete(r)]
    return valid, verified


def deadlines(data, valid, verified, duration):
    evidence = []
    for limit in DEADLINES:
        completed = [r for r in valid if r["final_ms"] <= limit*1000]
        complete_v = [r for r in verified if r["final_ms"] <= limit*1000]
        correct_v = sum(r["correct"] for r in complete_v)
        no_cap = [r for r in complete_v if not any(
            e.get("v_finish_reasons", {}).get("length", 0) for e in r["verifications"])]
        evidence.append(dict(deadline_s=limit, completed=len(completed),
                             valid_verified=len(complete_v), correct_verified=correct_v,
                             verified_without_critique_caps=len(no_cap),
                             completion_goodput=len(completed)/duration,
                             verified_completion_goodput=len(complete_v)/duration,
                             correct_verified_goodput=correct_v/duration))
    return evidence


def warm_receipt(data, ready):
    observed = set()
    for row in data["warm"]:
        if row["status"] != "OK":
            continue
        observed.update(v for pair in row.get("generator_worker_pairs", []) for v in pair if v is not None)
        observed.update(v for v in row.get("verification_workers", []) if v is not None)
    measured = {worker for row in data["rows"] for span in row["generations"]
                for worker in (span.get("p_worker"), span.get("d_worker")) if worker is not None}
    measured.update(v["verifier_index"] for row in data["rows"] for v in row["verifications"]
                    if "verifier_index" in v)
    pre = {x["url"]: x for x in data.get("metrics_cold", ())}
    post = {x["url"]: x for x in data["metrics_before"]}

    def prompt_tokens(item):
        lines = item["lines"]
        return sum(float(s.split()[-1]) for s in lines if s.startswith("vllm:prompt_tokens_total{"))

    coverage = []
    for lane in ready["lanes"]:
        key = lane["index"]
        url = lane["url"]
        delta = prompt_tokens(post[url])-prompt_tokens(pre[url]) if url in post and url in pre else None
        coverage.append(dict(worker=key, role=lane["role"], gpu=lane["gpu"], measured=key in measured,
                             warm_rpc=key in observed, warm_native_prompt_delta=delta))
    qualified = all(not x["measured"] or (
        x["warm_rpc"] and x["warm_native_prompt_delta"] is not None and x["warm_native_prompt_delta"] > 0)
        for x in coverage)
    return dict(qualified=qualified, workers=coverage, planned=len(data["warm"]),
                completed=sum(x["status"] == "OK" for x in data["warm"]))


@lru_cache(maxsize=256)
def jit_records(server, year):
    files=sorted(server.glob("gpu*.log")) or sorted(server.glob("gpu*.log.gz"))
    records=[]
    for log in files:
        stream=gzip.open(log,"rt",errors="replace") if log.suffix==".gz" else log.open(errors="replace")
        with stream as f:
            for line in f:
                if match:=JIT.search(line):
                    local, kind, kernel=match.groups()
                    epoch=datetime.strptime(f"{year}-{local}","%Y-%m-%d %H:%M:%S").timestamp()
                    records.append(dict(log=log.name,epoch=epoch,kind=kind,kernel=kernel.strip()))
    return len(files),records


def progression(data, valid, verified):
    branch_ends = Counter(b["finish_reason"] for r in valid for b in r["branches"])
    native_boundary = Counter(
        "semantic_boundary" if b.get("stop_reason") in ("\n\n", " ки")
        else "natural_or_token_stop" if b["finish_reason"] == "stop"
        else b["finish_reason"] for r in valid for b in r["branches"])
    totals = Counter()
    selected_accuracy = []
    for r in data["rows"]:
        totals.update((r["status"],))
        if r.get("correct"):
            selected_accuracy.append(r["id"])
    return dict(branch_finish=dict(branch_ends), boundary=dict(native_boundary),
                cohort_outcomes=dict(totals), correct_ids=selected_accuracy,
                verified_ids=[r["id"] for r in verified],
                offered_ids=[r["id"] for r in data["rows"]],
                budget_fallbacks=sum(r.get("selected_hit_round_or_boundary_cap", False) for r in valid),
                unscored_fragments=sum(r.get("unscored_fragments", 0) for r in valid))


def exposed(row, split):
    """Attribute only timed RPC sections of the latest-parent wall path."""
    dag={e["id"]:e for e in row["dag"]}
    active=dag.get("answer")
    if active is None:
        return None
    costs=dict(p=0.,d=0.,pd=0.,v=0.,host=0.)
    while active:
        lo,hi=active["started"],active["ended"]
        slots={}
        if active["phase"]=="generation":
            if "p_ready" in active:
                slots["p"]=[(active["p_submit"],active["p_ready"])]
            slots["d" if split else "pd"]=[
                (x["d_submit"],x["d_ready"]) for x in active["emissions"] if "d_ready" in x]
        if active["phase"]=="verification" and "v_ready" in active:
            if "v_verdict_submit" in active:
                slots["v"]=[(active["v_submit"],active["v_critique_ready"]),
                            (active["v_verdict_submit"],active["v_ready"])]
            else:
                slots["v"]=[(active["v_submit"],active["v_ready"])]
        spans=[x for group in slots.values() for x in group]
        covered=length(union(spans,lo,hi))
        for role,group in slots.items():
            costs[role]+=1000*length(union(group,lo,hi))
        costs["host"]+=1000*max(0.,(hi-lo)-covered)
        parent=max((dag[x] for x in active["parents"]),key=lambda x:x["ended"],default=None)
        if parent and parent["ended"]>lo+.0001:
            raise ValueError(f"Unexpected concurrent edge in live critical path: {parent['id']} -> {active['id']}")
        costs["host"]+=1000*max(0.,lo-(parent["ended"] if parent else row["scheduled"]))
        active=parent
    return {k:v for k,v in costs.items() if k not in (("pd",) if split else ("p","d"))}


def distributions(data, valid):
    checks=[e for r in valid for e in r["verifications"]]
    return {name:dict(summarize.stats(values),mean=mean(values) if values else None)
            for name,values in {
                "initial_prompt_tokens_offered":[r["input_tokens"] for r in data["rows"]],
                "selected_trajectory_tokens":[r.get("selected_tokens",0) for r in valid],
                "generated_tokens_per_answer":[sum(len(b["token_ids"]) for b in r["branches"]) for r in valid],
                "append_context_input_tokens_per_answer":[sum(g["input_tokens"] for g in r["generations"]
                                                              if g["parent_branch"]!="root") for r in valid],
                "step_emission_tokens":[t for r in valid for g in r["generations"] if g.get("is_step")
                                        for t in g["output_lengths"]],
                "search_rounds_per_answer":[r.get("search_rounds",0) for r in valid],
                "verification_groups_per_answer":[len(r["verifications"]) for r in valid],
                "scored_candidates_per_answer":[sum(e["num_inputs"] for e in r["verifications"]) for r in valid],
                "verifier_context_tokens_per_candidate":[n for e in checks for n in e["input_tokens"]],
                "verifier_verdict_input_tokens_per_candidate":[n for e in checks
                                                               for n in e.get("v_verdict_input_tokens",[])],
                "critique_tokens_per_candidate":[n for e in checks for n in e.get("v_critique_output_lengths",[])],
            }.items()}


def connector_measurements(native_delta):
    """Report NIXL counter deltas without adding them to exposed RPC durations."""
    roles={}
    for lane in native_delta.values():
        role=lane["role"]
        fields=roles.setdefault(role,Counter())
        fields.update({k:v for k,v in lane["counters"].items() if k.startswith("vllm:nixl_")})
    result={}
    for role,fields in roles.items():
        if not fields:
            continue

        def total(metric):
            return sum(v for k,v in fields.items() if k.split("{")[0]=="vllm:nixl_"+metric)

        def wall(name):
            metric=name+"_time_seconds"
            values=Counter()
            for k,v in fields.items():
                if k.startswith("vllm:nixl_"+metric+"_bucket{") and (m:=re.search(r'le="([^\"]+)"',k)):
                    values[float(m[1])]+=v
            count=total(metric+"_count")
            return dict(count=count,mean_ms=1000*total(metric+"_sum")/count if count else None,
                        p95_bucket_bounds_ms=native_counters.p95_bounds(values))

        result[role]=dict(bytes_transferred=total("bytes_transferred_sum"),transfers=total("bytes_transferred_count"),
                          transfer_wall=wall("xfer"),post_wall=wall("post"),
                          expired_kv_requests=total("num_kv_expired_reqs_total"),
                          failed_transfers=total("num_failed_transfers_total"),
                          delayed_notifications=total("num_notifications_after_expiry_total"))
    return result


def backlog(data):
    """Measure unsettled requests after scheduled arrival, including timeouts."""
    rows=sorted(data["rows"],key=lambda x:x["scheduled"])
    events=sorted((t,delta) for r in rows for t,delta in ((r["scheduled"],1),(r["done"],-1)))
    pending=peak=0
    for _,delta in events:
        pending+=delta
        peak=max(peak,pending)
    last=max(r["scheduled"] for r in rows)
    bands=[]
    cuts=[len(rows)*i//4 for i in range(5)]
    for left,right in zip(cuts,cuts[1:]):
        cohort=rows[left:right]
        complete=[r for r in cohort if r["status"]=="OK"]
        g_tokens=[sum(len(b["token_ids"]) for b in r["branches"]) for r in complete]
        bands.append(dict(offered=len(cohort),completed=len(complete),
                          final_ms=summarize.stats([r["final_ms"] for r in complete]),
                          generated_tokens=summarize.stats(g_tokens)))
    return dict(peak_unsettled=peak,unsettled_at_final_arrival=sum(r["done"]>last for r in rows),
                arrival_order_quartiles=bands,
                limitation="Client-visible unsettled requests. The measurements include active requests, not just engine queues.")


def verifier_overlap(data):
    """Count overlap of logical V spans on the host clock, including queue time."""
    lo=data["zero"]
    hi=max(r["done"] for r in data["rows"])
    changes=Counter()
    for row in data["rows"]:
        for v in row["verifications"]:
            if "v_submit" in v and "v_ready" in v:
                a,b=max(lo,v["v_submit"]),min(hi,v["v_ready"])
                if a<b:
                    changes[a]+=1;changes[b]-=1
    seen=peak=0
    active=overlapping=0.
    prev=lo
    for stamp,delta in sorted(changes.items()):
        if seen:
            active+=stamp-prev
        if seen>=2:
            overlapping+=stamp-prev
        seen+=delta
        peak=max(peak,seen)
        prev=stamp
    return dict(span_union_s=active,overlap_at_least_two_s=overlapping,peak_logical_groups=peak,
                limitation="Host logical verifier spans include waiting and may contain multiple HTTP calls. "
                           "They do not show simultaneous GPU kernels.")


def extract(path, root):
    with gzip.open(path, "rt") as handle:
        data = json.load(handle)
    settings = data.get("settings", {})
    if "rows" not in data or "summary" not in data or "model" not in settings or not data["rows"]:
        return None
    ready_path = summarize.ready_for(path, settings["ready"])
    if not ready_path.exists():
        return None
    ready = json.loads(ready_path.read_text())
    valid, verified = partition_rows(data)
    duration = max(r["done"] for r in data["rows"])-data["zero"]
    if duration <= 0:
        return None
    summary = data["summary"]
    clock=data.get("clock_pair")
    measurement_epoch=clock["epoch"]+(data["zero"]-clock["monotonic"]) if clock else None
    split = bool(any(lane["role"] == "p" for lane in ready["lanes"]))
    flavor = "LIVE_ORIGINAL_POLICY" if not data.get("dense_client_sha256") else "LIVE_DENSE_POLICY"
    if "REPLAY" in data.get("scope", ""):
        flavor = "FIXED_REPLAY"
    purpose = "SHAPE_PREPARATION" if "_disjoint_prepare" in path.name else "MEASUREMENT"
    verified_keys = {r["id"] for r in verified}
    strict = [r for r in valid if all(good_decode(b) for b in r["branches"])]
    strict_joint = sum(r["id"] in verified_keys and r["correct"] and r["final_ms"] <= 60000
                       and min(b["times"][0] for b in r["branches"]) <= 5000 for r in strict)
    trace_key = [
        data.get("offsets_s"), [[r.get(k) for k in ("id", "prompt_sha256", "seed")] for r in data["rows"]],
        [settings.get(k) for k in POLICY_FIELDS],
        ready["gen_snapshot"], ready["prm_snapshot"], data.get("dense_client_sha256", data.get("client_sha256")),
    ]
    warm = warm_receipt(data, ready)
    warm["wave"]=settings.get("warm_wave")
    files,events=jit_records(ready_path.parent,datetime.fromtimestamp(measurement_epoch).year) if measurement_epoch else (0,[])
    jit=[x for x in events if x["epoch"]+1>measurement_epoch and x["epoch"]<=measurement_epoch+duration]
    warm["jit_logs_examined"]=files
    warm["jit_in_measurement"]=jit
    warm["shape_jit_qualified"]=bool(files) and not jit
    native_delta=summarize.metrics_delta(data)
    diag = native_counters.summarize(dict(native_counter_delta=native_delta))
    characterize = summarize.characterize(data)
    paths=[x for row in valid if (x:=exposed(row,split))]
    characterize["prior_group_level_path_mean_ms"]=characterize["critical_path_mean_ms"]
    characterize["critical_path_ms"]={k:summarize.stats([x[k] for x in paths]) for k in paths[0]} if paths else {}
    characterize["critical_path_mean_ms"]={k:mean(x[k] for x in paths) for k in paths[0]} if paths else {}
    used_v={e["verifier_index"] for row in valid for e in row["verifications"] if "verifier_index" in e}
    return dict(path=str(path.relative_to(root)), sha256=sha(path),
                experiment=path.relative_to(root).parts[0], case=path.parent.name, arm=path.name[:-8],
                scope=flavor, run_purpose=purpose, ready_sha256=sha(ready_path),
                trace_key=hashlib.sha256(json.dumps(trace_key).encode()).hexdigest(),
                arrival_input_key=hashlib.sha256(json.dumps(trace_key[:2]).encode()).hexdigest(),
                seed=settings.get("arrival_seed"), model=settings.get("model"), verifier_ckpt=settings.get("prm"),
                generator_rev=ready["gen_snapshot"], verifier_rev=ready["prm_snapshot"],
                versions=ready["versions"], verifier=settings.get("verifier"),
                algorithm=settings.get("algorithm"), width=settings.get("width"),
                rounds=settings.get("rounds"), fanout=settings.get("fanout"),
                verify_every=settings.get("verify_every"), qps=settings.get("qps"),
                dataset=Path(settings.get("manifest", "replay")).stem, count=len(data["rows"]),
                start_epoch=data.get("start_epoch"), measurement_epoch=measurement_epoch,
                startup_epoch=ready["started_epoch"],
                gpus=ready["requested_gpus"], budget=len(ready["requested_gpus"]),
                layout=ready["layout"], engine_limits=summarize.worker_limits(ready), warm=warm,
                gen_tp=ready.get("gen_tp",1),verifier_tp=ready.get("v_tp",1),
                native_worker_counts=dict(Counter(l["role"] for l in ready["lanes"])),
                observed_verifier_workers=sorted(used_v),
                selected_verifier_gpu=settings.get("v_gpu"),
                duration_s=duration, complete=len(valid), failed=len(data["rows"])-len(valid),
                verified=len(verified), correct=sum(r["correct"] for r in valid),
                correct_first_recorded_leaf=sum(r["first_correct"] for r in valid),
                any_recorded_leaf_correct=sum(r["any_correct"] for r in valid),
                verified_with_critique_cap=sum(any(e.get("v_finish_reasons",{}).get("length",0)
                                                   for e in r["verifications"]) for r in verified),
                accuracy=sum(r["correct"] for r in valid)/len(data["rows"]),
                complete_per_s=len(valid)/duration, correct_per_s=sum(r["correct"] for r in valid)/duration,
                gpu_seconds_per_complete=len(ready["requested_gpus"])*duration/len(valid) if valid else None,
                arrival_dispatch_lag_ms=summarize.stats([(row["sent"]-row["scheduled"])*1000
                                                         for row in data["rows"]]),
                post_inference_judge_wall_ms=summarize.stats([r["post_inference_judge_wall_ms"] for r in valid
                                                               if "post_inference_judge_wall_ms" in r]),
                interactive=dict(decode_pass=len(strict), verified_correct_joint=strict_joint,
                                 correct_goodput=strict_joint/duration),
                realized_qps=summary.get("offered_qps_realized"),
                final_ms=summarize.stats([r["final_ms"] for r in valid]),
                ttft_ms=summary["ttft_ms"], tpot_ms=summary["tpot_ms"], tbt_ms=summary["tbt_ms"],
                deadlines=deadlines(data, valid, verified, duration),
                fixed_work=summary.get("fixed_work"), replay_edges=settings.get("edges"),
                feedback_release_control_ms=settings.get("release_ms"),
                feedback_release_actual_ms=summarize.stats([
                    (v["release_completed_s"]-v["release_start_s"])*1000
                    for r in valid for v in r["verifications"] if "release_completed_s" in v]),
                source_trace_sha256=data.get("source_sha256"),
                interior_windows=steady.windows(data,60.),
                backlog=backlog(data),
                verification_overlap=verifier_overlap(data),
                workload=characterize, distributions=distributions(data,valid),
                native=diag, nixl=connector_measurements(native_delta), outcomes=progression(data, valid, verified),
                feedback=(feedback_metrics.frozen_overlap(data) if flavor=="FIXED_REPLAY"
                          else feedback_metrics.summarize(data)))


def stream_csv(rows, dest):
    fields = ("path", "scope", "run_purpose", "trace_key", "experiment", "arm", "dataset", "model", "verifier", "algorithm",
              "width", "verify_every", "qps", "realized_qps", "budget", "layout", "count", "complete",
              "verified", "correct", "accuracy", "final_p95_ms", "tpot_p95_ms", "tbt_p99_ms",
              "completion_60_per_s", "verified_60_per_s", "correct_verified_60_per_s",
              "warm_qualified", "jit_in_measurement")
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            base = {k: row[k] for k in fields if k in row}
            rg = next(x for x in row["deadlines"] if x["deadline_s"] == 60)
            w.writerow(dict(base, layout="/".join(row["layout"]), final_p95_ms=row["final_ms"]["p95"],
                            tpot_p95_ms=row["tpot_ms"]["p95"], tbt_p99_ms=row["tbt_ms"]["p99"],
                            completion_60_per_s=rg["completion_goodput"],
                            verified_60_per_s=rg["verified_completion_goodput"],
                            correct_verified_60_per_s=rg["correct_verified_goodput"],
                            warm_qualified=row["warm"]["qualified"] and row["warm"]["shape_jit_qualified"],
                            jit_in_measurement=len(row["warm"]["jit_in_measurement"])))


def extract_checked(path, root):
    try:
        return extract(path, root), None
    except (FileNotFoundError, EOFError, gzip.BadGzipFile, json.JSONDecodeError) as error:
        return None, [str(path.relative_to(root)), str(error)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1,9), default=1,
                   help="Bound the number of offline analysis processes.")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(a.root.glob("*/*/*.json.gz"))
    if a.workers == 1:
        results = [extract_checked(path, a.root) for path in paths]
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as executor:
            results = list(executor.map(extract_checked, paths, repeat(a.root), chunksize=3))
    rows = [row for row, _ in results if row is not None]
    skips = [error for _, error in results if error is not None]
    with (a.out / "runs.json").open("w") as f:
        json.dump(dict(classification="MEASURED HOST / NATIVE HTTP, NOT PHYSICAL WORK",
                       runs=rows, incomplete_files=skips), f, indent=2, allow_nan=False)
    stream_csv(rows, a.out / "runs.csv")
    print(f"{len(rows)} complete run records; {len(skips)} incomplete artifacts.")


if __name__ == "__main__":
    main()
