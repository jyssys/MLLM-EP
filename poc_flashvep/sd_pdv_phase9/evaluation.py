"""Reduce Phase IX serving, policy, and device observations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from ..pd_prefill_acceleration_composability.benchmark import request_metrics
from ..sd_pdv_phase7.common import digest, fingerprint, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.accounting import same_logical_request
from ..sd_pdv_phase8.online_pair import join, summarize
from ..sd_pdv_phase8.serving import summarize as serving_metrics
from ..sd_pdv_phase8.summary import document_ci, stats


def flag(argv, key, default):
    return argv[argv.index(key)+1] if key in argv else default


def trace_rows(path, rejected):
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                rejected.append(dict(file=path.name, line=i, reason="Unfinished writer record"))


def request_index(rows):
    table = {}
    for x in rows:
        key = x.get("emitter_id")
        if key:
            table[key] = x
    return table


def request_lookup(index, engine_id):
    if engine_id in index:
        return index[engine_id]
    # vLLM appends a choice index and an engine-local suffix.
    tail = engine_id.rsplit("-", 2)
    return index.get(tail[0]) if len(tail) == 3 and tail[1].isdigit() else None


def cohort_trace(path, data, base, public_requests, rejected):
    decisions, predictions, commit, batches = [], [], [], []
    idx = request_index(data["rows"])
    lo = min(r["scheduled"] for r in data["rows"]) * 1e9
    hi = max(r["done"] for r in data["rows"]) * 1e9
    for f in sorted(path.parent.glob("sd9-scheduler-gpu*.jsonl")):
        meta = None
        captured = {}
        for event in trace_rows(f, rejected):
            if event["event"] == "metadata":
                meta = event
            if event["event"] == "decision" and lo <= event["t_ns"] <= hi:
                captured[event["step"]] = [event, None]
            if event["event"] == "result" and event["step"] in captured:
                captured[event["step"]][1] = event
        if not meta:
            rejected.append(dict(file=f.name, reason="Missing scheduler metadata"))
            continue
        gpu = meta["gpu"]
        gpu_file = path.parent/f"sd9-cuda-gpu{gpu}.jsonl"
        spans = {s["key"]:s for s in trace_rows(gpu_file, rejected) if s["event"]=="forward"} if gpu_file.is_file() else {}
        for v, result in captured.values():
            p, gen = v["prompt_rows"], v["gen_reqs"]
            kind = "mixed" if p and gen else "prefill" if p else "generation" if gen else "other"
            gpu_span = spans.get(v.get("batch_key"))
            common = base | dict(gpu=gpu, role=meta["role"], step=v["step"], kind=kind,
                                 seconds_from_first_arrival=(v["t_ns"]-lo)/1e9, page=f.name)
            batch = common | {k:w for k,w in v.items() if k not in
                              {"event", "step", "t_ns", "selected", "ready_native_order", "schedule_return_ns"}}
            batch |= dict(selected_requests=len(v["selected"]), scheduler_ms=v["scheduler_ns"]/1e6,
                          policy_ms=v["policy_ns"]/1e6, observer_scope="SAMPLED_HOST",
                          p9_gpu_observed=bool(gpu_span))
            decisions.append(batch)
            observed = result["host_service_ms"] if result else None
            est = common | dict(predicted_ms=v["predicted_ms"], dispatch_to_result_ms=observed,
                                forward_cuda_span_ms=gpu_span["elapsed_cuda_ms"] if gpu_span else None,
                                selected_requests=len(v["selected"]), prompt_rows=p, gen_requests=gen)
            predictions.append(est)
            sample_gaps = []
            if result:
                for item in result["commits"]:
                    response = request_lookup(idx, item["id"])
                    fields = {k:w for k,w in item.items() if k not in {"id","prior_ns","first_ns"}}
                    request_gap = ((result["t_ns"] - item["prior_ns"])/1e6 if item["prior_ns"] else None)
                    if request_gap is not None:
                        sample_gaps.append(request_gap)
                    client = request_metrics(response) if response and response["status"]=="OK" else None
                    delays = client["positive_delivery_gaps_ms"] if client else []
                    commit.append(common | fields | dict(
                        request_hash=fingerprint(item["id"]), client_linked=bool(response),
                        engine_gap_ms=request_gap,
                        engine_commit_rel_s=(result["t_ns"]-lo)/1e9,
                        client_max_gap_ms=max(delays) if delays else None))
            batches.append(est | dict(commit_gap_count=len(sample_gaps),
                                      max_engine_commit_gap_ms=max(sample_gaps) if sample_gaps else None))
            for pos, item in enumerate(v["selected"]):
                public_requests.append(common | {k:w for k,w in item.items() if k!="id"}
                    | dict(request_hash=fingerprint(item["id"]), selected_order=pos,
                           client_linked=request_lookup(idx,item["id"]) is not None, status="SELECTED"))
    return decisions, predictions, commit, batches


def analyze(raw, trace=False, *, prefixes=()):
    serving, decisions, predictions, commits, batches, request_actions, errors = [], [], [], [], [], [], []
    for folder in sorted((raw/"runs").iterdir()):
        if (not folder.is_dir() or (prefixes and not folder.name.startswith(prefixes))
                or not (folder/"invocation.json").is_file()):
            continue
        inv = read(folder/"invocation.json")
        if not inv.get("argv"):
            continue
        rec = read(folder/"phase9_policy.json") if (folder/"phase9_policy.json").exists() else {}
        for f in sorted(folder.glob("*/0*_*.json")):
            try:
                data = read(f)
                if not data.get("summary") or not data.get("rows") or "method" not in data:
                    continue
                summary = serving_metrics(f, raw)
            except (ValueError, KeyError, FileNotFoundError) as e:
                errors.append(dict(path=str(f.relative_to(raw)), reason=f"{type(e).__name__}: {e}"))
                continue
            plan = read(f.parent/"plan.json")
            cfg = rec.get("config", {})
            fields = dict(policy=cfg.get("mode", "native"), configured_budget=plan.get("batch_tokens"),
                          prefill_limit=cfg.get("prefill"), cuda_graph=plan.get("graph"),
                          policy_config=cfg,
                          p9_sample=rec.get("sample_every", 0), cuda_sample=rec.get("cuda_sample", 0),
                          declared_split=flag(inv["argv"],"--split", ""),
                          seed=int(flag(inv["argv"],"--seed",0)), contract=inv.get("manifest_sha256"),
                          dev=folder.name.startswith(("dev_", "obs_")),
                          holdout=folder.name.startswith("test_"),
                          policy_tag=rec.get("decision_tag"))
            row = summary | fields | dict(arrival_pattern=rec.get("declared_arrival",data.get("arrival")))
            serving.append(row)
            if trace and any(f.parent.glob("sd9-scheduler-gpu*.jsonl")):
                loc = dict(run=folder.name, layout=f.parent.name, workload=data["workload"], qps=data["qps"],
                           method=data["method"], k=data["k"], part=data.get("part",0),
                           policy=fields["policy"], budget=fields["configured_budget"])
                ds,ps,cs,bs = cohort_trace(f,data,loc,request_actions,errors)
                decisions.extend(ds)
                predictions.extend(ps)
                commits.extend(cs)
                batches.extend(bs)
    return serving, decisions, predictions, commits, batches, request_actions, errors


def protocol_diagnostics(raw):
    """Keep Target adapter host counters separate from physical boundaries."""
    counter = re.compile(r"SD4 shared Target lane=(\d+) batches=(\d+) "
                         r"cpu_payload_bytes=(\d+) peer_payload_bytes=(\d+) host_wait_s=([\d.]+)")
    rows = []
    for path in sorted((raw/"runs").glob("*/2pv_1d/agg-*.log")):
        previous = None
        with path.open(encoding="utf-8",errors="replace") as stream:
            for line in stream:
                match = counter.search(line)
                if not match:
                    continue
                lane, stop, cpu, peer = map(int,match.groups()[:4])
                wall=float(match.group(5))
                current=(stop,cpu,peer,wall)
                if previous is not None:
                    start,a,b,t=previous
                    count=stop-start
                    if count>0 and min(cpu-a,peer-b,wall-t)>=0:
                        rows.append(dict(source=str(path.relative_to(raw)),lane=lane,
                             batches_first_exclusive=start,batches_last_inclusive=stop,
                             counted_batches=count,cpu_payload_bytes=cpu-a,peer_payload_bytes=peer-b,
                             target_adapter_host_ms=(wall-t)*1000.,
                             target_adapter_host_ms_per_batch=(wall-t)*1000./count,
                             evidence="DIAGNOSTIC_TARGET_ADAPTER_HOST_COUNTER",
                             scope="May include warmup, GPU work, actor queue, and transfer. "
                                   "Cannot assign an interval to a request or pure communication."))
                previous=current
    return rows


def correctness(reference, candidate, *, same_arrival=True):
    a, b = read(reference), read(candidate)
    rows_a, rows_b = a["rows"], b["rows"]
    comparable = len(rows_a) == len(rows_b)
    matches = []
    offsets = []
    for i,(u,v) in enumerate(zip(rows_a, rows_b)):
        same = same_logical_request(u,v,i)
        if same_arrival:
            same &= abs((u["scheduled"]-rows_a[0]["scheduled"])
                        -(v["scheduled"]-rows_b[0]["scheduled"]))<=2e-6
        comparable &= same
        full = u["status"] == v["status"] == "OK" and u["output_ids"] == v["output_ids"]
        if not full:
            diff = next((j for j,(x,y) in enumerate(zip(u["output_ids"],v["output_ids"])) if x!=y),
                        min(len(u["output_ids"]),len(v["output_ids"])))
            offsets.append(dict(ordinal=i, first_different_token=diff))
        matches.append(full and same)
    result = dict(reference=str(reference),candidate=str(candidate),reference_sha=digest(reference),
        candidate_sha=digest(candidate),requests=len(rows_b),matching_contract=comparable,
        exact=sum(matches), mismatches=offsets, qualified=bool(matches and comparable and all(matches)))
    return result


def cancellation(reference, candidate):
    ref, dat = read(reference), read(candidate)
    out = dat["expected_cancellation"]
    repeat = out["refill"]
    baseline = ref["rows"][0]
    expected = baseline["output_ids"][:repeat["expected_output_tokens"]]
    prefix = out["retained_prefix"]
    passed = (out["closed"] and out["siblings_complete"] and repeat["status"]=="OK"
              and baseline["prompt_sha256"]==repeat["prompt_sha256"]
              and bool(prefix) and prefix==expected[:len(prefix)]
              and repeat["output_ids"]==expected)
    return dict(reference=str(reference),candidate=str(candidate),closed=out["closed"],
            emitted_before_close=out["emitted_before_close"],siblings_completed=out["siblings_complete"],
            repeat_tokens=len(repeat["output_ids"]),repeat_matches_ar=repeat["output_ids"]==expected,
            retained_prefix_matches_ar=bool(prefix) and prefix==expected[:len(prefix)],qualified=passed)


def observer(before, observed, after):
    datasets = [read(r) for r in (before, observed, after)]
    names = ("ttft_ms","tpot_ms","e2e_ms","request_burst_p95_ms","output_tok_s")
    def metric(data,key):
        x = data["summary"][key]
        return x["p95"] if isinstance(x,dict) else x
    clean_drift, relative = {}, {}
    for key in names:
        a,p,b = [metric(d,key) for d in datasets]
        if a is not None and a>0 and b is not None and b>0 and p is not None:
            clean_drift[key] = (b-a)/((a+b)/2)
            relative[key] = p/((a+b)/2)-1
    # Exact B:I output qualification is deliberately strict. If a clean
    # ordinary stream differs, retain the sampled timing as diagnostic.
    exact = [correctness(before,x) for x in (observed,after)]
    gate = (bool(clean_drift and relative) and all(r["qualified"] for r in exact)
        and max(map(abs,clean_drift.values())) <= .05
        and max(map(abs,relative.values())) <= .05)
    return dict(before=str(before),observed=str(observed),after=str(after),clean_drift=clean_drift,
                observer_relative=relative,full_output=exact,
                scope="SAMPLED_EXECUTION_NO_REQUEST_PHYSICAL_CLOSURE",
                timing_gate_passed=gate,qualified_physical_accounting=False)


def table_summary(rows):
    groups = defaultdict(list)
    for x in rows:
        key=tuple(x[k] for k in ("run","layout","qps","role","kind"))
        groups[key].append(x)
    records=[]
    for group, arm in sorted(groups.items()):
        item=dict(zip(("run","layout","qps","role","kind"),group,strict=True))|dict(sampled_batches=len(arm))
        for field in ("prompt_rows","gen_requests","dispatch_to_result_ms","forward_cuda_span_ms",
                      "max_engine_commit_gap_ms"):
            values=[r[field] for r in arm if r.get(field) is not None]
            item.update({f"{field}_{k}":v for k,v in stats(values).items()})
        records.append(item)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--pairs", type=Path)
    p.add_argument("--gates", type=Path)
    p.add_argument("--observers", type=Path)
    a = p.parse_args()
    data,dec,pred,comm,bat,req,errors=analyze(a.raw,a.trace)
    a.out.mkdir(parents=True)
    for name,rows in (
        ("online_serving",data), ("scheduler_decisions",dec), ("round_predictions",pred),
        ("streaming_state",comm), ("selected_requests",req),
        ("budget_timeline",[{k:r.get(k) for k in ("run","layout","qps","gpu","seconds_from_first_arrival",
          "cap","global_cap","prompt_rows","verify_rows","reason")} for r in dec]),
        ("mixed_batch_accounting",table_summary(bat)), ("observed_iterations",bat),
        ("target_dependency_windows",protocol_diagnostics(a.raw)),
    ):
        csv_write(a.out/(name+".csv"), rows or [dict(evidence="UNMEASURED")])
    scores,ablation = [],[]
    if a.pairs:
        for spec in read(a.pairs):
            l,r=(a.raw/p for p in (spec["left"],spec["right"]))
            if not l.is_file() or not r.is_file():
                scores.append(spec | dict(evidence="UNMEASURED"))
                continue
            paired = join(read(l),read(r))
            left_metrics,right_metrics = (serving_metrics(f,a.raw) for f in (l,r))
            quantities = ("slo_goodput","attainment","ttft_ms_p95","tpot_ms_p95",
                          "e2e_ms_p95","request_burst_p95_ms_p95","output_tok_s")
            aggregate_changes = {}
            for metric in quantities:
                x,y=left_metrics.get(metric),right_metrics.get(metric)
                if x is not None and y is not None:
                    aggregate_changes[metric]=dict(reference=x,candidate=y,difference=y-x,
                                                    relative=(y/x-1) if x>0 else None)
            row = spec | dict(evidence="MATCHED_ONLINE_NO_PHYSICAL_ATTRIBUTION",
                              aggregate_changes=aggregate_changes,
                              paired_attainment_delta_ci95=document_ci(paired,lambda r:
                                  float(not r["remote_failures"])-float(not r["local_failures"])),
                              summaries=summarize(paired))
            scores.append(row)
            if spec.get("ablation"):
                ablation.append(row)
    csv_write(a.out/"scheduler_comparison.csv",scores or [dict(evidence="UNMEASURED")])
    csv_write(a.out/"scheduler_ablation.csv",ablation or [dict(evidence="UNMEASURED")])
    gates, profiles = [], []
    if a.gates:
        for plan in read(a.gates):
            left,right=(a.raw/path for path in (plan["reference"],plan["candidate"]))
            if not left.is_file() or not right.is_file():
                gates.append(plan|dict(qualified=False,scope="UNMEASURED"))
            else:
                detail=(cancellation(left,right) if plan.get("cancel") else correctness(left,right))
                gates.append(plan|detail)
    if a.observers:
        for plan in read(a.observers):
            paths = [a.raw/plan[k] for k in ("before","observed","after")]
            profiles.append(plan|(observer(*paths) if all(f.is_file() for f in paths)
                                   else dict(scope="UNMEASURED",timing_gate_passed=False)))
    write(a.out/"correctness_receipts.json",gates)
    write(a.out/"qualification_receipts.json",profiles)
    write(a.out/"evaluation.json",dict(serving=data,comparison=scores,gates=gates,observer=profiles,
        trace_counts=dict(decisions=len(dec),predictions=len(pred),commits=len(comm),requests=len(req)),
        errors=errors),compact=True)
    print("Serving cohorts",len(data),"sampled decisions",len(dec),"exactness receipts",len(gates),flush=True)


if __name__ == "__main__":
    main()
