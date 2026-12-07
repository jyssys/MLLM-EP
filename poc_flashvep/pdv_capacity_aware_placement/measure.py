"""Separate measured native service, offered work, and finite-cohort drain."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from fnmatch import fnmatch
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean

from ..pdv_dense_motivation.collect import extract
from ..pdv_feedback_aware_placement.summarize import metrics_delta, stats
from ..pd_verification_disaggregation.run import good_decode


POLICY_KEYS = ("algorithm", "width", "verify_every", "fanout", "rounds",
               "max_tokens", "step_tokens", "verifier", "think_forced_decision",
               "v_max_tokens", "temperature", "semantic_steps", "thinking", "bon_fraction")
WORK_KEYS = ("p_input", "p_initial", "p_append", "p_calls", "d_tokens", "v_calls",
             "v_candidates", "v_input", "v_critique", "v_verdict_input", "blocking_v")
DEADLINE_GRID = (30,60,120,180,240,300)


def work(row):
    gen = row["generations"]
    ver = [v for v in row["verifications"] if "scores" in v and "v_ready" in v]
    return {
        "p_input": sum(x["input_tokens"] for x in gen),
        "p_initial": sum(x["input_tokens"] for x in gen if x.get("parent_branch")=="root"),
        "p_append": sum(x["input_tokens"] for x in gen if x.get("parent_branch")!="root"),
        "p_calls": len(gen),
        "d_tokens": sum(len(x["token_ids"]) for x in row["branches"]),
        "v_calls": len(ver),
        "v_candidates": sum(len(x["scores"]) for x in ver),
        "v_input": sum(sum(x.get("input_tokens",[])) for x in ver),
        "v_critique": sum(sum(x.get("v_critique_output_lengths",[])) for x in ver),
        "v_verdict_input": sum(sum(x.get("v_verdict_input_tokens",[])) for x in ver),
        "blocking_v": sum(bool(x.get("blocking")) for x in ver),
    }


def clean_verified(row, expect_v=True):
    return row["status"]=="OK" and (bool(row["verified"]) if expect_v else not row["verifications"])


def attempted_api(row):
    gen=row["generations"]
    ver=row["verifications"]
    return dict(
        p_transfer_prefill_requests=sum("p_submit" in g for g in gen),
        d_or_aggregated_emissions=sum("d_submit" in x for g in gen for x in g.get("emissions",[])),
        v_initial_requests=sum("v_submit" in v for v in ver),
        v_verdict_requests=sum("v_verdict_submit" in v for v in ver),
    )


def service_metrics(raw, expect_v, parsed):
    valid=[r for r in raw["rows"] if clean_verified(r,expect_v)]
    duration=parsed["duration_s"]
    per_deadline=[]
    for d in DEADLINE_GRID:
        entries=[r for r in valid if r["final_ms"]<=1000*d]
        per_deadline.append(dict(deadline_s=d,verified_or_cot_complete=len(entries),
                                 completion_goodput=len(entries)/duration,
                                 correct_goodput=sum(r["correct"] for r in entries)/duration))
    strict=[r for r in valid if r["final_ms"]<=60000 and r["branches"] and
            min(b["times"][0] for b in r["branches"])<=5000 and
            all(good_decode(b) for b in r["branches"])]
    parsed["interactive"]["verified_joint"]=len(strict)
    return per_deadline


def edge_cohorts(rows, *, expect_v, n=96):
    """Describe the first and last offered requests in one actual long load."""
    if len(rows)<2*n:
        return {}
    records={}
    for label,edge in (("first",rows[:n]),("last",rows[-n:])):
        valid=[r for r in edge if clean_verified(r,expect_v)]
        records[label]=dict(offered=n,valid=len(valid),
            final_ms=stats([r["final_ms"] for r in valid]),
            within60=sum(r["final_ms"]<=60000 for r in valid),
            arrival_start_s=edge[0]["scheduled"]-rows[0]["scheduled"],
            arrival_end_s=edge[-1]["scheduled"]-rows[0]["scheduled"])
    return records


def timed(rows, left, right, *, expect_v):
    """Observe the same inside-arrival window for every layout."""
    arrived = [r for r in rows if left<=r["scheduled"]<right]
    settled = [r for r in rows if left<=r["done"]<right]
    valid_done = [r for r in settled if clean_verified(r,expect_v)]
    valid_arrived = [r for r in arrived if clean_verified(r,expect_v)]
    ps = [g for r in rows for g in r["generations"] if left<=g.get("p_ready",float("inf"))<right]
    checks = [(v,v.get("v_ready",r["done"])) for r in rows for v in r["verifications"] if "v_submit" in v]
    vs = [v for v,done in checks if "scores" in v and left<=done<right]
    vl = sum(v["v_submit"]<left<=done for v,done in checks)
    vr = sum(v["v_submit"]<right<=done for v,done in checks)
    delivered = 0
    for r in rows:
        if r["scheduled"]>=right or r["done"]<left:
            continue
        lo,hi = (left-r["scheduled"])*1000., (right-r["scheduled"])*1000.
        for b in r["branches"]:
            delivered += bisect_left(b["times"],hi)-bisect_left(b["times"],lo)
    dur = right-left
    b0 = sum(r["scheduled"]<left<=r["done"] for r in rows)
    b1 = sum(r["scheduled"]<right<=r["done"] for r in rows)
    return dict(duration_s=dur, arrived=len(arrived), settled=len(settled), valid_done=len(valid_done),
                valid_arrivals=len(valid_arrived), unsettled_start=b0, unsettled_end=b1,
                backlog_growth_per_s=(b1-b0)/dur, arrival_to_valid_gap_per_s=(len(arrived)-len(valid_done))/dur,
                p_completed_rpc_input_tokens=sum(x["input_tokens"] for x in ps),
                p_completed_rpcs=len(ps), d_client_delivered_tokens=delivered,
                v_completed_groups=len(vs), v_completed_candidates=sum(len(v["scores"]) for v in vs),
                v_outstanding_start=vl,v_outstanding_end=vr,
                v_submitted_candidates=sum(v.get("num_inputs",0) for v,_ in checks if left<=v["v_submit"]<right),
                v_completed_input_tokens=sum(sum(v.get("input_tokens",[])) for v in vs),
                v_completed_critique_tokens=sum(sum(v.get("v_critique_output_lengths",[])) for v in vs),
                final_p95_ms=stats([r["final_ms"] for r in valid_arrived])["p95"],
                verified_by={str(s):sum(r["final_ms"]<=1000*s for r in valid_arrived)
                             for s in DEADLINE_GRID})


def sustained(raw, *, expect_v=True):
    """Classify an observed regime, never the mathematical infinite-horizon limit."""
    rows = raw["rows"]
    zero = raw["zero"]
    span = max(r["scheduled"] for r in rows)-zero
    cuts = [.2+i*.7/3 for i in range(4)]
    windows = [timed(rows,zero+a*span,zero+b*span,expect_v=expect_v)
               for a,b in zip(cuts,cuts[1:])] if span>0 else []
    effective = sum(x["valid_done"] for x in windows)
    offered = sum(x["arrived"] for x in windows)
    ratios = [((x["unsettled_end"]-x["unsettled_start"])/max(1,x["arrived"])) for x in windows]
    coverage = effective/offered if offered else None
    quality = sum(clean_verified(r,expect_v) for r in rows)/len(rows)
    if span < 3*20/.7 or (len(rows)<512 and span<300) or not all(x["arrived"]>=8 for x in windows):
        label = "CAPACITY_UNCERTAIN"
    elif sum(x>.10 for x in ratios)>=2 and coverage<.90:
        label = "UNSTABLE_OBSERVED"
    elif quality<.98:
        label = "FAILURE_LIMITED"
    elif coverage>=.95 and max(ratios)<=.15 and ratios[-1]<=.10:
        label = "STABLE_OBSERVED"
    else:
        label = "CAPACITY_UNCERTAIN"
    return dict(label=label, observation_horizon_s=span, interior_fractions=cuts, interior_windows=windows,
                settled_capacity_samples=ratios, valid_completions_over_arrivals=coverage,
                valid_completion_fraction=quality, drain_s=max(r["done"] for r in rows)-zero-span,
                limitation="Finite interior windows. Stable means observed, not a guarantee of steady-state capacity. "
                           "A completed P RPC does not establish physical prefill work. Client tokens include transport.")


def metric_values(lines):
    totals = Counter()
    for line in lines:
        key = line.split("{",1)[0].split(" ",1)[0]
        val = line.rsplit(None,1)[-1]
        try:
            value=float(val)
            if isfinite(value):
                totals[key] += value
        except ValueError:
            pass
    return totals


def gauge_windows(raw):
    zero=raw["zero"]
    samples=[]
    for sample in raw.get("capacity_counters",[]):
        for worker in sample["workers"]:
            r=dict(offset_s=worker["time"]-zero,worker=worker["worker"],role=worker["role"])
            if "error" in worker:
                r["error"]=worker["error"]
            else:
                r["metrics"]=dict(metric_values(worker["lines"]))
            samples.append(r)
    return samples


def native_work(parsed):
    rows = {}
    for role,c in parsed["native"].items():
        queried=c.get("native_prefix_queries")
        hits=c.get("native_prefix_hits")
        rows[role]=dict(prefix_queries=queried,prefix_hits=hits,
                        query_miss_tokens=(queried-hits) if queried is not None and hits is not None else None,
                        prefix_hit_fraction=hits/queried if queried and hits is not None else None,
                        scheduler_iteration_tokens=c.get("iteration_token_sum"),
                        note="Native counter deltas include all work on the role. They do not measure FLOPs.")
    return rows


def iteration_histograms(lanes):
    """Native computed P plus generated token counts, not a GPU batch size."""
    base="vllm:iteration_tokens_total"
    by_role=defaultdict(Counter)
    active=Counter()
    seen=Counter()
    for lane in lanes.values():
        role=lane["role"]
        seen[role]+=1
        counts=Counter()
        total=0
        for key,n in lane["counters"].items():
            if key.split("{",1)[0]==base+"_count":
                total+=n
            if key.startswith(base+"_bucket{") and (m:=re.search(r'le="([^"]+)"',key)):
                counts[float(m[1])]+=n
        if not total or counts.get(float("inf"))!=total:
            continue
        cumulative=[n for _,n in sorted(counts.items())]
        if any(not isfinite(n) or n<0 for n in cumulative) or any(
                a>b for a,b in zip(cumulative,cumulative[1:])):
            continue
        if by_role[role] and set(by_role[role])!=set(counts):
            continue
        by_role[role].update(counts)
        active[role]+=1
    result={}
    for role,counts in by_role.items():
        if not active[role]:
            continue
        total=counts[float("inf")]
        result[role]=dict(iterations=total,contributing_lanes=active[role],lanes=seen[role],
            cumulative=[dict(upper=b if isfinite(b) else None,count=n,fraction=n/total)
                        for b,n in sorted(counts.items())],
            scope="NATIVE_COMPUTED_PROMPT_PLUS_GENERATED_TOKENS_PER_ITERATION")
    return result


def record(path, root):
    parsed = extract(path,root)
    if parsed is None:
        return None
    with gzip.open(path,"rt") as f:
        raw=json.load(f)
    opt=raw["settings"]
    policy={key:opt.get(key) for key in POLICY_KEYS}
    expect_v=policy["algorithm"]!="cot"
    recorded_mix=raw.get("capacity_client",{}).get("search_by_arrival")
    actual_mix=(recorded_mix if recorded_mix and any(x!=policy["algorithm"] for x in recorded_mix)
                else None)
    identity=dict(prior_identity=parsed["trace_key"],settings=policy,mix=actual_mix)
    parsed["trace_key"]=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    prefix_keys={}
    for n in (32,48,64,84,96,128,256,512,1024):
        if len(raw["rows"])>=n and raw.get("offsets_s"):
            prefix_keys[str(n)]=sha256(json.dumps([
                raw["offsets_s"][:n],
                [[r[k] for k in ("id","prompt_sha256","seed")] for r in raw["rows"][:n]],
                policy,
            ],sort_keys=True).encode()).hexdigest()
    per_row = [(r,work(r)) for r in raw["rows"]]
    good = [vals for r,vals in per_row if clean_verified(r,expect_v)]
    offers = [vals for _,vals in per_row]
    problem_ids = [r["id"].split("@load",1)[0] for r in raw["rows"]]
    api=Counter()
    for r in raw["rows"]:
        api.update(attempted_api(r))
    parsed.update(
        pair=parsed["experiment"].split("_",1)[0],
        settings=policy, expect_v=expect_v, manifest_sha256=raw.get("manifest_sha256"),
        arrival_prefix_keys=prefix_keys,
        arrival_kind=("provided" if opt.get("arrival_file") else opt.get("arrival_kind","poisson")),
        counter_period=opt.get("counter_period",0.),
        warm_open_loop=bool(opt.get("warm_open_loop")),
        active_gen_gpu=opt.get("active_gen_gpu"),
        capacity_client_sha256=raw.get("capacity_client",{}).get("client_source_sha256"),
        joined_quality=[
            dict(id=r["id"], problem=r["id"].split("@load",1)[0], ok=bool(r.get("correct")),
                 valid=clean_verified(r,expect_v), completion=r["status"]=="OK")
            for r in raw["rows"]
        ],
        unique_problems=len(set(problem_ids)),
        observed_search_mix=dict(Counter(r.get("search_algorithm",opt.get("algorithm")) for r in raw["rows"])),
        attempted_api_recorded=dict(total=dict(api),mean_per_offered={k:v/len(raw["rows"]) for k,v in api.items()},
                                    limitation="Native requests with a recorded submit timestamp. Logical search groups are separate."),
        per_verified_work={k:dict(stats([x[k] for x in good]),mean=mean(x[k] for x in good) if good else None)
                           for k in WORK_KEYS},
        per_offered_work={k:mean(x[k] for x in offers) for k in WORK_KEYS},
        sustained=sustained(raw,expect_v=expect_v), sampled_native=gauge_windows(raw),
        edge_cohorts=edge_cohorts(raw["rows"],expect_v=expect_v),
        native_work=native_work(parsed),native_iterations=iteration_histograms(metrics_delta(raw)),
        service_deadlines=service_metrics(raw,expect_v,parsed),
        work_boundary=("P input is the logical context submitted to Generation. It includes repeated context and "
                       "does not represent post-cache prefill FLOPs. D tokens include discarded branches. "
                       "V starts/completions and Critique/Verdict are separate. Conditioning on valid answers "
                       "can censor the offered demand under overload."),
    )
    return parsed


def checked(root, path):
    try:
        return record(path,root), None
    except (ValueError,KeyError,EOFError,OSError) as error:
        return None, dict(path=str(path.relative_to(root)),type=type(error).__name__,reason=str(error)[:300])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--include",action="append",default=[])
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    files=[p for p in sorted(a.root.glob("*/*/*.json.gz")) if
           (p.parent/"server/ready.json").is_file() and
           (not a.include or any(fnmatch(p.parent.parent.name,h) for h in a.include))]
    runs, errors = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row,error in pool.map(checked,[a.root]*len(files),files):
            if row:
                runs.append(row)
            if error:
                errors.append(error)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"runs.json").open("x") as f:
        json.dump(dict(runs=runs,errors=errors),f,ensure_ascii=False,allow_nan=False)
    with (a.out/"queue_windows.csv").open("x",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("trace","pair","qps","n","label","window","seconds","arrived","valid_done",
                    "unsettled_start","unsettled_end","v_candidates","v_input","d_client_tokens","final_p95_ms"))
        for row in runs:
            s=row["sustained"]
            for i,x in enumerate(s["interior_windows"]):
                w.writerow((row["path"],row["pair"],row["qps"],row["count"],s["label"],i+1,
                            x["duration_s"],x["arrived"],x["valid_done"],x["unsettled_start"],x["unsettled_end"],
                            x["v_completed_candidates"],x["v_completed_input_tokens"],x["d_client_delivered_tokens"],
                            x["final_p95_ms"]))
    print(f"{len(runs)} records, {len(errors)} parse or incomplete records.",flush=True)


if __name__ == "__main__":
    main()
