"""Aggregate Phase IV receipts without turning an absent arm into a loss."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from ..sd_pdv_motivation_discovery.analyze import counters, greedy
from ..sd_pdv_phase2.review import read, summarize_run, write_csv, write_json
from ..sd_pdv_phase3.reporting import queue_metrics, reasons, slope, warm_jit


def family(layout):
    if layout=="agg":
        return "Agg"
    if layout=="pd" or ("dv" in layout and "pdv" not in layout):
        return "P/DV"
    if layout in {"pv_d","dynamic","fixed","pv_d2","pv_shared_ref"} or "pv" in layout:
        return "PV/D"
    if layout=="pd_v" or ("pd" in layout and "pv" not in layout):
        return "PD/V"
    if "1d" in layout and "p" in layout and "v" in layout:
        return "Full PDV"
    raise ValueError(f"Unknown layout {layout}")


def digest(value):
    return sha256(json.dumps(value,separators=(",",":")).encode()).hexdigest()


def prompt_key(data):
    return digest([(r["prompt_sha256"],r["expected_output_tokens"],r.get("natural"))
                   for r in data["rows"]])


def arrival_key(data):
    return digest([round(r["scheduled"]-data["zero"],5) for r in data["rows"]])


def devices(p):
    ids={int(str(s["gpu"]).split("-")[0]) for s in p["servers"]}
    for s in p["servers"]:
        if "draft_physical_gpu" in s:
            ids.add(int(s["draft_physical_gpu"]))
        ids.update(s.get("draft_physical_gpus",()))
    return tuple(sorted(ids))


def arrivals_analysis(data, violations):
    """Steady-window checks. Do not equate a short-cohort drain with capacity."""
    zero=data["zero"]
    arrival_end=max(r["scheduled"] for r in data["rows"])-zero
    lo,hi=zero+.30*arrival_end,zero+.95*arrival_end
    waiting=defaultdict(list)
    for batch in data.get("queue",()):
        sampled=defaultdict(float)
        stamps=[]
        for worker in batch:
            if "lines" not in worker or "time" not in worker:
                continue
            t=worker["time"]
            if not lo<=t<=hi or "error" in worker:
                continue
            stamps.append(t)
            for line in worker["lines"]:
                if line.startswith("vllm:num_requests_waiting{"):
                    sampled[worker["role"]]+=float(line.rsplit(" ",1)[-1])
        for role,value in sampled.items():
            waiting[role].append((min(stamps)-zero,value))
    good=sum(lo<=r["done"]<hi and not err for r,err in zip(data["rows"],violations,strict=True))
    return dict(steady_request_goodput=good/(hi-lo) if hi>lo else None,
                steady_window_s=max(0.,hi-lo),
                **{f"queue_wait_{r}_req_s":slope(values) for r,values in waiting.items()})


def pressure_segments(data, violations):
    """Group by scheduled arrival, not by completion order."""
    n=len(violations)
    if n<512:
        return {}
    flags=[not errors for _,errors in sorted(zip(data["rows"],violations,strict=True),
                                            key=lambda x:x[0]["scheduled"])]
    boundaries=[i*n//4 for i in range(5)]
    cuts=list(zip(boundaries[:-1],boundaries[1:],strict=True))
    return dict(pressure_first128_slo_count=sum(flags[:128]),
                pressure_quartile_offered=json.dumps([r-l for l,r in cuts]),
                pressure_quartile_slo_count=json.dumps([sum(flags[l:r]) for l,r in cuts]))


def aggregate(runs, runtime_gates=None):
    runtime_gates=runtime_gates or {}
    rows, queue, failures, refs, canon = [], [], [], {}, {}
    for path in sorted(runs.glob("*/*/plan.json")):
        plan=read(path)
        arm=path.parent
        request=arm.parent/"invocation.json"
        invocation=read(request) if request.is_file() else {}
        cache_budget=invocation.get("requested_total_kv_gib")
        argv=invocation.get("argv",[])
        observer_run=("--profile" in argv and argv[argv.index("--profile")+1]!="none")
        files=sorted(arm.glob("0*_0.json"))
        if not files:
            failures.append(dict(arm=str(arm),reason="NO_ONLINE_RECEIPT"))
        for f in files:
            data=read(f)
            if not data.get("summary") or not data.get("rows"):
                failures.append(dict(arm=str(f),reason=data.get("status","NO_ROWS")))
                continue
            row=summarize_run(f,data)
            ids=devices(plan)
            prompt,arrival=prompt_key(data),arrival_key(data)
            row.update(gpu_budget=len(ids),gpus=",".join(map(str,ids)),
                       family=family(data["layout"]),run=arm.parent.name,
                       offered_qps=data["qps"], profile_offset="window" in data,
                       observer_run=observer_run or "window" in data,
                       correctness_only=bool(data.get("output_cap") or data.get("correctness_only")),
                       split=data.get("split"),prompt_order_sha256=prompt,
                       arrival_schedule_sha256=arrival,arrival_seed=data.get("arrival_seed"),
                       batch_invariant=bool(plan["servers"][0]["env"].get("VLLM_BATCH_INVARIANT")=="1"),
                       apc=plan["apc"],per_engine_kv_gib=plan["kv_gib"],graph=plan["graph"],
                       requested_total_kv_gib=cache_budget,
                       committed_per_gpu_s=row["tok_s"]/len(ids),
                       slo_goodput_per_gpu=row["goodput"]/len(ids),
                       overall_max_output=max(r["expected_output_tokens"] for r in data["rows"]))
            if row["correctness_only"]:
                scope="CORRECTNESS_ONLY"
            elif row["observer_run"]:
                scope="OBSERVER_COHORT" if row["profile_offset"] else "OBSERVER_CLEAN_CONTROL"
            elif data["status"]=="CORRECTNESS_ONLY":
                # The Native split harness reserves its full online label for N>=64.
                # An uncapped open-loop timing screen is not a correctness-cap run.
                scope="SHORT_ONLINE_SCREEN"
            else:
                scope=data["status"]
            row["measurement_scope"]=scope
            row["runtime_gate"]=runtime_gates.get(data["method"],{}).get(data["layout"])
            src=data["rows"]
            row["input_contract"]=max(x["input_tokens"] for x in src)
            row["natural_eos"]=any(x.get("natural") for x in src)
            row.update(warm_jit(f,data))
            # A failed worker scrape is missing data, not an empty queue.
            snapshots=data.get("queue",())
            full=[batch for batch in snapshots if batch and
                  all("lines" in s and "time" in s for s in batch)]
            row["incomplete_queue_scrapes"]=len(snapshots)-len(full)
            drift,series=queue_metrics(data|{"queue":full})
            row.update(drift)
            queue.extend(dict(source=str(f),**s) for s in series)
            each=[reasons(item) for item in src]
            if sum(not failed for failed in each)!=row["slo_count"]:
                raise ValueError(f"Recorded and recomputed Phase IV SLO disagree: {f}")
            row.update(arrivals_analysis(data|{"queue":full},each))
            row.update(pressure_segments(data,each))
            violations=Counter(name for errors in each for name in errors)
            for name in ("ttft","tpot","burst","e2e","incomplete_or_error","no_token_timing"):
                row[f"failure_{name}"]=violations[name]
            if "metrics_before" in data and "metrics_after" in data:
                count=counters(data)
                row["accepted_per_round"]=count["accepted_per_round"]
                row["accepted_prefix_hist"]=json.dumps(count["prefix_hist"])
                for key,value in count["counters"].items():
                    if key.startswith("nixl_"):
                        row[key]=value
            cancel=data.get("expected_cancellation")
            if cancel:
                row.update(cancel_closed=cancel["closed"],
                           cancel_siblings_complete=cancel["siblings_complete"],
                           cancel_refill_completed=cancel["refill"]["status"]=="OK")
            memory=arm/"device_memory.json"
            if memory.is_file():
                peaks={}
                for sample in read(memory)["rows"]:
                    g=sample["gpu"]
                    peaks[g]=max(peaks.get(g,0),sample["memory_used_bytes"])
                row["sampled_peak_vram_gib"]=json.dumps({
                    g:round(n/(1<<30),3) for g,n in sorted(peaks.items())})
            compact=dict(rows=[{k:x[k] for k in ("id","status","output_ids","prompt_sha256")}
                               for x in src])
            canon[str(f)]=compact
            key=(row["gpus"],prompt,arrival,row["batch_invariant"])
            if row["method"]=="ar" and row["layout"]=="agg" and row["completed"]==row["offered"]:
                refs.setdefault(key,str(f))
            rows.append(row)
    details=[]
    for row in rows:
        ref=refs.get((row["gpus"],row["prompt_order_sha256"],
                      row["arrival_schedule_sha256"],row["batch_invariant"]))
        if ref:
            table=greedy(canon[row["source"]],canon[ref])
            row.update(paired_ar=table["paired"],exact_ar=table["exact"],ar_ref=ref)
            if table["first_divergences"]:
                details.append(dict(arm=row["source"],ref=ref,**table))
    return rows,queue,failures,details


def rank(group, registered, *, admitted=None):
    """Rank one trace; model K and architecture are exact and preregistered."""
    expected=set(registered)
    scoped={r["layout"]:r for r in group if r["layout"] in expected}
    missing=sorted(expected-scoped.keys())
    timed=[r for r in scoped.values() if r["ttft_ms"] is not None and r["e2e_ms"] is not None]
    usable=[r for r in timed if not r.get("runtime_gate") and (
            admitted is None or r["layout"] in admitted)]
    excluded=sorted(r["layout"] for r in timed if r not in usable)
    eligible=[r for r in usable if r["slo_attainment"]>=.90]
    eligible.sort(key=lambda r:(-r["goodput"],r["e2e_ms"],r["layout"]))
    gap=0 if len(eligible)<2 else (eligible[0]["goodput"]-eligible[1]["goodput"])/eligible[0]["goodput"]
    best={}
    for name in ("ttft_ms","tpot_ms","e2e_ms","tok_s"):
        values=[(r[name],r["layout"]) for r in usable if r[name] is not None]
        if values:
            best[f"best_{name}"]=(max(values) if name=="tok_s" else min(values))[1]
    if not scoped:
        status="UNMEASURED"
    elif missing or len(timed)!=len(scoped):
        status="UNMEASURED"
    elif excluded:
        status="RUNTIME_INFEASIBLE"
    elif not eligible:
        status="ALL_SLO_INFEASIBLE"
    elif len(eligible)>1 and gap<=.05:
        status="NEAR_TIE"
    else:
        status="LOCAL_LEADER"
    if (best.get("best_ttft_ms")!=best.get("best_tpot_ms") and timed
            and status in {"LOCAL_LEADER","NEAR_TIE"}):
        tradeoff="PARETO_TRADEOFF"
    else:
        tradeoff=None
    return dict(status=status, secondary=tradeoff, candidate_count=len(scoped),
                candidates="/".join(sorted(scoped)),unobserved="/".join(missing),
                runtime_excluded="/".join(excluded),
                eligible_count=len(eligible),
                goodput_leader=eligible[0]["layout"] if eligible else None,
                leader_goodput=eligible[0]["goodput"] if eligible else None,
                runner_up_gap=gap if len(eligible)>1 else None,**best)


def summarize_regions(rows, declarations):
    tree=defaultdict(list)
    for r in rows:
        if r["correctness_only"] or r.get("observer_run", r["profile_offset"]) or r["method"]=="ar":
            continue
        tree[(r["method"],r["k"],r["workload"],r["gpu_budget"],r["gpus"],
              r["offered_qps"],r["prompt_order_sha256"],r["arrival_schedule_sha256"],
              r["split"],r["requested_total_kv_gib"],
              r["per_engine_kv_gib"] if not r["requested_total_kv_gib"] else None,
              r["apc"],r["batch_invariant"])].append(r)
    matched=[]
    for key, arms in tree.items():
        method,k,w,n,gpus,qps,prompts,arrivals,split,total,kv,apc,bi=key
        # A duplicate is a repeat, not another architecture. A frozen map
        # assigns repeats to specific run names before launch.
        for definition in declarations:
            names=set(definition["runs"])
            layout_by_run=definition.get("run_layouts",{})
            subset=[r for r in arms if r["run"] in names and (
                r["run"] not in layout_by_run or r["layout"] in layout_by_run[r["run"]])]
            if not subset:
                continue
            counts=Counter(r["layout"] for r in subset)
            if max(counts.values())>1:
                raise ValueError(f"Duplicate runs in comparison {definition['name']}: {counts}")
            matched.append(dict(comparison=definition["name"],
                                repeat_group=definition.get("repeat_group"),
                                method=method,k=k,
                                workload=w,gpu_budget=n,gpus=gpus,offered_qps=qps,
                                prompts=prompts,arrivals=arrivals,split=split,
                                per_engine_kv_gib=kv,requested_total_kv_gib=total,
                                apc=apc,batch_invariant=bi,
                                n=subset[0]["offered"],
                                **rank(subset,definition["layouts"],
                                       admitted=definition.get("admitted"))))
    return matched


def repeat_summary(regions):
    groups=defaultdict(list)
    for r in regions:
        if r["repeat_group"]:
            groups[(r["repeat_group"],r["method"],r["k"],r["gpus"],r["workload"],
                    r["offered_qps"],r["prompts"])].append(r)
    out=[]
    for key,arms in groups.items():
        tag,method,k,gpus,workload,qps,ids=key
        leaders=Counter(r["goodput_leader"] for r in arms if r["goodput_leader"])
        gaps=[r["runner_up_gap"] for r in arms if r["runner_up_gap"] is not None]
        starts=len(set(r["arrivals"] for r in arms))
        confirmed=starts>=3 and len(leaders)==1 and all(r["status"]=="LOCAL_LEADER" for r in arms)
        out.append(dict(repeat_group=tag,gpus=gpus,method=method,k=k,workload=workload,
                        offered_qps=qps,prompt_order_sha256=ids,independent_traces=starts,
                        observations=len(arms),status="CLEAR_WINNER" if confirmed else
                        "NOT_CONFIRMED",leaders=json.dumps(leaders),
                        median_margin_to_next_eligible=median(gaps) if gaps else None))
    return out


def stronger_baseline(rows):
    def key(r):
        return (r["gpus"],r["prompt_order_sha256"],r["arrival_schedule_sha256"],
                r["offered_qps"],r["batch_invariant"],r["apc"],r["requested_total_kv_gib"])

    each=defaultdict(list)
    for r in rows:
        if (not r["correctness_only"] and not r.get("observer_run",r["profile_offset"])
                and not r.get("runtime_gate")):
            each[key(r)].append(r)
    out=[]
    for subset in each.values():
        natives=[r for r in subset if r["family"] in {"Agg","P/DV"} and
                 r["e2e_ms"] is not None]
        for row in subset:
            if row["family"] in {"Agg","P/DV"}:
                continue
            refs=[r for r in natives if r["method"]=="ar" or
                  (r["method"],r["k"])==(row["method"],row["k"])]
            if not refs:
                continue
            best=max(refs,key=lambda r:(r["slo_attainment"]>=.90,r["goodput"],-r["e2e_ms"]))
            test_eligible=row["slo_attainment"]>=.90
            baseline_eligible=best["slo_attainment"]>=.90
            label={ (True,True): "BOTH_ELIGIBLE", (True,False): "HYBRID_ONLY_ELIGIBLE",
                    (False,True): "BASELINE_ONLY_ELIGIBLE", (False,False): "BOTH_INELIGIBLE" }
            out.append(dict(source=row["source"],method=row["method"],layout=row["layout"],
                            workload=row["workload"],gpu_budget=row["gpu_budget"],
                            offered_qps=row["qps"],baseline_source=best["source"],
                            baseline_model=best["method"],baseline_layout=best["layout"],
                            baseline_goodput=best["goodput"],test_goodput=row["goodput"],
                            relative_goodput_delta=row["goodput"]/best["goodput"]-1
                            if best["goodput"] else None,
                            eligibility=label[test_eligible,baseline_eligible],
                            test_attainment=row["slo_attainment"],baseline_attainment=best["slo_attainment"]))
    return out


def repeat_layout_summary(rows, declarations):
    declared={run:d["repeat_group"] for d in declarations if d.get("repeat_group")
              for run in d["runs"]}
    external_controls=(("confirm_ar_dflash_s","confirm_dflash"),
                       ("ar_ratio_holdout_s","dflash_ratio_holdout"),
                       ("ar_pdv_ratio_target_s","dflash_pdv_ratio_target"),
                       ("ar_ratio_recovery_w6","dflash_recovery_sustained"),
                       ("ar_recovery_repeat_s","dflash_recovery_sustained"),
                       ("confirm_ar_eagle_long_s","confirm_eagle_long"),
                       ("ar_eagle_long_pair45_s","eagle_long_pair45"))
    metrics=("goodput","slo_attainment","ttft_ms","tpot_ms","burst_p99_ms","e2e_ms","tok_s")
    groups=defaultdict(list)
    for row in rows:
        group=declared.get(row["run"]) or next((tag for name,tag in external_controls
                                               if row["run"].startswith(name)),None)
        if group and not row["correctness_only"] and not row.get("observer_run",row["profile_offset"]):
            key=(group,row["gpus"],row["method"],row["k"],row["workload"],
                 row["offered_qps"],row["prompt_order_sha256"],row["layout"])
            groups[key].append(row)
    result=[]
    for key,items in sorted(groups.items()):
        group,gpus,method,k,workload,qps,prompts,layout=key
        start_count=len({row["arrival_schedule_sha256"] for row in items})
        stats={}
        for metric in metrics:
            values=[r[metric] for r in items if r[metric] is not None]
            stats.update({metric+"_"+stat:f(values) if values else None
                          for stat,f in (("median",median),("min",min),("max",max))})
        result.append(dict(repeat_group=group,gpus=gpus,method=method,k=k,workload=workload,
                           offered_qps=qps,prompt_order_sha256=prompts,layout=layout,
                           distinct_arrival_traces=start_count,observations=len(items),
                           completed_total=sum(r["completed"] for r in items),
                           offered_total=sum(r["offered"] for r in items),
                           slo_count_total=sum(r["slo_count"] for r in items),**stats))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--comparisons",type=Path,required=True)
    p.add_argument("--runtime-gates",type=Path,help="Known deployment-level correctness holds by model and layout")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows,queue,failures,divergences=aggregate(
        a.runs,read(a.runtime_gates) if a.runtime_gates else {})
    write_csv(a.out/"online.csv",rows)
    write_csv(a.out/"queue.csv",queue)
    declarations=read(a.comparisons)
    regions=summarize_regions(rows,declarations)
    write_csv(a.out/"regions.csv",regions)
    write_csv(a.out/"repeat_regions.csv",repeat_summary(regions))
    write_csv(a.out/"repeat_layouts.csv",repeat_layout_summary(rows,declarations))
    write_csv(a.out/"strong_native_comparisons.csv",stronger_baseline(rows))
    write_json(a.out/"missing.json",failures)
    write_json(a.out/"greedy_divergences.json",divergences)


if __name__=="__main__":
    main()
