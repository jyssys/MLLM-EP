"""Evaluate predictions against matched native arms and a restricted measured oracle."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from statistics import mean, median

from . import baselines, demand, optimizer
from .placement import from_measurement


def pct(values,q):
    if not values:
        return None
    x=sorted(values)
    i=(len(x)-1)*q
    j=int(i)
    return x[j]+(i-j)*(x[min(j+1,len(x)-1)]-x[j])


def interval(values, *, stat=mean, n=3000, seed=912603):
    if not values:
        return None
    return cached_interval(tuple(sorted(values)),stat,n,seed)


@lru_cache(maxsize=2048)
def cached_interval(values,stat,n,seed):
    rand=Random(seed)
    dist=[stat(rand.choices(values,k=len(values))) for _ in range(n)]
    return [pct(dist,.025),pct(dist,.975)]


def quality_delta(candidate,base):
    """Group repeated load requests by their source problem."""
    return quality_pairs(problem_pairs(candidate,base))


def problem_pairs(candidate,base):
    maps=[]
    for r in (candidate,base):
        cache=defaultdict(list)
        for x in r["joined_quality"]:
            cache[x["problem"]].append(float(x["ok"]))
        maps.append({k:mean(v) for k,v in cache.items()})
    return {k:maps[0][k]-maps[1][k] for k in sorted(maps[0].keys()&maps[1].keys())}


def execution_ratio(candidate,base):
    """Compare delivered work per offered request without censoring failures."""
    c=candidate.get("per_offered_work",{})
    b=base.get("per_offered_work",{})
    return {k:c[k]/b[k] for k in ("p_input","d_tokens","v_calls","v_candidates","v_input","v_critique")
            if k in c and b.get(k)}


def latency_ratio(candidate,base,metric,quantile):
    a=candidate.get(metric,{}).get(quantile)
    b=base.get(metric,{}).get(quantile)
    return a/b if a is not None and b else None


def quality_pairs(pairs):
    paired=list(pairs.values())
    ci=interval(paired) if len(paired)>=2 else None
    return dict(unique_paired=len(paired),mean_delta=mean(paired) if paired else None,
                ci95=ci,noninferiority_margin=-.03,
                establishes_noninferiority=ci is not None and ci[0]>=-.03)


def observed_bottleneck(r):
    values={k:hist["wall_histograms"]["queue"]["mean_ms"] for k,hist in r["native"].items()
            if "queue" in hist["wall_histograms"] and hist["wall_histograms"]["queue"]["mean_ms"] is not None}
    # An aggregated worker has no separately observed P/D queue.
    return max(values,key=values.get) if values and max(values.values())>=30 else None


def forecast_comparison(row,pred,truth):
    if not pred.get("estimate_available"):
        return None
    cost=truth
    present=row["sustained"]["label"]
    actual=observed_bottleneck(row)
    bottleneck=pred.get("predicted_bottleneck")
    windows=row["sustained"]["interior_windows"]
    q_growth=(sum(x["unsettled_end"]-x["unsettled_start"] for x in windows)/
              max(1,sum(x["arrived"] for x in windows))) if windows else None
    cap=pred.get("effective_capacity_req_s",pred.get("structural_capacity_req_s"))
    forecast_growth=pred.get("queue",{}).get("slope")
    demand_error={}
    if pred.get("demand"):
        for k,expected in pred["demand"]["work"].items():
            seen=row["per_verified_work"].get(k,{}).get("mean")
            if seen is not None:
                demand_error[k]=dict(predicted=expected,observed=seen,absolute_error=abs(expected-seen),
                                     relative_error=abs(expected-seen)/seen if seen else None)
    return dict(p95_error=abs(pred["p95_ms"]/(cost["p95_ms"] or 1.)-1.) if cost["p95_ms"] else None,
                predicted_p95_ms=pred["p95_ms"],observed_p95_ms=cost["p95_ms"],
                predicted_goodput=pred["goodput"],observed_goodput=cost["goodput"],
                demand_error=demand_error,
                absolute_goodput_error=abs(pred["goodput"]-cost["goodput"]),
                false_feasible=pred["feasible"] and not cost["eligible"],
                false_infeasible=not pred["feasible"] and cost["eligible"],
                classified_feasible=pred["feasible"],actual_eligible=cost["eligible"],
                actual_service_slo_ok=cost["slo_ok"],actual_quality_floor_ok=cost["quality_floor_ok"],
                actual_warm_qualified=cost["qualified_warm"],
                actual_largest_native_queue_role=actual,
                predicted_bottleneck=bottleneck,
                role_correct=(bottleneck==actual or actual=="agg" and bottleneck in ("p","d"))
                if actual and bottleneck else None,
                structural_capacity_req_s=pred.get("structural_capacity_req_s"),
                effective_capacity_req_s=cap,capacity_state=present,
                capacity_class_correct=((cap>=row["qps"])==(present=="STABLE_OBSERVED"))
                if cap and present in ("STABLE_OBSERVED","UNSTABLE_OBSERVED") else None,
                measured_queue_growth_fraction=q_growth,
                predicted_queue_growth_fraction=forecast_growth,
                absolute_queue_growth_error=abs(q_growth-forecast_growth)
                if present in ("STABLE_OBSERVED","UNSTABLE_OBSERVED") and
                q_growth is not None and forecast_growth is not None else None)


def rank_correlation(t,p):
    ids=[k for k,v in t.items() if v["goodput"] is not None and k in p]
    if len(ids)<2:
        return None
    a=sorted(ids,key=lambda k:(-t[k]["goodput"],t[k]["p95_ms"] or float("inf"),k))
    b=sorted(ids,key=lambda k:(-p[k]["goodput"],p[k]["p95_ms"],k))
    d=sum((a.index(k)-b.index(k))**2 for k in ids)
    return 1-6*d/(len(ids)*(len(ids)**2-1))


def normalize(r):
    # Use the exact native assignment, not an assumed worker/GPU equivalence.
    p=from_measurement(r)
    return p.key,(p.gen_tp,p.v_tp)


def frozen_index(paths,bundle_sha):
    idx={}
    for p in paths:
        data=json.loads(p.read_text())
        if (data["scope"]!="BLIND_FINAL_PLACEMENT_RECEIPT"
                or data["input_sha256"]["bundle"]!=bundle_sha):
            raise ValueError("Final evaluation needs a receipt from the exact model.")
        for i,name in enumerate(data["native_starts"]):
            if name in idx:
                raise ValueError("Two receipts claim the same prospective experiment.")
            idx[name]=(data,i,str(p))
    return idx


def match_frozen(row,receipt,index,ref):
    cell=receipt["cell"]
    w=demand.Workload(**cell["workload"])
    manifest=receipt.get("input_sha256",{}).get("manifest")
    if (row["dataset"]!=cell["manifest"] or row["pair"]!=w.pair
            or row["count"]!=w.offered or row["seed"]!=cell["seeds"][index]
            or tuple(row["gpus"])!=tuple(cell["gpus"])
            or from_measurement(row).key not in receipt["decision_scope"]
            or row["arrival_kind"]!=w.arrival or abs(row["qps"]-w.qps)>1e-9
            or row.get("warm_open_loop",False)!=cell.get("warm_open_loop",False)
            or row["measurement_epoch"] is None or row["measurement_epoch"]<receipt["sealed_epoch"]
            or demand.from_run(row,w.deadline).shape!=w.shape
            or abs((row["settings"].get("bon_fraction") or 0.)-w.bon_share)>1e-9
            or (manifest is not None and row.get("manifest_sha256")!=manifest)
            or (receipt.get("code_sha256",{}).get("online.py") is not None and
                row.get("capacity_client_sha256")!=receipt["code_sha256"]["online.py"])):
        raise ValueError(f"A final measurement does not match {ref}: {row['path']}.")
    if row["sha256"] in {r["sha256"] for r in receipt["replay"]["received"].values()}:
        raise ValueError("A replay row was presented as a final result.")


def evaluate(bundle,runs,*,levels,top_k,scope,replay_rows=None,interactive=False,frozen=None):
    groups=defaultdict(dict)
    sealed_keys={}
    for r in runs:
        if (r.get("run_purpose")=="SHAPE_PREPARATION" or r["scope"]=="FIXED_REPLAY"
                or r.get("counter_period") or r["pair"] not in bundle["cost"]["demand"]):
            continue
        if not r["expect_v"]:
            continue
        if frozen is not None:
            if r["experiment"] not in frozen:
                raise ValueError(f"Final run has no pre-measurement decision: {r['path']}.")
            match_frozen(r,*frozen[r["experiment"]])
            known=sealed_keys.setdefault(r["experiment"],r["trace_key"])
            if known!=r["trace_key"]:
                raise ValueError(f"Sealed arms received different arrival traces: {r['experiment']}.")
        key=(r["experiment"],r["pair"],r["budget"],r["trace_key"])
        tag,_=normalize(r)
        if tag in groups[key]:
            raise ValueError(f"Duplicate layout {tag} in comparison {key}.")
        groups[key][tag]=r
    outputs=[]
    comparisons=defaultdict(list)
    unsupported_replay_budgets=[]
    for key,arms in sorted(groups.items()):
        if len(arms)<2 and frozen is None:
            continue
        first=next(iter(arms.values()))
        mode="interactive" if interactive else "reasoning"
        frozen_case=frozen[key[0]][0] if frozen is not None else None
        decision_key="interactive_decisions" if interactive else "decisions"
        if frozen_case and str(top_k) not in frozen_case.get(decision_key,{}):
            unsupported_replay_budgets.append(key[0])
            continue
        w=demand.from_run(first,60 if interactive else bundle["deadlines"][first["pair"]],slo=mode)
        if frozen_case and not interactive:
            w=demand.Workload(**frozen_case["workload"])
        if {tuple(r["gpus"]) for r in arms.values()}!={tuple(first["gpus"])}:
            raise ValueError(f"Matched comparison changed physical GPU sets: {key}")
        agg=next((k for k,r in arms.items() if from_measurement(r).template=="T0"),None)
        quality_ref=agg or (frozen_case or {}).get("cell",{}).get("quality_reference")
        base=arms.get(quality_ref)
        base_accuracy=base["accuracy"] if base else None
        truth={k:baselines.truth(r,w,base_accuracy) for k,r in arms.items()}
        eligible={k for k,t in truth.items() if t["eligible"] and t["goodput"]>0}
        best=min(eligible,key=lambda k:(-truth[k]["goodput"],truth[k]["p95_ms"],k),default=None)
        stable={k for k in eligible if truth[k]["sustained_eligible"]}
        stable_best=min(stable,key=lambda k:(-truth[k]["goodput"],truth[k]["p95_ms"],k),default=None)
        tp_pairs=sorted({normalize(r)[1] for r in arms.values()})
        if frozen_case:
            plan=frozen_case[decision_key][str(top_k)]
            if plan["workload"]["slo"]!=mode:
                raise ValueError("The held-out objective must match the frozen SLO profile.")
        else:
            plan=optimizer.choose(bundle,w,tuple(first["gpus"]),levels=levels,
                                  candidate_keys=list(arms),tp_pairs=tp_pairs,top_k=top_k,
                                  replay_rows=replay_rows)
        base_best=truth[best]["goodput"] if best else None
        methods={}

        def store(name,choice,preds=None,ranking=None,pruned=(),replay_used=0,supported=True,
                  replay_kind=None,replay_requested=0):
            eligible_choice=choice in eligible
            measured=truth.get(choice)
            unsampled=choice is not None and measured is None
            got=measured["goodput"] if eligible_choice else 0.
            best_found=(best in ranking[:top_k]) if best and ranking else None
            regret=(base_best-got)/base_best if base_best and not unsampled and supported else None
            captured_stability=measured["stability"] if measured else None
            stable_uncertain=(captured_stability=="CAPACITY_UNCERTAIN" and eligible_choice)
            raw_oracle=truth[stable_best]["goodput"] if stable_best else None
            stable_value=measured["goodput"] if choice in stable else 0.
            stability_regret=((raw_oracle-stable_value)/raw_oracle if raw_oracle and supported
                              and not unsampled and not stable_uncertain else None)
            replay_hashes=[]
            if frozen_case and replay_kind=="MATCHED_DISJOINT_SHORT_ONLINE_REPLAY":
                sources=frozen_case["replay"]["received"]
                replay_hashes=sorted({sources[k]["sha256"] for k in ranking or ()
                                      if k in sources and sources[k]["qualified"]})
            methods[name]=dict(choice=choice,eligible=eligible_choice,regret=regret,rank_top_k=best_found,
                               measured=measured,unmeasured_choice=unsampled,oracle=best,
                               structurally_supported=supported,
                               missed_eligible=bool(best and supported and not eligible_choice and not unsampled),
                               false_feasible=choice is not None and not eligible_choice and not unsampled,
                               pred_abstentions=choice is None,online_replays=replay_used,
                               replay_kind=replay_kind,replay_candidates_requested=replay_requested,
                               qualified_sealed_replay_sha256=replay_hashes,
                               sustained_regret=stability_regret,stability=captured_stability,
                               sustained_nominal_pass_but_unstable=bool(eligible_choice and
                                  captured_stability=="UNSTABLE_OBSERVED"),
                               unresolved_stability=bool(raw_oracle and stable_uncertain),
                               false_pruning=sum(k in eligible for k in pruned),
                               p95_ratio_to_agg=(measured["p95_ms"]/truth[agg]["p95_ms"]
                                                 if measured and agg and measured["p95_ms"] and
                                                 truth[agg]["p95_ms"] else None),
                               goodput_ratio_to_agg=(measured["goodput"]/truth[agg]["goodput"]
                                                     if measured and agg and truth[agg]["goodput"] else None))
            if preds:
                methods[name]["prediction_checks"]={k:forecast_comparison(arms[k],p,truth[k]) for k,p in preds.items()
                                                     if k in arms and p is not None}
                methods[name]["rank_spearman"]=rank_correlation(truth,{k:p for k,p in preds.items()
                                                                      if p.get("estimate_available")})
        for lid,result in plan["methods"].items():
            if lid not in set(map(str,levels)):
                continue
            preds={r.get("key",r.get("placement_key")):r for r in result["predictions"]}
            store("A"+lid,result["choice"],preds,result["ranking"],result["model_pruned"])
        for lid,result in plan.get("replayed_methods",{}).items():
            # The native replay union was allocated only to the proposed
            # policy and B6. Other ablations have a matched zero-replay budget.
            if lid in set(map(str,levels)) and (not frozen_case or lid==str(frozen_case["primary_level"])):
                store("A"+lid+"_R"+str(top_k),result["choice"],ranking=result["shortlist"],
                      replay_used=result["replay_used"],replay_kind=result.get("replay_kind"),
                      replay_requested=len(result["shortlist"]))
        for name,body in plan["baselines"].items():
            choice=body["choice"] if "choice" in body else body["key"]
            store(name,choice,ranking=body.get("ranking",body.get("shortlist")),
                  pruned=body.get("model_pruned",()),
                  replay_used=body.get("replay_used",0),replay_kind=body.get("replay_kind"),
                  replay_requested=len(body.get("shortlist",[])))
        for name in ("B0_Agg","B1_FixedHybrid","B2_FixedFull","B3_FixedPartial","B4_Equal",
                     "B5_Proportional","B6_TriInferStyle","B7_Empirical"):
            if name not in methods:
                needed={"B0_Agg":{"T0"},"B1_FixedHybrid":{"T1"},"B2_FixedFull":{"T4"},
                        "B3_FixedPartial":{"T2","T3"}}.get(name,set())
                templates={x["template"] for x in plan["compatible"].values()}
                store(name,None,supported=not needed or bool(needed&templates))
        cohort=(frozen_case["cell"]["name"] if frozen_case else key[0])
        for m,outcome in methods.items():
            picked=outcome["choice"]
            if picked not in arms:
                continue
            for ref in ("B0_Agg","B1_FixedHybrid","B2_FixedFull","B3_FixedPartial",
                        "B6_TriInferStyle","B7_Empirical"):
                if ref==m or methods[ref]["choice"] not in arms:
                    continue
                against=methods[ref]["choice"]
                c,b=truth[picked],truth[against]
                comparisons[(cohort,m,ref)].append(dict(
                    candidate=picked,reference=against,seed=first["seed"],
                    startup=[arms[picked]["startup_epoch"],arms[against]["startup_epoch"]],
                    same_layout=picked==against,
                    candidate_eligible=c["eligible"],reference_eligible=b["eligible"],
                    warm_pair_qualified=bool(c["qualified_warm"] and b["qualified_warm"]),
                    actual_work_ratios=execution_ratio(arms[picked],arms[against]),
                    verified_counts=[arms[picked]["verified"],arms[against]["verified"]],
                    p95_ratio=c["p95_ms"]/b["p95_ms"]
                    if c["p95_ms"] and b["p95_ms"] else None,
                    goodput_ratio=c["goodput"]/b["goodput"] if b["goodput"] else None,
                    tpot_p95_ratio=latency_ratio(arms[picked],arms[against],"tpot_ms","p95"),
                    tbt_p99_ratio=latency_ratio(arms[picked],arms[against],"tbt_ms","p99"),
                    quality_pairs=problem_pairs(arms[picked],arms[against])))
        outputs.append(dict(experiment=key[0],pair=w.pair,budget=w.budget,trace_key=key[3],
                            cohort=cohort,seed=first["seed"],startup_epoch=first["startup_epoch"],
                            qps=w.qps,count=w.offered,algorithm=w.algorithm,verify_every=w.interval,
                            deadline=w.deadline,arrival=w.arrival,slo=mode,agg=agg,oracle=best,
                            quality_reference=quality_ref,
                            expected_candidates=len(frozen_case["decision_scope"]) if frozen_case else len(arms),
                            sustained_oracle=stable_best,sustained_eligible_count=len(stable),
                            missing_arms=sorted(set(frozen_case["decision_scope"])-set(arms)) if frozen_case else [],
                            empirical_candidate_count=len(truth),empirical_eligible_count=len(eligible),
                            layout_truth=truth,methods=methods,decision_wall_ms=plan["decision_wall_ms"],
                            arms={k:dict(path=r["path"],sha256=r["sha256"],startup_epoch=r["startup_epoch"])
                                  for k,r in arms.items()},scope=scope))
    return dict(cells=outputs,summary=summarize(outputs),paired=paired_results(comparisons),
                paired_warm_qualified=paired_results(comparisons,warm_only=True),
                complete_matched_replay=complete_replay_summary(outputs,top_k),
                unavailable_replay_budget_cells=unsupported_replay_budgets,limits=(
        "All regret is restricted to measured candidates. A nonqualifying or deferred choice "
        "with an eligible measured alternative has 100% regret. An unmeasured choice has no defined regret. "
        "Sustained regret additionally requires observed stability. A finite-eligible choice of uncertain "
        "stability is unresolved, not an observed stability failure."))


def paired_results(comparisons, *, warm_only=False):
    out=[]
    for (cohort,m,b),all_pairs in sorted(comparisons.items()):
        qualified=sum(x["warm_pair_qualified"] for x in all_pairs)
        pairs=[x for x in all_pairs if x["warm_pair_qualified"]] if warm_only else all_pairs
        vals=defaultdict(list)
        for x in pairs:
            for k,d in x["quality_pairs"].items():
                vals[k].append(d)
        tests=dict(quality=quality_pairs({k:mean(v) for k,v in vals.items()}))
        levels=defaultdict(list)
        for x in pairs:
            for k,ratio in x["actual_work_ratios"].items():
                levels[k].append(ratio)
        tests["per_offered_work_ratios"]={k:dict(median=median(rs),measured_pairs=len(rs))
                                         for k,rs in levels.items()}
        tests["same_layout_choices"]=sum(x["same_layout"] for x in pairs)
        tests["warm_qualified_pairs"]=qualified
        tests["attempted_pairs"]=len(all_pairs)
        for field in ("p95_ratio","goodput_ratio","tpot_p95_ratio","tbt_p99_ratio"):
            actual=[x[field] for x in pairs if x[field] is not None]
            starts=len({tuple(x["startup"]) for x in pairs if x[field] is not None})
            tests[field]=dict(median=median(actual) if actual else None,
                              ci95=interval(actual,stat=median) if starts==len(actual) and starts>=3 else None,
                              measured_pairs=len(actual),independent_start_pairs=starts)
        out.append(dict(cohort=cohort,method=m,baseline=b,**tests,
                        starts=[{k:v for k,v in x.items() if k!="quality_pairs"} for x in pairs]))
    return out


def complete_replay_summary(cells,top_k):
    baseline="B6_TriInferStyle"
    methods=sorted({k for c in cells for k in c["methods"] if k.endswith("_R"+str(top_k))})
    out={}
    def complete(r):
        return (r["replay_kind"]=="MATCHED_DISJOINT_SHORT_ONLINE_REPLAY"
                and r["online_replays"]==r["replay_candidates_requested"]>0)
    for name in methods:
        requested=[c for c in cells if name in c["methods"]]
        both=[c for c in requested if complete(c["methods"][name]) and complete(c["methods"][baseline])]
        out[name]=dict(complete_cells=len(both),requested_cells=len(requested),
                       complete_replay_protocols=len({r["cohort"] for r in both}),
                       measured_cells=[r["experiment"] for r in both],
                       summary={k:v for k,v in summarize(both).items() if k in (name,baseline)},
                       limitation="Both policies must have a qualified result for every requested replay candidate. "
                                  "This subset is separate from the all-decisions analysis.")
    return out


def summarize(cells):
    grouped=defaultdict(list)
    for r in cells:
        for method,res in r["methods"].items():
            grouped[method].append((r,res))
    out={}
    for m,rows in grouped.items():
        q=[x["regret"] for _,x in rows if x["regret"] is not None]
        checks=[a for _,x in rows for a in x.get("prediction_checks",{}).values() if a]
        errs=[p["p95_error"] for p in checks if p["p95_error"] is not None]
        qualified=[p for p in checks if p["actual_warm_qualified"]]
        qualified_errs=[p["p95_error"] for p in qualified if p["p95_error"] is not None]
        hits=[x["rank_top_k"] for _,x in rows if x["rank_top_k"] is not None]
        capa=[x["capacity_class_correct"] for x in checks if x["capacity_class_correct"] is not None]
        roles=[x["role_correct"] for x in checks if x["role_correct"] is not None]
        queue=[x["absolute_queue_growth_error"] for x in checks if x["absolute_queue_growth_error"] is not None]
        demand_abs=defaultdict(list)
        for row in checks:
            for role,err in row["demand_error"].items():
                if err["relative_error"] is not None:
                    demand_abs[role].append(err["relative_error"])
        sustained=[x["sustained_regret"] for _,x in rows if x["sustained_regret"] is not None]
        out[m]=dict(tests=len(rows),eligible_cells=len(q),median_regret=median(q) if q else None,
                    unsupported_cells=sum(not x["structurally_supported"] for _,x in rows),
                    p90_regret=pct(q,.90),p95_regret=pct(q,.95),worst=max(q,default=None),
                    missed=sum(x["missed_eligible"] for _,x in rows),
                    observed_sustained_regrets=len(sustained),
                    median_sustained_regret=median(sustained) if sustained else None,
                    p95_sustained_regret=pct(sustained,.95),
                    nominal_pass_but_unstable=sum(x["sustained_nominal_pass_but_unstable"] for _,x in rows),
                    unresolved_stability=sum(x["unresolved_stability"] for _,x in rows),
                    unmeasured_choices=sum(x["unmeasured_choice"] for _,x in rows),
                    replay_arm_references=sum(x["online_replays"] for _,x in rows),
                    distinct_qualified_sealed_replay_arms=len({sha for _,x in rows
                        for sha in x.get("qualified_sealed_replay_sha256",[])}),
                    false_feasible_choices=sum(x["false_feasible"] for _,x in rows),
                    false_pruned_candidates=sum(x["false_pruning"] for _,x in rows),
                    top_k_hits=sum(hits),top_k_denominator=len(hits),
                    p95_median_absolute_relative_error=median(errs) if errs else None,
                    p95_median_absolute_relative_error_warm_qualified=median(qualified_errs) if qualified_errs else None,
                    goodput_median_absolute_error=median(x["absolute_goodput_error"] for x in checks)
                    if checks else None,
                    false_feasible_forecasts=sum(x["false_feasible"] for x in checks),
                    false_infeasible_forecasts=sum(x["false_infeasible"] for x in checks),
                    true_feasible_forecasts=sum(x["classified_feasible"] and x["actual_eligible"] for x in checks),
                    true_infeasible_forecasts=sum(not x["classified_feasible"] and not x["actual_eligible"] for x in checks),
                    warm_qualified_forecast_checks=len(qualified),
                    qualified_false_feasible_forecasts=sum(x["false_feasible"] for x in qualified),
                    runtime_unqualified_predicted_feasible=sum(
                        x["classified_feasible"] and not x["actual_warm_qualified"] for x in checks),
                    forecast_check_count=len(checks),capacity_correct=sum(capa),capacity_checks=len(capa),
                    largest_host_queue_role_matches=sum(roles),host_queue_role_checks=len(roles),
                    queue_growth_median_absolute_fraction_error=median(queue) if queue else None,
                    queue_growth_cases=len(queue),demand_median_absolute_relative_error={
                         k:dict(median=median(v),cases=len(v)) for k,v in sorted(demand_abs.items())})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("bundle","runs","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--replay",type=Path)
    p.add_argument("--seal",type=Path,action="append",default=[])
    p.add_argument("--level",type=int,action="append",default=[])
    p.add_argument("--top-k",type=int,choices=(1,3,5),default=3)
    p.add_argument("--scope",choices=("DEVELOPMENT","FINAL_HELD_OUT"),required=True)
    p.add_argument("--interactive",action="store_true")
    a=p.parse_args()
    bundle=json.loads(a.bundle.read_text())
    runs=json.loads(a.runs.read_text())["runs"]
    replaced={r["sha256"] for r in bundle["calibrated"]}
    if any(r["sha256"] in replaced for r in runs):
        p.error("Evaluation input overlaps the fitted native records.")
    if a.scope=="FINAL_HELD_OUT" and any(not any(k in r["dataset"] for k in (
            "cap_extended_final","cap_extended_confirm","cap_math500_new","science_hold","code_hold",
            "aime25_new","aime26_hold","amc23_new")) for r in runs):
        p.error("A final result must use a reserved hold-out manifest.")
    if a.scope=="FINAL_HELD_OUT" and not a.seal:
        p.error("Final evaluation requires a pre-measurement decision receipt.")
    repl=optimizer.read_training([a.replay],matched_short_replay=True) if a.replay else None
    used=a.level or sorted(map(int,bundle["cost"]["models"]))
    result=evaluate(bundle,runs,levels=used,top_k=a.top_k,scope=a.scope,replay_rows=repl,
                    interactive=a.interactive,frozen=frozen_index(a.seal,optimizer.sha(a.bundle)) if a.seal else None)
    a.out.mkdir(parents=True,exist_ok=False)
    optimizer.save(a.out/"evaluation.json",result)
    with (a.out/"regret.csv").open("x",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(("experiment","pair","gpu_budget","qps","count","search","interval","trace","method",
                    "selected","empirical_best","eligible","regret","false_feasible"))
        for c in result["cells"]:
            for m,r in c["methods"].items():
                w.writerow([c["experiment"],c["pair"],c["budget"],c["qps"],c["count"],c["algorithm"],
                            c["verify_every"],c["trace_key"],m,r["choice"],r["oracle"],r["eligible"],
                            r["regret"],r["false_feasible"]])
    print(f"{len(result['cells'])} matched evaluation cells.",flush=True)


if __name__=="__main__":
    main()
