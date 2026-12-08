"""Produce comparable 2GPU/3GPU CSV tables from closed Native studies."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

from ..pdv_capacity_aware_placement.evaluate import interval, problem_pairs, quality_pairs
from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_uncertainty_aware_placement.evaluate import pool_problem_delta
from .select import compare, cost, load, qualified


LABEL = dict(agg2="Agg DP2",agg2_affinity="Agg DP2 Affinity",agg3="Agg DP3",
             agg3_affinity="Agg DP3 Affinity",gen_v="PD/V",pv_d="PV/D",h2v1="2PD/1V",
             h1v2="1PD/2V",pv2_d="2PV/1D",pv_d2="1PV/2D",full="P/D/V")
INIT = {"pd_v":"h2v1","pv_d":"pv_d2"}


def csv_out(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x",newline="") as f:
        if columns:
            writer = csv.DictWriter(f,fieldnames=columns,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def frame(r):
    return dict(scope=r["experiment"],mode=r["mode"],cell=r["arm"],pair=r["pair"],
                dataset=r["source_dataset"],algorithm=r["algorithm"],width=r["width"],
                gap=r["verify_every"],qps=r["qps"],realized_qps=r["realized_qps"],gpus=len(r["gpus"]),
                physical_gpus=",".join(map(str,r["gpus"])),deadline_s=r["service"]["deadline"],
                offered=r["count"],unique=r["unique_problems"],decision_sha256=r["decision_sha256"])


def service(r, quality):
    s = r["service"]
    n = s["n"]
    ww = qualified(r)
    ni = quality.get("establishes_noninferiority",False)
    native = r["length"]["total_generated_native_tokens"]
    count = r["length"]["total_generated_recorded_tokens"]
    # Share one throughput definition in every row. The native counter is
    # a separate diagnostic, including incomplete server work if present.
    generator_output = count/s["duration_s"]
    out = dict(**frame(r),layout_id=r["case"],architecture=LABEL[r["case"]],route=r["route"],
               warm_jit_qualified=ww,status="MEASURED_ONLINE" if ww else "DIAGNOSTIC_WARM_OR_JIT",
               stability=r["sustained"]["label"],validated=s["verified"],
               completed=s["completed"],failed_generation=n-s["completed"],invalid_or_missing_verdict=n-s["verified"],
               valid_verification_pct=100*s["verified"]/n,verified_on_time=s["on_time"],
               reasoning_pct=100*s["on_time"]/n,
               decode_pct=100*r["verified_decode_pass"]/n, interactive_pct=100*s["i_joint"]/n,
               verified_goodput=s["common_verified_goodput"],correct_goodput=s["common_correct_goodput"],
               verified_goodput_including_drain=s["on_time"]/s["duration_s"],
               correct_goodput_including_drain=s["correct_on_time"]/s["duration_s"],
               accuracy_pct=100*s["correct"]/n,paired_quality_n=quality.get("unique_paired"),
               paired_accuracy_delta_pct=None if quality.get("mean_delta") is None else 100*quality["mean_delta"],
               paired_accuracy_lo_pct=None if not quality.get("ci95") else 100*quality["ci95"][0],
               paired_accuracy_hi_pct=None if not quality.get("ci95") else 100*quality["ci95"][1],
               paired_quality_NI=ni,eligible_R=ww and ni and s["on_time"]/n>=.90,
               sustained_eligible_R=ww and ni and s["on_time"]/n>=.90 and r["sustained"]["label"]=="STABLE_OBSERVED",
               eligible_I=ww and ni and s["i_joint"]/n>=.95,recorded_G_tok_s=generator_output,
               native_D_PD_tok_s=None if native is None else native/s["duration_s"],
               verifier_candidates_s=n*r["length"]["verification_candidates"]["mean"]/s["duration_s"],
               verifier_input_tok_s=n*r["length"]["verification_input_with_verdict"]["mean"]/s["duration_s"],
               verifier_critique_tok_s=n*r["length"]["verification_critique"]["mean"]/s["duration_s"],
               gpu_s_per_verified=(len(r["gpus"])*s["duration_s"]/s["verified"] if s["verified"] else None),
               window_duration_s=s["duration_s"],drain_s=s["drain_s"],sha256=r["sha256"],trace=r["path"])
    for k in ("ttft","tpot","tbt","final"):
        for q in (("p50","p95","p99") if k in ("tbt","final") else ("p50","p95")):
            out[k+"_"+q+"_ms"] = r[k+"_ms"][q]
    for role in ("agg","p","d","v"):
        native = r["native"].get(role,{})
        out[role+"_sequence_queue_mean_ms"]=native.get("wall_histograms",{}).get("queue",{}).get("mean_ms")
        out[role+"_preemptions"]=native.get("native_preemptions")
        out[role+"_prefix_queries"]=native.get("native_prefix_queries")
        out[role+"_prefix_hits"]=native.get("native_prefix_hits")
    conn = r["nixl"].get("d",{})
    out.update(nixl_recv_bytes=conn.get("bytes_transferred"),nixl_recv_count=conn.get("transfers"),
               nixl_avg_transfer_ms=conn.get("transfer_wall",{}).get("mean_ms"),
               nixl_failed=conn.get("failed_transfers"))
    return out


def best(rows, field, *, objective=None, more=False, tiebreak=()):
    good = [r for r in rows if r["warm_jit_qualified"] and r[field] is not None
            and (objective is None or r["eligible_"+objective])]
    return min(good,key=lambda r:((-1 if more else 1)*r[field],
                 *(r[k] if r[k] is not None else float("inf") for k in tiebreak),
                 r["final_p95_ms"] if r["final_p95_ms"] is not None else float("inf"),r["layout_id"]),
               default=None)


def best_metrics(rows, declared):
    r0 = rows[0]
    ms = dict(scope=r0["scope"],cell=r0["cell"],pair=r0["pair"],dataset=r0["dataset"],
              width=r0["width"],gap=r0["gap"],qps=r0["qps"],gpus=r0["gpus"],
              budget_complete=all(k in {r["layout_id"] for r in rows} for k in declared))
    for name,field,more,objective in (
            ("ttft","ttft_p95_ms",False,None),("tpot","tpot_p95_ms",False,None),
            ("tbt","tbt_p99_ms",False,None),("final","final_p95_ms",False,None),
            ("internal_decode","decode_pct",True,None),("interactive","interactive_pct",True,None),
            ("verified_goodput","verified_goodput",True,"R"),("correct_goodput","correct_goodput",True,"R"),
            ("generator_toks_s","recorded_G_tok_s",True,None)):
        winner = best(rows,field,objective=objective,more=more)
        ms["best_"+name] = winner["architecture"] if winner else None
        ms[name+"_value"] = winner[field] if winner else None
        if winner:
            ms[name+"_R_eligible"],ms[name+"_I_eligible"] = winner["eligible_R"],winner["eligible_I"]
    return ms


REGRET_COLUMNS = ("final_p95_regret","verified_gp_regret","correct_gp_regret",
                  "slo_gap_pp","eligible_candidates","calibration_missed_eligible",
                  "missed_eligible_selection")


def score_regrets(rows, observed, objective, *, complete, eligible_in_calibration):
    """Measure each loss against the eligible best for that particular metric."""
    actual = [r for r in rows if r["eligible_"+objective]]
    selectable = bool(observed and observed["eligible_"+objective])
    values = dict.fromkeys(REGRET_COLUMNS)
    # An incomplete suite does not support an all-registered-candidate regret.
    # The count is still useful and refers only to measured eligible candidates.
    values["eligible_candidates"] = len(actual)
    values["calibration_missed_eligible"] = sum(
        row["layout_id"] not in eligible_in_calibration for row in actual)
    if not actual or not complete:
        return values
    values["missed_eligible_selection"] = not selectable
    for name, field, larger in (("final_p95","final_p95_ms",False),
                                ("verified_gp","verified_goodput",True),
                                ("correct_gp","correct_goodput",True)):
        ref = best(actual,field,more=larger)
        values[name+"_best"] = ref["architecture"] if ref else None
        if ref and ref[field]>0:
            if selectable and observed[field] is not None:
                ratio = observed[field]/ref[field]
                values[name+"_regret"] = max(0.,1-ratio if larger else ratio-1)
            elif larger:
                values[name+"_regret"] = 1.
    field = "reasoning_pct" if objective=="R" else "interactive_pct"
    ref = best(actual,field,more=True)
    values["slo_best"] = ref["architecture"] if ref else None
    if ref and observed and observed[field] is not None:
        # Signed percentage-point gap, not a relative percentage.
        values["slo_gap_pp"] = ref[field]-observed[field]
    return values


def compare_choice(doc, rows):
    reg = doc["registration"]
    decision_path = Path(reg["decision"])
    lock = load(decision_path)
    if reg["decision_sha256"]!=sha(decision_path) or lock["locked_epoch"]>=reg["epoch"]:
        raise ValueError("The static decision was not frozen before final registration.")
    by = {r["layout_id"]:r for r in rows}
    trials, ratios = [], []
    for obj, met in (("R","verified_goodput"),("I","interactive_pct")):
        selected = lock["result"]["selected"][obj]
        observed = by.get(selected)
        initial = lock["result"]["best_with_initial_ratio"][obj]
        strongest = best(rows,met,objective=obj,more=True,
                         tiebreak=("tbt_p99_ms","tpot_p95_ms","ttft_p95_ms") if obj=="I" else ())
        complete = set(by)==set(reg["layouts"])
        regret = None
        if strongest and complete and (selected is None or observed):
            regret = (1-observed[met]/strongest[met]) if observed and observed["eligible_"+obj] else 1.
        diagnostic = score_regrets(rows,observed,obj,complete=complete,
                     eligible_in_calibration={r["layout"] for r in lock["result"]["candidates"] if r["eligible_"+obj]})
        summary = dict(**{k:rows[0][k] for k in ("scope","cell","pair","mode","dataset","width","gap","qps","gpus")},
                       objective=obj,selected=LABEL.get(selected),best_fixed=strongest["architecture"] if strongest else None,
                       initial_ratio_only=LABEL.get(initial),match=selected==strongest["layout_id"] if strongest else None,
                       regret=regret,complete=complete,selection_lock_sha256=reg["decision_sha256"],
                       proposed_eligible=bool(observed and observed["eligible_"+obj]),
                       all_registered_runtime_qualified=complete and all(m["warm_jit_qualified"] for m in rows),
                       policy=(lock.get("interactive_policy",{}).get("name") if obj=="I" else None)
                              or "ORIGINAL_STATIC",**diagnostic)
        if observed:
            summary.update({k:observed[k] for k in ("ttft_p95_ms","tpot_p95_ms","tbt_p99_ms","final_p95_ms",
                           "interactive_pct","reasoning_pct","verified_goodput","correct_goodput","accuracy_pct",
                           "paired_quality_NI")})
        trials.append(summary)
        if len(reg["gpus"])==3:
            for family, id0 in INIT.items():
                ratio = lock["result"]["best_ratio_per_family"][obj].get(family)
                actual, reference = by.get(ratio), by.get(id0)
                value = dict(**{k:summary[k] for k in ("scope","pair","dataset","width","gap","qps","objective")},
                             family=family,initial=LABEL[id0],selected=LABEL.get(ratio),
                             initial_eligible=bool(reference and reference["eligible_"+obj]),
                             selected_eligible=bool(actual and actual["eligible_"+obj]))
                if actual:
                    value.update({k:actual[k] for k in ("final_p95_ms","decode_pct","verified_goodput","accuracy_pct")})
                if reference:
                    value["initial_p95_ms"]=reference["final_p95_ms"]
                ratios.append(value)
    return trials,ratios


def repeated(reports):
    cohorts=defaultdict(list)
    for doc in reports:
        reg = doc["registration"]
        if reg["mode"] in ("final","confirm"):
            raw = doc["arms"]
            # Match cold starts before pooling performance or quality. The
            # per-arm CSV and failure ledger retain incomplete starts.
            if {r["case"] for r in raw}!=set(reg["layouts"]) or not all(map(qualified,raw)):
                continue
            for r in raw:
                cohorts[(reg["decision_sha256"],reg["mode"],r["dataset"],r["count"])].append(r)
    output = []
    for (seal,mode,_,_), raw in sorted(cohorts.items()):
        pairs=defaultdict(list)
        for r in raw:
            pairs[r["experiment"]].append(r)
        variants=defaultdict(list)
        for e, rr in sorted(pairs.items()):
            by = {r["case"]:r for r in rr}
            baseline = "agg"+str(len(rr[0]["gpus"]))
            contrasts = [(r["case"],baseline) for r in rr if r["case"]!=baseline]
            contrasts += [("h1v2","h2v1"),("pv2_d","pv_d2"),("pv_d","gen_v"),("full","h2v1")]
            for candidate, reference in contrasts:
                r, base = by.get(candidate), by.get(reference)
                if not r or not base or not (qualified(r) and qualified(base)):
                    continue
                if r["trace_key"]!=base["trace_key"]:
                    raise ValueError("Do not pair different offered workload traces.")
                variants[(candidate,reference)].append((r,base))
        for (chosen,reference), matches in variants.items():
            p95 = [r["final_ms"]["p95"]/b["final_ms"]["p95"]
                   for r,b in matches if r["final_ms"]["p95"] and b["final_ms"]["p95"]]
            gp = [r["service"]["common_verified_goodput"]/b["service"]["common_verified_goodput"]
                  for r,b in matches if b["service"]["common_verified_goodput"]]
            quality = pool_problem_delta([problem_pairs(r,b) for r,b in matches])
            good_correct = [r["service"]["common_correct_goodput"]/b["service"]["common_correct_goodput"]
                            for r,b in matches if b["service"]["common_correct_goodput"]]
            token_ratios = {}
            for kind, quantile in (("ttft","p95"),("tpot","p95"),("tbt","p99")):
                v = [r[kind+"_ms"][quantile]/b[kind+"_ms"][quantile] for r,b in matches
                     if r[kind+"_ms"][quantile] and b[kind+"_ms"][quantile]]
                token_ratios[kind+"_"+quantile+"_ratio_median"] = median(v) if v else None
            output.append(dict(**{k:frame(matches[0][0])[k] for k in (
                "mode","pair","dataset","width","gap","qps","gpus","offered","physical_gpus")},
                layout=chosen,reference=reference,decision_sha256=seal,paired_start_count=len(matches),
                start_ids=[r["experiment"] for r,b in matches],
                p95_ratio_median=median(p95) if p95 else None,p95_mean_ratio_ci95=interval(p95) if len(p95)>=2 else None,
                p95_ratio_by_start=p95,verified_gp_ratio_median=median(gp) if gp else None,
                verified_gp_mean_ratio_ci95=interval(gp) if len(gp)>=2 else None,
                correct_gp_ratio_median=median(good_correct) if good_correct else None,
                correct_gp_mean_ratio_ci95=interval(good_correct) if len(good_correct)>=2 else None,
                selected_verified_counts=[[r["service"]["on_time"],b["service"]["on_time"]]
                                          for r,b in matches],
                selected_interactive_counts=[[r["service"]["i_joint"],b["service"]["i_joint"]]
                                             for r,b in matches],
                quality=quality,**token_ratios))
    return output


def paired_worker_ratios(raw, rows):
    """Record the same-budget ratio contrast separately from the selected ratio."""
    if len(raw[0]["gpus"])!=3:
        return []
    by = {r["case"]:r for r in raw}
    measurements = {r["layout_id"]:r for r in rows}
    diagnoses = []
    for family, left, right in (("pd_v","h2v1","h1v2"),("pv_d","pv2_d","pv_d2")):
        if left not in by or right not in by:
            continue
        a,b = (by[k] for k in (left,right))
        if a["trace_key"]!=b["trace_key"]:
            raise ValueError("Worker ratios must use the same offered trace.")
        quality = quality_pairs(problem_pairs(b,a))
        d = dict(**frame(a),family=family,left=LABEL[left],right=LABEL[right],
                 quality_right_minus_left=quality.get("mean_delta"),
                 quality_ci95_lo=(quality["ci95"][0] if quality.get("ci95") else None),
                 quality_ci95_hi=(quality["ci95"][1] if quality.get("ci95") else None),
                 paired_unique=quality.get("unique_paired"),
                 ni_right_vs_left=quality.get("establishes_noninferiority"))
        for direction, arm in (("left",a),("right",b)):
            values = measurements[arm["case"]]
            d.update({direction+"_"+key:values[key] for key in (
                "warm_jit_qualified","verified_on_time","reasoning_pct","interactive_pct","decode_pct",
                "ttft_p95_ms","tpot_p95_ms","tbt_p99_ms","final_p95_ms","verified_goodput","correct_goodput",
                "accuracy_pct","agg_sequence_queue_mean_ms","p_sequence_queue_mean_ms","d_sequence_queue_mean_ms",
                "v_sequence_queue_mean_ms","nixl_recv_count","nixl_recv_bytes","nixl_avg_transfer_ms")})
            d.update({direction+"_"+key+"_mean":arm["length"][key]["mean"] for key in (
                "total_generated_recorded","verification_candidates","verification_input_with_verdict",
                "verification_critique")})
            cutoff = arm["profile_checkpoints"][-1]
            d.update({direction+"_last_arrival_"+key:cutoff.get(key) for key in (
                "outstanding","p_outstanding","d_outstanding","v_outstanding")})
        diagnoses.append(d)
    return diagnoses


def selection_overview(rows):
    """Count eligible decisions without pooling Final and confirmation starts."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["mode"],r["objective"],r["policy"])].append(r)
    out = []
    for (mode,objective,policy), measured in sorted(groups.items()):
        comparable = [r for r in measured if r["all_registered_runtime_qualified"]]
        picked = [r for r in comparable if r["selected"]]
        adequate = [r for r in comparable if r["eligible_candidates"]]
        stat = dict(mode=mode,objective=objective,policy=policy,registered=len(measured),
                    comparable=len(comparable),selected=len(picked),actual_eligible_starts=len(adequate),
                    selected_eligible=sum(r["proposed_eligible"] for r in picked),
                    false_feasible=sum(not r["proposed_eligible"] for r in picked),
                    correct_abstentions=sum(not r["selected"] and not r["eligible_candidates"] for r in comparable),
                    eligible_best_matches=sum(r["match"] is True for r in adequate),
                    missed_eligible_starts=sum(r["missed_eligible_selection"] is True for r in adequate),
                    eligible_candidate_observations=sum(r["eligible_candidates"] for r in adequate),
                    calibration_missed_eligible=sum(r["calibration_missed_eligible"] for r in adequate))
        slo, floor = ("reasoning_pct",90) if objective=="R" else ("interactive_pct",95)
        failed = [(r[slo]<floor,not r["paired_quality_NI"]) for r in picked if not r["proposed_eligible"]]
        stat["failed_admission"] = dict(slo_only=failed.count((True,False)),
                     quality_only=failed.count((False,True)),both=failed.count((True,True)))
        for key in ("final_p95_regret","verified_gp_regret","correct_gp_regret","slo_gap_pp"):
            found = [r[key] for r in adequate if r[key] is not None]
            stat[key] = dict(n=len(found),median=median(found) if found else None,worst=max(found,default=None))
        out.append(stat)
    return out


def original_choice(doc):
    receipts = doc["case_receipts"]
    if not receipts:
        return None
    root = Path(receipts[0]["source"]).parents[2]
    profile = root/"review"/(doc["registration"]["name"]+".json")
    if not profile.is_file():
        return None
    digest = sha(profile)
    for path in (root/"design").glob("*.decision.json"):
        d = load(path)
        if not d.get("interactive_policy") and d["profile_sha256"].get(str(profile)) == digest:
            return (d["initial_short"] or d["result"]) if doc["registration"]["mode"]=="profile" else d["result"]
    return None


def tables(reports, out):
    work,two,three,metrics,held,ratios,costs,choices,runs=[],[],[],[],[],[],[],[],[]
    failures,pair_ratios=[],[]
    for doc in reports:
        reg = doc["registration"]
        failures.extend(dict(scope=reg["name"],pair=reg["pair"],mode=reg["mode"],**issue)
                        for issue in doc["failures"])
        if reg["mode"] in ("profile","long"):
            if doc["lease"]["started_epoch"] is None:
                continue
            x = cost(doc)
            locked = original_choice(doc)
            picking = locked or compare(doc)
            costs.append(dict(pair=reg["pair"],gpu_budget=len(reg["gpus"]),dataset=reg["dataset"],
                              qps=reg["cells"][0]["qps"],mode=reg["mode"],
                              beam_width=reg["cells"][0]["width"],interval=reg["cells"][0]["gap"],
                              selected_R=LABEL.get(picking["selected"]["R"]),
                              selected_I=LABEL.get(picking["selected"]["I"]),
                              selection_cpu_s=locked["cpu_selection_s"] if locked else None,
                              allocation_cpu_s=locked["cpu_worker_allocation_s"] if locked else None,
                              compare_cpu_s=locked["cpu_total_s"] if locked else None,
                              candidates_expected=len(reg["layouts"]),
                              **{k:v for k,v in x.items() if k!="missing_or_failed"}))
            continue
        for cell in reg["cells"]:
            raw = [r for r in doc["arms"] if r["arm"]==cell["key"]]
            panel = two if len(reg["gpus"])==2 else three
            missing = set(reg["layouts"])-{r["case"] for r in raw}
            for key in sorted(missing):
                issues = [f["reason"] for f in doc["failures"] if f["layout"]==key and
                          f.get("cell",cell["key"])==cell["key"]]
                panel.append(dict(scope=reg["name"],mode=reg["mode"],cell=cell["key"],pair=reg["pair"],
                      dataset=reg["dataset"],width=cell["width"],gap=cell["gap"],qps=cell["qps"],
                      gpus=len(reg["gpus"]),physical_gpus=",".join(map(str,reg["gpus"])),
                      registered_count=cell["n"],architecture=LABEL[key],layout_id=key,
                      status="NOT_QUALIFIED_NO_TRACE",detail=",".join(issues)))
            if not raw:
                continue
            if len({r["trace_key"] for r in raw})!=1:
                raise ValueError(f"Mismatched Native offered traces: {reg['name']} / {cell['key']}.")
            baseline = next((r for r in raw if r["case"]=="agg"+str(len(reg["gpus"]))),None)
            rows = [service(r,quality_pairs(problem_pairs(r,baseline)) if baseline else {}) for r in raw]
            panel.extend(rows)
            metrics.append(best_metrics(rows,reg["layouts"]))
            pair_ratios.extend(paired_worker_ratios(raw,rows))
            for r in raw:
                l = r["length"]
                work.append(dict(**frame(r),architecture=LABEL[r["case"]],
                                 **{k+"_"+q:v[q] for k,v in l.items() if isinstance(v,dict)
                                    for q in ("n","mean","p50","p95")},
                                 total_native_generator_tokens=l["total_generated_native_tokens"],sha256=r["sha256"]))
            if reg["mode"] in ("final","confirm"):
                chosen, alloc = compare_choice(doc,rows)
                held.extend(chosen)
                choices.extend({k:r[k] for k in ("scope","pair","dataset","width","gap","qps","gpus",
                      "objective","policy","selected","best_fixed","match","regret","complete",
                      "all_registered_runtime_qualified","proposed_eligible",*REGRET_COLUMNS)} for r in chosen)
                ratios.extend(alloc)
                runs.extend(rows)
    out.mkdir(parents=True,exist_ok=False)
    for filename,data in zip(("01_workload","02_two_gpu","03_three_gpu","04_best_by_metric","05_static_heldout",
                         "06_worker_allocation","07_profile_overhead","08_selection","09_repeated_starts"),
                         (work,two,three,metrics,held,ratios,costs,choices,runs),strict=True):
        csv_out(out/(filename+".csv"),data)
    save(out/"repeated_pairs.json",repeated(reports))
    save(out/"selection_overview.json",selection_overview(held))
    if pair_ratios:
        csv_out(out/"worker_ratio_pair_telemetry.csv",pair_ratios)
    if failures:
        csv_out(out/"failure_ledger.csv",failures)
    print(dict(two=len(two),three=len(three),heldout=len(held),failed=sum(len(d["failures"]) for d in reports)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    tables([load(path) for path in a.input],a.out)


if __name__=="__main__":
    main()
