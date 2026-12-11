"""Fit, validate, and freeze a static deployment from pre-run information."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter,time

import numpy as np

from .candidate_registry import context_feasible, job_key, native_layout
from .common import digest, fingerprint, read, stable_rank, write
from .history_dataset import arrival_features, input_row, summarize_inputs
from .latency_predictor import FEATURE_KNOBS, METRICS, Learner, SLO, known_inputs, measured
from .service_demand_model import load_kv, load_physical


VALID="QUALIFIED_SAME_TP_GREEDY"


def select(ranking,slo,uncertainty=True):
    if not ranking:
        return dict(status="NO_FEASIBLE_CONFIGURATION",selected=None,best_effort=None,
                    reason="No correctness-qualified layout fits the registered GPU and KV budget.")
    ranked=sorted(ranking,key=lambda r:(-r["slo_goodput"],r["layout"]))
    valid=[r for r in ranked if r["slo_attainment"]>=slo.minimum]
    if not valid:
        best=max(ranked,key=lambda r:(r["slo_attainment"],r["slo_goodput"],-len(r["layout"])))
        return dict(status="NO_FEASIBLE_CONFIGURATION",selected=None,best_effort=best["layout"],
                    reason="Every point estimate is below the minimum joint attainment.")
    near=[r for r in valid if r["slo_goodput"]>=.95*valid[0]["slo_goodput"]]
    stable=[r for r in near if r["attainment_low"]>=slo.minimum]
    use=stable if uncertainty and stable else near
    front=min(use,key=lambda r:(r["prediction"]["ttft_ms"]["p95"],
                                -r["slo_goodput"],r["layout"]))
    return dict(status="FEASIBLE_PREDICTED",selected=front["layout"],best_effort=front["layout"],
                reason="TTFT tie-break among candidates within 5% in predicted goodput. "
                +("Prefer candidates with a sufficient lower band." if uncertainty and stable
                  else "No lower-band constraint in this tie set."),
                uncertainty_applied=bool(uncertainty and stable),
                low_band_pass=front["attainment_low"]>=slo.minimum)


def predict_case(model,case,candidates,knob,band=.05):
    rows=case["inputs"]
    f=case["features"]
    slo=SLO(**case["slo"])
    if knob=="M2_without_burst":
        slo=replace(slo,consider_burst=False)
    if knob=="M2_arch_only":
        default="pd" if case["budget"]==2 else f"{case['budget']//2}p_{(case['budget']+1)//2}dv"
        candidates=[l for l in candidates if l.name in ("agg",default)]
    if knob=="M2_worker_only":
        candidates=[l for l in candidates if l.family=="P/DV"]
    ranking=[model.predict(case["method"],case["k"],l,f,rows,slo,error_band=band)
             |dict(layout=l.name,family=l.family,topology=asdict(l)) for l in candidates]
    decision=select(ranking,slo,uncertainty=knob!="M2_no_uncertainty")
    return decision | dict(ranking=ranking,objective=asdict(slo))


def budget_match(case,registry):
    as_key=lambda r:job_key(r["method"],r["k"],r["budget"],r["name"])
    key=(case["method"],case["k"],case["budget"])
    context=case["features"]["context_max"]
    options=[]
    excluded=[]
    for r in registry:
        if as_key(r)[:3]!=key:
            continue
        c=native_layout(r["name"],r["budget"])
        if r["scope"]!=VALID:
            excluded.append(dict(key=as_key(r),reason=r["scope"]))
        elif case["context"]>18432 and not any(g["workload"]==case["workload"] and g["passed"]
                                               for g in r["gates"]):
            excluded.append(dict(key=as_key(r),reason="EXTENDED_CONTEXT_GATE_MISSING"))
        elif not context_feasible(c,context,max_context=case["context"]):
            excluded.append(dict(key=as_key(r),reason="CONTEXT_OR_KV_INFEASIBLE"))
        else:
            options.append(c)
    return options,excluded


def case_features(case):
    fpath=Path(case["bank"])
    if digest(fpath)!=case["bank_sha256"]:
        raise ValueError("The held-out input bank differs from the frozen manifest.")
    bank=read(fpath)
    if bank["split"]!="confirm" or bank["workload"]!=case["workload"]:
        raise ValueError("Unexpected held-out bank.")
    sample=bank["rows"][case["warm"]:case["warm"]+case["n"]]
    inputs=[input_row(r,True) for r in sample]
    # The client knows its scheduled arrivals. Future execution timing and
    # natural output lengths are not deployment inputs.
    features=(summarize_inputs(inputs,case["n"],case["qps"],case["arrival"],case["arrival_window_s"])
              |arrival_features(case["arrival_schedule"]))
    return case | dict(inputs=inputs,features=features)


def split_validation(classes):
    # Hold out complete scenario keys from all data sources during tuning.
    # This is load/shape validation, not the final unseen-source evaluation.
    keys=set()
    for r in classes["B"]:
        if r["features"]["n"]>=32:
            keys.add(r["scenario"])
    key=set(sorted(keys,key=lambda x:stable_rank(77742,x))[::6])
    tr={s:[r for r in rows if r["scenario"] not in key] for s,rows in classes.items()}
    val=[r for r in classes["B"] if r["scenario"] in key]
    if len(val)>180:
        val=sorted(val,key=lambda r:stable_rank(77109,r["path"]))[:180]
    return tr,val


def validate(model,rows):
    cases=[]
    for r in rows:
        l=native_layout(r["layout"],r["budget"])
        pred=model.predict(r["method"],r["k"],l,r["features"],known_inputs(r))
        actual=measured(r)
        tail={}
        for name in METRICS:
            q=r["summary"][name]
            if q and q.get("p95"):
                tail[name]=abs(np.log(pred["prediction"][name]["p95"]/q["p95"]))
        cases.append(dict(scenario=r["scenario"],file=r["path"],method=r["method"],layout=r["layout"],
                          budget=r["budget"],estimated=pred["slo_attainment"],actual=actual["attainment"],
                          predicted_goodput=pred["slo_goodput"],goodput=actual["goodput"],
                          abs_log_p95={k:float(v) for k,v in tail.items()}))
    if not cases:
        raise ValueError("No development validation receipts.")
    abstain=[abs(r["estimated"]-r["actual"]) for r in cases]
    mae=float(np.mean(abstain))
    logs=[v for r in cases for v in r["abs_log_p95"].values()]
    tail=float(np.median(logs))
    gp=float(np.median([abs(r["predicted_goodput"]-r["goodput"])/max(1.,r["goodput"]) for r in cases]))
    eligible=np.asarray([r["actual"]>=.90 for r in cases],dtype=bool)
    predicted=np.asarray([r["estimated"]>=.90 for r in cases],dtype=bool)
    tp=int((eligible & predicted).sum())
    return dict(n=len(cases),attainment_mae=mae,median_abs_log_p95=tail,goodput_relative_median=gp,
                false_feasible=int((predicted&~eligible).sum()),predicted_feasible=int(predicted.sum()),
                feasible_precision=tp/max(1,int(predicted.sum())),feasible_recall=tp/max(1,int(eligible.sum())),
                error_band=float(np.quantile(abstain,.75)),
                fixed_tuning_score=2*mae+tail+gp,rows=cases)


def fit(history,physical,out,kv=()):
    tr,val=split_validation(history)
    combined=tr["B"]+tr["C"]
    reports={}
    choices={}
    for method in ("M0","M1","M2"):
        reports[method]={}
        for b in (.0,.55):
            m=Learner(combined,physical,method,b,kv=kv)
            reports[method][str(b)]=validate(m,val)
        winner=min(reports[method],key=lambda k:reports[method][k]["fixed_tuning_score"])
        choices[method]=float(winner)
    # Source comparison uses the same validation rows and cohort budget.
    counts={key:len(rows) for key,rows in tr.items()}
    n=min(counts.values())
    equal={}
    if n>=8:
        for key,rows in tr.items():
            subset=sorted(rows,key=lambda r:stable_rank(77181,r["path"]))[:n]
            equal[key]=validate(Learner(subset,physical,"M2",choices["M2"],kv=kv),val)
    ab={}
    def calibration_key(row):
        return (row["method"],row["k"],row["layout"],row["workload"],
                row["manifest_sha256"],row["prompt_set_hash"])
    calib={calibration_key(r):r for r in history["A"]}
    online={calibration_key(r):r for r in history["B"] if r["name"].startswith("b_histb_cal_")}
    comparable=sorted(calib.keys()&online.keys())
    if len(comparable)>=8:
        for key,pool in (("A",calib),("B",online)):
            subset=[pool[k] for k in comparable]
            ab[key]=validate(Learner(subset,physical,"M2",choices["M2"],kv=kv),val)
    write(out/"validation.json",dict(epoch=time(),recipe=choices,family="same-scope Ridge plus optional local blend",
        empirical_bands={k:reports[k][str(b)]["error_band"] for k,b in choices.items()},
        tuned=reports,equal_history=equal,equal_history_train_cohorts=n,development_train_counts=counts,
        same_input_A_B=ab,same_input_A_B_count=len(comparable),
        development_validation_scenarios=len({r["scenario"] for r in val})))
    learners={}
    combined=history["B"]+history["C"]
    for knob in FEATURE_KNOBS:
        learners[knob]=Learner(combined,physical,knob,choices.get(knob,choices["M2"]),kv=kv)
    for key,rows in history.items():
        if len(rows)>=8:
            learners["M2_H"+key]=Learner(rows,physical,"M2",choices["M2"],kv=kv)
    write(out/"model_parameters.json",{name:model.parameters() for name,model in learners.items()})
    return learners, {k:reports[k][str(b)]["error_band"] for k,b in choices.items()}


def tuned_layout(history,case,candidates,family,ar=False):
    names={c.name for c in candidates if family is None or c.family==family}
    by=defaultdict(list)
    for row in history:
        if row["budget"]!=case["budget"] or row["layout"] not in names:
            continue
        if ar and row["method"]!="ar" or not ar and (row["method"],row["k"])!=(case["method"],case["k"]):
            continue
        if row["workload"]!=case["workload"]:
            continue
        by[row["layout"]].append(row)
    medians=[]
    for name,rows in by.items():
        weight=[]
        for row in rows:
            d=abs(np.log(row["features"]["qps"]/case["qps"]))
            d+=.25*abs(np.log(row["features"]["input_mean"]/case["features"]["input_mean"]))
            a=measured(row,SLO(**case["slo"]))
            weight.append((float(d), a["attainment"], a["goodput"]))
        s=sorted(weight)[:min(4,len(weight))]
        median=float(np.median([item[1] for item in s]))
        best=float(np.median([item[2] for item in s]))
        medians.append((median>=case["slo"].get("minimum",.90),best,median,name))
    if medians:
        return max(medians)[3]
    return min(names) if names else None


def freeze(history,registry,test,out,models,bands,training_receipt):
    produced=[]
    begin=time()
    for base in test["cases"]:
        case=case_features(base)
        options,excluded=budget_match(case,registry)
        decisions={}
        inference={}
        t0=perf_counter()
        for key,model in models.items():
            t1=perf_counter()
            decisions[key]=predict_case(model,case,options,key,bands.get(key,bands["M2"]))
            inference[key]=perf_counter()-t1
        decisions["M2_no_round"]=decisions["M1"]
        for k in ("M2_no_uncertainty","M2_arch_only","M2_worker_only","M2_without_burst"):
            decisions[k]=predict_case(models["M2"],case,options,k,bands["M2"])
        picked=perf_counter()-t0
        g=case["budget"]
        static="pd" if g==2 else f"{g//2}p_{(g+1)//2}dv"
        native=tuned_layout(history,case,options,"P/DV")
        agg=tuned_layout(history,case,options,"Agg")
        ar_options=[native_layout(x["name"],g) for x in registry if x["method"]=="ar" and x["budget"]==g
                    and x["scope"]=="NATIVE_AR_CONTROL"]
        ar_pd=tuned_layout(history,case,ar_options,"P/DV",ar=True)
        ar_agg=tuned_layout(history,case,ar_options,"Agg",ar=True)
        valid_names={o.name for o in options}
        transfer=tuned_layout(history,case,[o for o in ar_options if o.name in valid_names],
                              None,ar=True)
        baselines=dict(B1="agg" if "agg" in valid_names else None,B2=agg,
                       B3=static if static in valid_names else None,B4=native,
                       B5=decisions["M0"]["best_effort"],B6=decisions["M1"]["best_effort"],
                       B7=transfer,B8=case.get("pv_layout"),B9a=ar_agg,B9p=ar_pd)
        produced.append({k:v for k,v in case.items() if k!="inputs"}|dict(
            predictions=decisions, baseline_selection=baselines, candidate_layouts=[asdict(o) for o in options],
            not_candidates=excluded,selection_cpu_s=picked,
            policy_prediction_and_selection_s=inference))
    write(out/"selection_lock.json",dict(
        epoch=begin,completed_epoch=time(),test_manifest_sha256=fingerprint(test),
        training_receipt=training_receipt,cases=produced,
        rule="Select before the first held-out server. Do not refit after observing it."),
          compact=True)
    return produced


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--physical",type=Path,action="append",required=True)
    p.add_argument("--kv",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--registry",type=Path)
    p.add_argument("--test",type=Path)
    a=p.parse_args()
    corpus={label:read(a.history/f"history_{label}.json") for label in "ABC"}
    physical=load_physical(a.physical)
    if not physical:
        raise ValueError("No qualified physical training anchor.")
    kv=load_kv(a.kv)
    fitset,bands=fit(corpus,physical,a.out,kv)
    if a.test:
        if not a.registry:
            p.error("A frozen candidate registry is required for deployment selection.")
        write(a.out/"physical_training_anchors.json",physical)
        write(a.out/"kv_training_anchors.json",kv)
        receipt=dict(history=digest(a.history/"history_receipt.json"),
                     registry=digest(a.registry),training_cohorts={k:len(v) for k,v in corpus.items()},
                     parameters=digest(a.out/"model_parameters.json"))
        choices=freeze(sum(corpus.values(),[]),read(a.registry),read(a.test),a.out,fitset,bands,receipt)
        for c in choices:
            print(c["case"],{name:c["predictions"][name]["best_effort"] for name in ("M0","M1","M2")})


if __name__=="__main__":
    main()
