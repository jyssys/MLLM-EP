"""Score the value of observed acceptance only after deployment is frozen."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .candidate_registry import native_layout
from .common import digest, read, write
from .deployment_optimizer import case_features, select
from .evaluation import read_arms, summarize_configs
from .latency_predictor import Learner, SLO


def acceptance_rows(rows):
    arr=[]
    for r in rows:
        if r[6] and r[8] and r[8][0]>0 and r[8][1]>0:
            arr.append(r)
    return arr


def oracle(rows):
    cohort=acceptance_rows(rows)
    if not cohort:
        return None
    info=[r[8] for r in cohort]
    counts=np.zeros(16)
    for a in info:
        counts[:len(a[3])]+=a[3]
    rounds=sum(a[0] for a in info)
    drafted=sum(a[1] for a in info)
    accepted=sum(a[2] for a in info)
    progress=max(1.,sum(r[5]-1 for r in cohort)/rounds)
    return dict(ratio=accepted/drafted,committed=progress,rounds_per_token=1/progress,
                proposed=drafted/rounds,prefix=(counts/rounds).tolist(),tail_zero=counts[0]/rounds,
                support=len(cohort))


def acceptance_comparison(model,method,k,rows):
    train=model.demand.acceptance
    preds=defaultdict(list)
    prior_draft=0.
    prior_accepts=0.
    released=[]
    idx=0
    raw=acceptance_rows(rows)
    # Track only requests that completed before the scored request arrived.
    schedule=sorted((r[4]+r[7][2]/1000,r[8][1],r[8][2]) for r in raw)
    for r in raw:
        arrival_time=r[4]
        while idx<len(schedule) and schedule[idx][0]<arrival_time:
            _,d,a=schedule[idx]
            prior_draft+=d
            prior_accepts+=a
            idx+=1
        known=[dict(input_tokens=r[0],cap=r[1],natural=r[2],domain=r[3])]
        avg=train.estimate(method,k,known,"average")["ratio"]
        conditioned=train.estimate(method,k,known)["ratio"]
        online=(256*conditioned+prior_accepts)/(256+prior_draft)
        actual=r[8][2]/r[8][1]
        preds["historical_average"].append(abs(avg-actual))
        preds["workload_conditioned"].append(abs(conditioned-actual))
        preds["past_completion_update"].append(abs(online-actual))
        released.append(idx)
    return dict(n=len(raw),mae={name:float(np.mean(values)) for name,values in preds.items()},
                max_earlier_completed=max(released,default=0))


def run(raw,lock_file,history,training,out):
    gate=read(lock_file)
    if digest(history/"history_receipt.json")!=gate["training_receipt"]["history"]:
        raise ValueError("The oracle must reuse the frozen training data.")
    for key,want in gate["training_receipt"].get("history_digests",{}).items():
        if digest(history/f"history_{key}.json")!=want:
            raise ValueError("A training dataset changed after selection.")
    for key,filename in (("parameters","model_parameters.json"),
                         ("physical_digest","physical_training_anchors.json"),
                         ("kv_digest","kv_training_anchors.json")):
        if key in gate["training_receipt"] and digest(training/filename)!=gate["training_receipt"][key]:
            raise ValueError("A training receipt changed after selection: "+key)
    params=read(training/"model_parameters.json")["M2"]
    physical=read(training/"physical_training_anchors.json")
    kv=read(training/"kv_training_anchors.json")
    model=Learner(read(history/"history_B.json")+read(history/"history_C.json"),
                  physical,"M2",params["blend"],params["ridge"],kv=kv)
    if not np.allclose(model.beta,params["coefficients"],rtol=2e-8,atol=2e-8):
        raise ValueError("The oracle fit does not reproduce the frozen M2 parameters.")
    cases={c["case"]:c for c in gate["cases"]}
    arms,_=read_arms(raw,digest(lock_file),cases,gate["completed_epoch"])
    table=summarize_configs(arms,cases)
    results=[]
    for ident,c in cases.items():
        refs=[a for a in arms if a["case"]==ident and a["group"]=="native"
              and a["layout"]=="agg" and a["repeat"]==0]
        if not refs:
            continue
        r=refs[0]
        observed=oracle(r["arm"]["rows"])
        if observed is None:
            continue
        x=case_features(c)
        labels=[]
        for l in c["candidate_layouts"]:
            lay=native_layout(l["name"],c["budget"])
            labels.append(dict(layout=lay.name)|model.predict(c["method"],c["k"],lay,x["features"],
                x["inputs"],SLO(**c["slo"]),oracle=observed))
        selection=select(labels,SLO(**c["slo"]))
        a=next((a for a in table if a["case"]==ident and a["group"]=="native"
                and a["layout"]==selection["best_effort"]),None)
        results.append(dict(case=ident,scope="ACCEPTANCE_ORACLE_NOT_A_DEPLOYMENT",
                     acceptance_reference=r["file"],measured_acceptance=observed,
                     predictable_acceptance=acceptance_comparison(model,c["method"],c["k"],r["arm"]["rows"]),
                     selected=selection,selected_actual=a,predictions=labels))
    write(out,results)
    print("Acceptance oracle cases:",len(results),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","lock","history","training","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    run(a.raw,a.lock,a.history,a.training,a.out)


if __name__=="__main__":
    main()
