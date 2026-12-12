"""Reuse Phase VII M1 and seal actions before held-out serving."""

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter, time

import numpy as np

from ..sd_pdv_phase7.common import digest, fingerprint, read, write
from ..sd_pdv_phase7.deployment_optimizer import budget_match, case_features, predict_case, tuned_layout
from ..sd_pdv_phase7.latency_predictor import Learner
from .evaluation import analyze


def prior_predictor(archive, inputs):
    sealed = archive/"sealed"
    history = {k:read(sealed/"history"/f"history_{k}.json") for k in "BC"}
    training_digests = {k:digest(sealed/"history"/f"history_{k}.json") for k in "BC"}
    old_params = read(sealed/"model_parameters.json")["M1"]
    parameters = read(sealed/"validation.json")
    fit = history["B"] + history["C"]
    future_prompts = {r["prompt_sha256"] for r in read(inputs["bank"])["rows"]}
    collisions = future_prompts & {r[9] for cohort in fit for r in cohort["rows"]}
    if collisions:
        raise ValueError(f"Frozen M1 history overlaps {len(collisions)} held-out prompt hashes.")
    model = Learner(fit, read(sealed/"physical_training_anchors.json"), "M1",
                    parameters["recipe"]["M1"], kv=read(sealed/"kv_training_anchors.json"))
    new = model.parameters()
    for key in ("coefficients","center","scale","mean_target"):
        if not np.allclose(new[key],old_params[key],rtol=1e-7,atol=1e-8):
            raise ValueError(f"The reproducible Phase VII M1 fit differs for {key}.")
    case = case_features(inputs | dict(case="phase9_longbench_new_documents", budget=3,
              method="dflash",k=15,context=18432,workload="w6",slo={"minimum":.90}))
    registry = read(sealed/"candidate_registry.json")
    options, excluded = budget_match(case,registry)
    estimate = predict_case(model,case,options,"M1",parameters["empirical_bands"]["M1"])
    return dict(predictions=estimate,
        previous_native_pd=tuned_layout(fit,case,options,"P/DV"), case=case["case"],
        fitting_s=new["fitting_wall_s"], history_size=len(fit), history_file_hashes=training_digests,
        same_coefficients=True, heldout_training_prompt_collisions=len(collisions),
        target_features=case["features"], excluded=excluded, budget=3,
        scope="Exact frozen Phase VII M1 refit. Prediction uses new test inputs only.")


def design(row):
    mode = row["policy"]
    return (row["layout"],mode,row["configured_budget"],
            row["prefill_limit"] if mode!="native" else None)


def summarize_configs(rows):
    buckets = {}
    for row in rows:
        buckets.setdefault(design(row),[]).append(row)
    table = {}
    for key, values in buckets.items():
        params={fingerprint(r["policy_config"]) for r in values if r["policy_config"]}
        if len(params)>1 and key[1]!="native":
            raise ValueError("Development grouping mixed scheduler settings.")
        record = {f:median([v[f] for v in values if v.get(f) is not None]) for f in
                  ("attainment","slo_goodput","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95",
                   "request_burst_p95_ms_p95","output_tok_s","arrival_to_drain_s","arrival_window_s")}
        table[key] = record | dict(n=sum(v["offered"] for v in values),
                  paths=[v["source"] for v in values], cohorts=len(values),
                  policy_config=values[0]["policy_config"])
    return table


def config_record(key, table=None):
    layout,policy,global_cap,prefill_cap=key
    return dict(layout=layout,policy=policy,batch_tokens=global_cap,prefill_cap=prefill_cap,
                policy_config=(table[key]["policy_config"] if table else {}))


def tune_static(table):
    table = {k:r for k,r in table.items() if k[1] in {"native","prefill"}}
    if not table:
        raise ValueError("No fixed baseline has development measurements.")
    rank = sorted(table,key=lambda v: (table[v]["attainment"]<.90,-table[v]["slo_goodput"],
                                       table[v]["ttft_ms_p95"],v[0],v[2],v[3] or 0))
    return rank[0]


def adjusted(prior, base, variant, inputs):
    """A shrunken matched-design residual on the fixed M1 forecast."""
    weight = min(base["n"],variant["n"]) / (min(base["n"],variant["n"])+128)
    metrics = deepcopy(prior["prediction"])
    for metric in ("ttft_ms","tpot_ms","e2e_ms","request_burst_p95_ms"):
        tail = metric+"_p95"
        if metric not in metrics or base[tail]<=0:
            continue
        metrics[metric]["p95"] *= (variant[tail]/base[tail])**weight
    attain = min(1.,max(0.,prior["slo_attainment"]
                        + weight*(variant["attainment"]-base["attainment"])))
    drain = max(0.,prior["estimated_drain_s"] + weight*(
        (variant["arrival_to_drain_s"]-variant["arrival_window_s"])
        -(base["arrival_to_drain_s"]-base["arrival_window_s"])))
    return dict(slo_attainment=attain, slo_goodput=inputs["n"]*attain/(inputs["arrival_window_s"]+drain),
                prediction=metrics, estimated_drain_s=drain, residual_weight=weight,
                calibration_baseline=base["paths"], calibration_variant=variant["paths"])


def select(rows):
    feasible = [x for x in rows if x["slo_attainment"]>=.90]
    if not feasible:
        best = max(rows,key=lambda x:x["slo_goodput"]) if rows else None
        return dict(status="NO_FEASIBLE_CONFIGURATION", selected=None,best_effort=best)
    best_goodput = max(x["slo_goodput"] for x in feasible)
    best = min((x for x in feasible if x["slo_goodput"]>=.95*best_goodput),
               key=lambda x:(x["prediction"]["ttft_ms"]["p95"], -x["slo_goodput"], x["layout"],x["policy"]))
    return dict(status="PREDICTED_FEASIBLE",selected=best,best_effort=best)


def freeze(raw, inputs, prior, qualified_current):
    start=perf_counter()
    observed, *_ = analyze(raw)
    if any(r["holdout"] for r in observed):
        raise ValueError("Freeze the selection before any held-out outcomes exist.")
    forecast = {r["layout"]:r for r in prior["predictions"]["ranking"]}
    native_development = ("dev_longbench_native_", "dev_natural_")
    filtered = [r for r in observed if r["dev"] and r["declared_split"]=="pressure"
                and r["layout"] in forecast and Path(r["source"]).parts[1].startswith(native_development)
                and not r["correctness_only"] and not r["batch_invariant"] and r["method"]=="dflash"
                and r["k"]==15 and r["qps"]==inputs["qps"] and r["workload"]=="w6" and r["budget"]==3]
    table = summarize_configs(filtered)
    picks = {}
    for layout,f in forecast.items():
        base = table.get((layout,"native",8192,None))
        if base is None:
            continue
        for key, variant in table.items():
            if key[0]!=layout:
                continue
            if key[1] not in {"native", "prefill", "load", "aggregate", "deadline", "sass"}:
                continue
            if key[1]!="native" and (layout,key[1]) not in qualified_current:
                continue
            picks[key]=config_record(key,table)|adjusted(f,base,variant,inputs)
    if not picks:
        raise ValueError("No registered configurations with matched development evidence.")
    existing = {k:v for k,v in table.items() if k[0] in forecast
                and (k[1]=="native" or (k[0],k[1]) in qualified_current)}
    m1 = prior["predictions"]["best_effort"]
    sass = [v for k,v in picks.items() if k[1]=="sass"]
    deadline = [v for k,v in picks.items() if k[1] in {"load","aggregate","deadline"}]
    naive = [v for k,v in picks.items() if k[1] in {"native","prefill"}]
    return dict(epoch=time(), input_fingerprint=fingerprint(inputs), test_bank_sha256=inputs["bank_sha256"],
                selection_wall_s=perf_counter()-start, development_cohorts=len(filtered),
                baseline_static=config_record(tune_static(existing),table),
                fixed_m1=dict(layout=m1,policy="native",batch_tokens=8192,prefill_cap=None),
                worker_only=config_record(tune_static({k:v for k,v in existing.items() if k[0]!="agg"}),table),
                scheduler_only=select([r for r in sass if r["layout"]==m1]),
                generic=select(deadline), generic_joint=select(deadline+naive), joint=select(sass+naive),
                sass_only=select(sass), rankings=list(picks.values()),
                scope="Matched development residuals only. No held-out outcome read or used.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--qualified", type=Path)
    a = p.parse_args()
    inputs = read(a.inputs)
    if a.prior:
        result=freeze(a.raw,inputs,read(a.prior),{tuple(r) for r in read(a.qualified)})
    else:
        result=prior_predictor(a.archive,inputs)
    write(a.out,result)
    print("Saved",a.out,flush=True)


if __name__ == "__main__":
    main()
