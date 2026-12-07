"""Replace one information group at a time in the previous cost predictor."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from math import log1p
from pathlib import Path
from statistics import median

import numpy as np

from ..pdv_capacity_aware_placement import cost, demand
from ..pdv_capacity_aware_placement.evaluate import pct
from ..pdv_capacity_aware_placement.optimizer import group_rank, save, sha
from ..pdv_capacity_aware_placement.placement import from_measurement


LENGTHS=("d_tokens","v_candidates","v_input","v_critique","v_verdict_input")
HIST=("A0","A1","A0_R3","B0_Agg","B1_FixedHybrid","B6_TriInferStyle","B7_Empirical")


def point_to_book(book, w, prediction):
    """Supply an explicit work vector to the frozen feature builder."""
    source=list(w.shape)
    init=w.initial_tokens or 1.
    shape=dict(shape=source,work=prediction["work"],
               p95_over_mean=prediction["uncertainty"],initial_tokens=init,paths=["EXPLICIT_WORK_VECTOR"])
    rows=[shape]
    if w.bon_share:
        rows.append(dict(shape,shape=["bon",w.width,1,w.rounds,w.fanout]))
    return dict(book,**{w.pair:rows})


def with_work(model,w,p,level,prediction):
    book=point_to_book(model["demand"],w,prediction)
    return cost.estimate(dict(model,demand=book),w,p,level)


def with_rate(estimate,model,w,level,rate):
    """Replace aggregate pressure, not unavailable phase-specific service."""
    if rate is None or not estimate["estimate_available"]:
        return estimate
    pressure=w.qps/rate
    features=list(estimate["features"])
    # Frozen cost.capacity_features order: two aggregate pressure terms
    # are followed by two queue terms. Stage features stay unchanged.
    features[8:10]=log1p(pressure), max(0.,pressure-1.)
    if level>=6:
        queue=cost.finite_queue(w,pressure)
        features[10:12]=log1p(queue["wait_p95_s"]),log1p(queue["backlog_s"])
    fit=model["models"][str(level)][w.slo]
    z=(np.asarray(features)-fit["mean"])/fit["std"]
    p95,g,c,dline,decode=np.r_[1.,np.clip(z,-8.,8.)]@np.asarray(fit["beta"])
    passed,old_decode=cost.probability(dline),cost.probability(decode)
    return dict(estimate,features=features,effective_capacity_req_s=rate,
                p95_ms=1000*cost.rate_from_log(p95),goodput=min(w.qps,cost.rate_from_log(g)),
                correct_goodput=min(w.qps,cost.rate_from_log(c)),pass_rate=passed,decode_pass_rate=old_decode,
                feasible=passed>=.9 and (w.slo!="interactive" or old_decode>=.95),
                aggregate_rate_oracle=True)


def observed_rate(r):
    s=r["sustained"]
    if not demand.qualified(r) or s["label"] not in ("STABLE_OBSERVED","UNSTABLE_OBSERVED"):
        return None
    windows=[v for v in s["interior_windows"] if v["duration_s"]>=20 and v["valid_done"]>0]
    if len(windows)<3:
        return None
    return median(x["valid_done"]/x["duration_s"] for x in windows)


def gate_long(result,r,truth):
    if observed_rate(r) is None:
        return result
    return dict(result,feasible=truth["slo_ok"] and r["sustained"]["label"]!="UNSTABLE_OBSERVED",
                used_future_long_slo=True)


def pick(values):
    ranked=group_rank([r for r in values if r.get("estimate_available")])
    return ranked[0]["key"] if ranked and ranked[0]["feasible"] else None


def judge(choice, cell):
    best=cell["oracle"]
    actual=cell["layout_truth"].get(choice)
    target=cell["layout_truth"].get(best)
    regret=None
    if target:
        regret=(target["goodput"]-actual["goodput"])/target["goodput"] if actual and actual["eligible"] else 1.
    gain=None
    if actual and actual["eligible"] and target and actual["goodput"]>0:
        gain=target["goodput"]/actual["goodput"]-1.
    return dict(choice=choice,regret=regret,missed=bool(target and not (actual and actual["eligible"])),
                ineligible=bool(actual and not actual["eligible"]),possible_relative_goodput_gain=gain,
                p95_ms=actual["p95_ms"] if actual else None,goodput=actual["goodput"] if actual else None)


def evidence(raw, cell, method, reference, prefix):
    selected=cell["methods"].get(method,{})
    k=selected.get("choice")
    truth=cell["layout_truth"].get(k)
    checks=selected.get("prediction_checks",{}).get(k,{}) if k else {}
    reasons=[]
    def note(category, detail):
        reasons.append(dict(category=category,detail=detail))
    if truth and not truth["qualified_warm"]:
        note("F10","Measurement warm coverage or shape JIT disqualified the chosen arm.")
    if truth and not truth["quality_floor_ok"]:
        note("F11","Chosen arm missed the registered raw accuracy floor.")
    if (truth and not truth["slo_ok"]) or (k is None and cell["oracle"]):
        note("F8","Measured SLO or an abstention with a measured eligible candidate.")
    obs=raw.get(k,reference)
    checks=checks or (selected.get("prediction_checks",{}).get(cell["agg"]) or {})
    for key, category in (("v_candidates","F1"),("d_tokens","F2"),("v_input","F3")):
        r=checks.get("demand_error",{}).get(key,{})
        if (r.get("relative_error") or 0)>=.25:
            note(category,dict(key=key,predicted=r["predicted"],observed=r["observed"]))
    w=obs["sustained"]["interior_windows"]
    if obs["sustained"]["label"]=="UNSTABLE_OBSERVED" and w:
        v=[a["v_outstanding_end"] for a in w]
        backlog=[a["unsettled_end"] for a in w]
        if len(v)>=3 and v==sorted(v) and v[-1]-v[0]>=4:
            note("F6",dict(v_outstanding=v,request_outstanding=backlog))
        else:
            stage=checks.get("actual_largest_native_queue_role")
            if stage in ("p","pd","d","g","agg","generation"):
                note("F7",dict(observed_host_bottleneck=stage,request_outstanding=backlog))
        if checks.get("capacity_class_correct") is False:
            note("F4","Finite load classification differs. This does not establish peak kernel capacity.")
    if prefix.get((cell["experiment"],method),False):
        note("F5","Measured short-to-final rank reversal on matched policy, not isolated horizon causality.")
    if truth and truth["qualified_warm"] and truth["slo_ok"] and truth["quality_floor_ok"] and k!=cell["oracle"] and not reasons:
        note("F12","Eligible rank difference; possible drain, batching or ordinary measurement variation.")
    return reasons


def case(model,cell,sources, *, level, reverse):
    arms={}
    for key,a in cell["arms"].items():
        r=sources[a["path"]]
        if r["sha256"]!=a["sha256"]:
            raise ValueError("A historical evaluation must match its native bytes.")
        arms[key]=r
    ref=arms.get(cell["agg"]) or next(iter(arms.values()))
    w=demand.from_run(ref,cell["deadline"],slo=cell["slo"])
    prior=demand.estimate(model["demand"],w,search_aware=level>=1)
    truth={k:v["mean"] for k,v in ref["per_verified_work"].items() if v["mean"] is not None}
    variants={"Rerank":[], "O1":[], "O2":[], "O3":[], "O4":[], "O2_O3":[], "O2_O3_O4":[]}
    available=[]
    for key,r in arms.items():
        p=from_measurement(r)
        baseline=cost.estimate(model,w,p,level)
        one=dict(prior,work={**prior["work"],**{k:truth[k] for k in ("v_candidates",) if k in truth}})
        joint=dict(prior,work={**prior["work"],**{k:truth[k] for k in LENGTHS if k in truth}})
        actual_rate=observed_rate(r)
        if actual_rate is not None:
            available.append(key)
        j=with_work(model,w,p,level,joint)
        jc=with_rate(j,model,w,level,actual_rate)
        for label, res in (
            ("Rerank",baseline),("O1",with_work(model,w,p,level,one)),("O2",j),
            ("O3",with_rate(baseline,model,w,level,actual_rate)),
            ("O4",gate_long(baseline,r,cell["layout_truth"][key])),
            ("O2_O3",jc),("O2_O3_O4",gate_long(jc,r,cell["layout_truth"][key])),
        ):
            variants[label].append(res)
    outcome={m:judge(pick(x),cell) for m,x in variants.items()}
    outcome["O5"]=judge(cell["oracle"],cell)
    for m in HIST:
        if m in cell["methods"]:
            k=cell["methods"][m]["choice"]
            outcome[m]=dict(judge(k,cell),failures=evidence(arms,cell,m,ref,reverse))
    return dict(experiment=cell["experiment"],cohort=cell["cohort"],level=level,reference=ref["path"],
                reference_valid=ref["verified"],reference_offered=ref["count"],workload=asdict(w),
                reference_demand={k:truth[k] for k in LENGTHS if k in truth},candidate_count=len(arms),
                observed_rate_available=available,restricted_best=cell["oracle"],methods=outcome)


def summarize(rows):
    methods=sorted({k for r in rows for k in r["methods"]})
    result={}
    for m in methods:
        use=[r["methods"][m] for r in rows if m in r["methods"]]
        regs=[r["regret"] for r in use if r["regret"] is not None]
        values=Counter(a["category"] for r in use for a in r.get("failures",[]))
        result[m]=dict(total=len(use),eligible=len(regs),regret_median=median(regs) if regs else None,
            regret_p95=pct(regs,.95),regret_worst=max(regs,default=None),missed=sum(r["missed"] for r in use),
            ineligible=sum(r["ineligible"] for r in use),failure_signals=dict(values))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("bundle","evaluation","runs","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--reversal-audit",type=Path)
    p.add_argument("--level",action="append",type=int,choices=(1,2,6))
    a=p.parse_args()
    bundle=json.loads(a.bundle.read_text())
    measurement={r["path"]:r for r in json.loads(a.runs.read_text())["runs"]}
    cells=json.loads(a.evaluation.read_text())["cells"]
    reverse={}
    if a.reversal_audit:
        reverse={(x["experiment"],x["method"]):x["short_goodput_rank_reversal"] for x in
            json.loads(a.reversal_audit.read_text())["rows"]}
    results={}
    for level in a.level or (1,2):
        rows=[case(bundle["cost"],c,measurement,level=level,reverse=reverse) for c in cells]
        results[str(level)]=dict(cells=rows,summary=summarize(rows))
    save(a.out,dict(scope="OFFLINE_ORACLE",bundle_sha256=sha(a.bundle),evaluation_sha256=sha(a.evaluation),
        runs_sha256=sha(a.runs),results=results,
        limit="O3 is a saturated or stable finite measured rate, not maximum capacity. O4 uses qualified long "
              "SLO and queue status with unchanged ranking scores. O1/O2 use one measured reference arm. "
              "Rerank restricts the prior cost predictor to measured layouts. Historical choices are not reranked."))
    print(f"{len(cells)} historical starts, levels {','.join(results)}.")


if __name__=="__main__":
    main()
