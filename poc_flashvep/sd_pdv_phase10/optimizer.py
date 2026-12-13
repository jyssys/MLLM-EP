"""Joint static P/DV selection with a capacity model and a round-tail model."""

from collections import defaultdict
from math import log2
from time import perf_counter

import numpy as np

from ..sd_pdv_phase7.candidate_registry import context_feasible, native_layout
from ..sd_pdv_phase7.latency_predictor import Learner
from .records import FIXED_K, KS


NEAR_TIE = .05


def candidate_space(method, budget, gates, context, context_limit=18432):
    if method not in KS or budget not in {3, 4, 5, 6, 8}:
        raise ValueError("The main search uses fixed-algorithm TP1 P/DV on 3 or more GPUs.")
    choices = []
    for k in KS[method]:
        for p in range(1, budget):
            dv = budget-p
            layout = native_layout(f"{p}p_{dv}dv", budget)
            key = method,k,budget,layout.name
            if not gates.get(key, False) or not context_feasible(layout, context, max_context=context_limit):
                continue
            choices.append((k, layout))
    return choices


def select(rows, minimum=.90, near=NEAR_TIE):
    """Report infeasibility explicitly. Do not turn best effort into a pass."""
    eligible = [r for r in rows if r["predicted_attainment"] >= minimum]
    if not eligible:
        choice = max(rows, key=lambda r:(r["predicted_attainment"], r["predicted_goodput"],
                                         -r["tpot_p95_ms"], -r["k"], r["layout"]), default=None)
        return {"status":"NO_FEASIBLE_CONFIGURATION", "selected":None, "best_effort":choice}
    top = max(r["predicted_goodput"] for r in eligible)
    front = [r for r in eligible if r["predicted_goodput"] >= (1-near)*top]
    choice = min(front, key=lambda r:(r["tpot_p95_ms"], r["ttft_p95_ms"],
                                      -r["predicted_goodput"], r["k"], r["layout"]))
    return {"status":"PREDICTED_FEASIBLE", "selected":choice, "best_effort":choice}


def decision_key(d):
    a = d.get("best_effort")
    return (a["k"], a["layout"]) if a else None


def weighted_quantile(v, w, q):
    order = np.argsort(v, kind="stable")
    return float(np.interp(q, (np.cumsum(w[order])-.5*w[order])/w.sum(), v[order]))


def round_donor(run, maximum=192):
    rows = run["rows"]
    ix = np.linspace(0, len(rows)-1, min(maximum, len(rows)), dtype=int)
    selected = [rows[i] for i in ix]
    usable = []
    for r in selected:
        if (not r[6] or r[5] <= 1 or not r[8] or not r[8][0]
                or any(x is None or not np.isfinite(x) for x in r[7]) or r[7][2] <= r[7][0]):
            usable.append(None)
            continue
        rounds, _, _, _ = r[8]
        ttft, _, e2e, burst = r[7]
        interval = (e2e-ttft)/rounds
        rounds_per_progress = rounds/(r[5]-1)
        usable.append([ttft, interval, rounds_per_progress, burst, r[5], r[1]])
    valid = [r for r in usable if r is not None]
    if len(valid) < 16 or len(valid)/len(selected) < .80:
        return None
    samples = np.asarray(valid, dtype=float)
    hist = [r[8][3] for r,z in zip(selected,usable,strict=True) if z is not None]
    prefix = np.zeros(max(map(len,hist)))
    for row in hist:
        prefix[:len(row)] += row
    prefix /= prefix.sum()
    return dict(samples=samples, prefix=prefix, coverage=len(valid)/len(selected),
                valid=len(valid), offered=len(selected), workload=run["workload"],
                source=run["path"],features=run["features"],
                medians=np.maximum(np.median(samples,axis=0), .0001),
                p95=np.quantile(samples,.95,axis=0))


def donor_distance(donor, features, demand, use_acceptance):
    x = donor["features"]
    variance = .7*abs(log2(x["input_mean"]/features["input_mean"]))
    variance += .4*abs(log2(x["cap_mean"]/features["cap_mean"]))
    variance += 1.05*abs(log2(x["qps"]/features["qps"]))
    variance += abs(x["natural"]-features["natural"])
    variance += .2*(x["arrival"] != features["arrival"])
    variance += .12*abs(log2(max(.25,x.get("burst8",1.5))/max(.25,features.get("burst8",1.5))))
    if use_acceptance and demand["acceptance"]:
        a = np.asarray(demand["acceptance"]["prefix"], dtype=float)
        b = donor["prefix"]
        k = min(len(a),len(b))
        variance += .75*(np.abs(a[:k]-b[:k]).sum()+a[k:].sum()+b[k:].sum())
    return variance


def project_donor(donor, base, inputs, use_progress):
    s = donor["samples"]
    median_ttf, median_interval, median_rpt, _, median_out, _ = donor["medians"]
    ttf = base["prediction"]["ttft_ms"]
    denom = max(.08,np.log(max(median_ttf,donor["p95"][0])/median_ttf))
    scale = np.log(ttf["p95"]/ttf["p50"])/denom
    ttft = ttf["p50"]*np.exp(np.clip(np.log(np.maximum(s[:,0], .02)/median_ttf)*scale,-5.,4.))

    # This is an exposed serving interval, not a GPU kernel or transfer cost.
    # The capacity model provides the central time per output token.
    # Retain the measured dependence between progress, interval, and gap.
    base_tpot = base["prediction"]["tpot_ms"]["p50"]
    projected_interval = base_tpot/median_rpt * s[:,1]/median_interval
    rates = s[:,2] if use_progress else np.full(len(s),median_rpt)
    tpot = projected_interval*rates
    burst = s[:,3]*(base_tpot/median_rpt)/median_interval
    caps0 = np.sort(s[:,5])
    ranks = (np.searchsorted(caps0,s[:,5],"left")+np.searchsorted(caps0,s[:,5],"right"))/(2*len(s))
    caps = np.quantile([r["cap"] for r in inputs], ranks)
    output_est = base["modeled_demand"]["out"]["mean"]*s[:,4]/median_out
    if not any(i["natural"] for i in inputs):
        output_est = caps
    output = np.minimum(caps,np.maximum(2.,output_est))
    return np.column_stack((ttft,tpot,ttft+tpot*(output-1),burst)), caps


def point(pred, k, layout):
    return dict(k=k,layout=layout.name,p=layout.p,dv=layout.dv,budget=layout.budget,
                predicted_goodput=pred["slo_goodput"], predicted_attainment=pred["slo_attainment"],
                ttft_p95_ms=pred["prediction"]["ttft_ms"]["p95"],
                tpot_p95_ms=pred["prediction"]["tpot_ms"]["p95"],
                e2e_p95_ms=pred["prediction"]["e2e_ms"]["p95"],
                burst_p95_ms=pred["prediction"]["request_burst_p95_ms"]["p95"],
                estimated_drain_s=pred["estimated_drain_s"],
                p_pressure=pred["modeled_demand"]["p_pressure"],dv_pressure=pred["modeled_demand"]["dv_pressure"],
                predicted_progress=(pred["modeled_demand"]["acceptance"] or {}).get("committed"),
                history_distance=pred["history_distance"])


class JointPredictor:
    def __init__(self, history, physical, kv=(), blend=.55, tail_weight=.65, controls=True):
        self.history = history
        self.m1 = Learner(history,physical,knob="M1",blend=blend,kv=kv)
        self.m0 = Learner(history,physical,knob="M0",blend=blend,kv=kv) if controls else None
        self.m2 = Learner(history,physical,knob="M2",blend=blend,kv=kv) if controls else None
        self.alpha = tail_weight
        self.donors = defaultdict(list)
        for r in history:
            if r["method"] in KS and (lay:=native_layout(r["layout"],r["budget"])).p:
                if lay.target_tp==lay.p_tp==1 and (s:=round_donor(r)):
                    self.donors[r["method"],r["k"],lay.name].append(s)

    def tail(self, base, method, k, layout, features, inputs, slo, *,
             progress=True, acceptance=True, enabled=True):
        result = point(base,k,layout)
        pool = self.donors.get((method,k,layout.name),[])
        if not enabled or not pool:
            return result | {"tail_component":"DISABLED" if not enabled else "NO_MATCHED_HISTORY"}
        if len(pool) < 2:
            return result | {"tail_component":"ONE_COHORT_ONLY"}
        nearby = sorted([(donor_distance(d,features,base["modeled_demand"],acceptance),d["source"],d)
                         for d in pool],key=lambda row:(row[0],row[1]))[:8]
        if nearby[0][0]>1.6:
            return result | {"tail_component":"OUTSIDE_CALIBRATED_REGION"}
        counts = []
        sample = []
        w = []
        for distance, _, d in nearby:
            v,caps = project_donor(d,base,inputs,progress)
            weight = np.exp(-2.5*(distance-nearby[0][0]))
            actual = slo.pass_vector(v,caps,np.ones(len(v),dtype=bool))
            # Missing progress does not count as measured SLO success.
            # For that fraction use the same aggregate point forecast.
            a = d["coverage"]*actual.mean()+(1-d["coverage"])*base["slo_attainment"]
            counts.append((weight,float(a)))
            sample.append(v)
            w.append(np.full(len(v),weight/len(v)))
        wt, joint = np.asarray(counts).T
        expected = float(np.dot(wt,joint)/wt.sum())
        values, weights = np.concatenate(sample), np.concatenate(w)
        p = self.alpha*expected+(1-self.alpha)*base["slo_attainment"]
        result.update(predicted_attainment=p,predicted_goodput=features["n"]*p/(
            features["arrival_window_s"]+base["estimated_drain_s"]),
            tail_component="HISTORICAL_ROUND_TAIL_MIXTURE", round_donor_count=len(nearby),
            round_nearest_distance=nearby[0][0],round_donors=[row[1] for row in nearby],
            round_donor_request_count=len(values),empirical_attainment=expected)
        for col, metric in enumerate(("ttft","tpot","e2e","burst")):
            key = metric+"_p95_ms"
            result[key] = self.alpha*weighted_quantile(values[:,col],weights,.95)+(1-self.alpha)*result[key]
        return result

    def predict(self, method, choices, x, inputs, slo, include_ablation=True):
        k0 = FIXED_K[method]
        score = {"C7":[], "C8":[]}
        for k, layout in choices:
            m = self.m1.predict(method,k,layout,x,inputs,slo)
            score["C7"].append(point(m,k,layout))
            score["C8"].append(self.tail(m,method,k,layout,x,inputs,slo))
            if k==k0 and self.m0 is not None:
                score.setdefault("C2",[]).append(point(self.m0.predict(method,k,layout,x,inputs,slo),k,layout))
                score.setdefault("C4",[]).append(point(self.m2.predict(method,k,layout,x,inputs,slo),k,layout))
            if include_ablation:
                for label, kwargs in (
                    ("without_round_progress",{"progress":False}),
                    ("without_acceptance_distribution",{"acceptance":False}),
                    ("without_streaming_tail",{"enabled":False})):
                    score.setdefault(label,[]).append(self.tail(m,method,k,layout,x,inputs,slo,**kwargs))
        score["C3"] = [r for r in score["C7"] if r["k"]==k0]
        score["without_joint_k"] = [r for r in score["C8"] if r["k"]==k0]
        budget = choices[0][1].budget if choices else 0
        score["C0"] = [r for r in score["C3"] if r["p"]==budget//2]
        score["C1"] = sorted(score["C3"],key=lambda r:(
            max(r["p_pressure"],r["dv_pressure"]), r["p"]))[:1]
        first_k = select([r for r in score["C7"] if r["p"]==budget//2], slo.minimum)["best_effort"]
        first_ratio = select(score["C3"],slo.minimum)["best_effort"]
        score["C5"] = [r for r in score["C7"] if first_k and r["k"]==first_k["k"]]
        score["C6"] = [r for r in score["C7"] if first_ratio and r["layout"]==first_ratio["layout"]]
        return {label:select(rows,slo.minimum)|{"ranking":rows} for label,rows in score.items()}

    def parameters(self):
        return {"tail_weight":self.alpha,"aggregate":self.m1.parameters(),
                "workload_only":self.m0.parameters() if self.m0 else None,
                "historical_m2":self.m2.parameters() if self.m2 else None,
                "donor_cohorts":sum(map(len,self.donors.values()))}
