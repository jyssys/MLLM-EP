"""Rank fixed native placements using calibration only, then score held-out regret."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from .probe import write


def family(roles):
    if all(x=="pdv" for x in roles):
        return "T0"
    if any("pd" in x for x in roles):
        return "T1"
    if any(x=="dv" for x in roles):
        return "T2"
    if any(x=="pv" for x in roles):
        return "T3"
    return "T4"


def slots(row):
    roles=row["layout"].split(",")
    return roles, [sum(p in r for r in roles) for p in "pdv"]


def calibration_descriptor(row):
    x=row["characterization"]
    n=row["completed"]
    g_rate=x["generation_tokens"]/n
    path=x["critical_path_mean_ms"]
    return dict(p=float(x["p_http_ms"]["p50"] or 15.)*x["generator_api_groups"]/n/1000,
                d=g_rate*float(row["tpot_p95_ms"] or 12.)/1000,
                v=x["v_logical_calls"]/n*float(x["v_rpc_ms"]["p50"] or 1.)/1000,
                p_d_calls=x["generator_api_groups"]/n, v_calls=x["v_logical_calls"]/n,
                blocks=x["v_blocking_calls"]/n, n_gen_tokens=g_rate,
                positive_gaps_per_request=x["positive_gaps"]/n,
                nixl_xfer_s_per_call=row.get("nixl_seconds",0)/max(1,row.get("nixl_transfers",0)),
                observed_ref_feedback_v_rpc_ms=path.get("v"),
                calibration_file=row["path"], evidence="CALIBRATION_HOST_SERVICE_PROXY")


def features(row,desc,level):
    roles, (np_,nd,nv)=slots(row)
    wp,wd,wv=[desc[k] for k in "pdv"]
    phase=np.array([wp/np_,wd/nd,wv/nv])
    q=float(row["qps"])
    # Calibrated latency proxies are not isolated GPU-seconds. D uses a
    # fixed effective batching factor for queue pressure, not latency.
    cap_work=np.array([wp,wd/8,wv])
    by_pool=np.array([sum(cap_work[i]/(np_,nd,nv)[i] for i,c in enumerate("pdv") if c in r) for r in roles])
    v_d=sum("dv" in r for r in roles)/nv
    v_p=sum("pv" in r or "pdv" in r for r in roles)/nv
    pd=sum("pd" in r for r in roles)/nd
    f=[wp,wd,wv,*phase,max(by_pool)]
    if level>=1:
        util=by_pool*q
        f += [q, max(util), sum(u*u for u in util), *list(phase*q)]
    if level>=2:
        f += [pd, v_p, v_d, q*wv*v_d, q*wv*v_p]
    if level>=3:
        n_split=not any("pd" in r for r in roles)
        # Use transfer time from the fixed reference run, not target QoS.
        # Memory headroom is a preflight input before user arrivals.
        memory=row.get("resident_mib_max") or 0
        f += [float(n_split), n_split*desc["p_d_calls"]*desc.get("nixl_xfer_s_per_call",0),
              max(len(r) for r in roles), memory/81559.]
    if level in (4,6):
        blocking=desc["blocks"]/max(1.,desc["v_calls"])
        f += [desc["blocks"], blocking*wv/nv, q*blocking*wv/nv,
              q*blocking*wv*v_d, q*blocking*wv*v_p, blocking*(wd/nd+wv/nv)]
    if level in (6,7):
        # Native counters sampled after preparation and before held arrivals.
        # A previous prompt is a coverage signal, not proof of warm kernels.
        ready=row.get("prompt_counts_before",[])
        for roles in (("agg","d"),("p",),("v",)):
            counters=[x["prompt_tokens"] for x in ready if x["role"] in roles]
            f.append(sum(n>0 for n in counters)/len(counters) if counters else 1.)
    return f


def ridge(x,y):
    x=np.asarray(x)
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    scale[scale<1e-8]=1.
    z=(x-center)/scale
    mu=np.mean(y)
    params=np.linalg.solve(z.T@z+np.eye(z.shape[1])*2.,z.T@(np.array(y)-mu))
    return lambda row: float(mu+((np.asarray(row)-center)/scale)@params)


def triinfer_style(rows,desc):
    # Approximate sizing only. Paper scoring uses profile-qualified stage
    # capacities. Here fixed host proxies are also replay-ranked using
    # calibration cases, with an explicit unmatched-template fallback.
    wp,wd,wv=[desc[k] for k in "pdv"]
    work=[wp,wd/8,wv]
    by_template=defaultdict(list)
    for row in rows:
        roles, counts=slots(row)
        if min(counts)==0:
            continue
        bottleneck=max(sum(work[i]/counts[i] for i,c in enumerate("pdv") if c in g) for g in roles)
        by_template[family(roles)].append((bottleneck,row["layout"]))
    return sorted(min(v) for v in by_template.values())


def pool_pressure(row,desc):
    roles,counts=slots(row)
    demands=[desc["p"],desc["d"]/8,desc["v"]]
    return max(sum(demands[i]/counts[i] for i,c in enumerate("pdv") if c in role) for role in roles)


def capacity_replay(candidates,calibration,qps,desc,top_k=3):
    # Completed finite cohorts are a replay envelope, not a sustained capacity.
    # Every calibration start at the offered rate must pass before it is used.
    rates=defaultdict(lambda:defaultdict(list))
    for r in calibration:
        rates[r["layout"]][r["qps"]].append(r)
    anchors={}
    for r in candidates:
        layout=r["layout"]
        passed={q:min(z["verified_gp"] for z in cohorts)
                for q,cohorts in rates[layout].items()
                if all(z["decode_rate"]>=.95 and z["verified_gp"]>0. for z in cohorts)}
        max_rate=max(passed,default=None)
        anchors[layout]=dict(maximum_passing_observed_rate=max_rate,
                             goodput_at_that_rate=passed.get(max_rate),
                             goodput_at_target_offered_rate=passed.get(qps),
                             covered=qps in passed)
    # For the coverage gate, do not extrapolate even within the observed range.
    # Among otherwise untested candidates retain phase-pressure ranking.
    def order(r):
        a=anchors[r["layout"]]
        return (not a["covered"],-(a["goodput_at_target_offered_rate"] or
                                   a["goodput_at_that_rate"] or 0.),
                -(a["maximum_passing_observed_rate"] or 0.),pool_pressure(r,desc),r["layout"])
    templates=defaultdict(list)
    for r in candidates:
        templates[family(slots(r)[0])].append(r)
    sized=[min(xs,key=order) for xs in templates.values()]
    ranked=sorted(sized,key=order)[:top_k]
    return [r["layout"] for r in ranked],anchors


def rank_correlation(a,b):
    def ranks(xs):
        return np.array([sum(y<x for y in xs) + .5*sum(y==x for y in xs) for x in xs])
    x,y=ranks(a),ranks(b)
    return float(np.corrcoef(x,y)[0,1]) if x.std() and y.std() else None


def kval(row):
    return (row["dataset"],row["search"],row["gpu_budget"],row["qps"],row["warm_count"],
            row["offered"],row["search_contract"],row["manifest_sha256"],row.get("evaluation_family","main"))


def unique_layouts(rows):
    # Keep physical repetition distinct in the file. Use the median per
    # started deployment to report a restricted empirical placement.
    by=defaultdict(list)
    for r in rows:
        by[r["layout"]].append(r)
    result=[]
    for layout, values in by.items():
        base=values[0].copy()
        for key in ("final_p95_ms","verified_gp","decode_rate"):
            measured=[r[key] for r in values if r[key] is not None]
            base[key]=median(measured) if measured else None
        base["eligible"]=all(r["decode_rate"]>=.95 and r["verified_gp"]>0. for r in values)
        base["n_starts"]=len({r["server_started_epoch"] for r in values})
        result.append(base)
    return result


def benchmark(raw):
    rows=[r for r in raw if r["scope"]=="MEASURED_ONLINE_SCREEN" and r["search"] in ("beam","dynamic")
          and r["verifier"]=="prm" and r["dataset"].startswith("math500") and r["v_pinned"] is None
          and not r["append_local"]
          and r["offered"]>=32 and not r["path"].startswith(("prof_","scale8_cap"))
          and r["path"].split("/")[0].startswith(("m1_3g","screen","held","followup","scale","floor3_",
                                                   "invariant_perf_"))]
    reference={}
    for search,q in (("beam",.65),("dynamic",1.5)):
        ref=next(r for r in rows if r["search"]==search and r["qps"]==q
                 and r["completed"] and r["path"].startswith("m1_3g_p_d_v_1"))
        reference[search]=calibration_descriptor(ref)
    calibration_attempts=[r for r in rows if r["dataset"]=="math500_cal" and r["qps"]<=1.5]
    train=[r for r in calibration_attempts if r["final_p95_ms"] is not None]
    evals=[r for r in rows if r["dataset"]!="math500_cal" or r["qps"]>1.5]
    fit_start=perf_counter()
    fitted={}
    for level in (0,1,2,3,4,6,7):
        inputs=[features(r,reference[r["search"]],level) for r in train]
        fitted[level]=dict(
            latency=ridge(inputs,[np.log(r["final_p95_ms"]) for r in train]),
            gp=ridge(inputs,[np.log(max(.01,r["verified_gp"])) for r in train]),
            slo=ridge(inputs,[r["decode_rate"] for r in train]))
        if level==4:
            feedback_inputs=inputs
    # M5 uses M4's latency and goodput fits and recalibrates rare-gap risk.
    def frequency(row):
        z=row["characterization"]
        return (z["long_gaps"]+.5)/(z["positive_gaps"]+1.)
    risk=ridge(feedback_inputs,[np.log(frequency(r)) for r in train])
    beta=[]
    for row in train:
        count=row["characterization"]["positive_gaps"]/row["completed"]
        survival=max(.01,min(.999,float(row["decode_rate"])))
        if count:
            beta.append(-np.log(survival)/(count*frequency(row)))
    beta0=median(beta) if beta else 1.
    fit_ms=(perf_counter()-fit_start)*1000
    by=defaultdict(list)
    for r in evals:
        by[kval(r)].append(r)
    out=[]
    for key, measured in sorted(by.items()):
        trace_by_layout=defaultdict(set)
        for r in measured:
            trace_by_layout[r["layout"]].add(r["trace_sha256"])
        paired=set.intersection(*trace_by_layout.values())
        candidates=unique_layouts([r for r in measured if r["trace_sha256"] in paired])
        if len(candidates)<2:
            continue
        desc=reference[key[1]]
        eligible=[r for r in candidates if r["eligible"]]
        best=max(eligible,key=lambda r:r["verified_gp"],default=None)
        lookup={r["layout"]:r for r in candidates}
        quality_anchor=[r for r in calibration_attempts if r["search"]==key[1] and r["gpu_budget"]==key[2]]
        def previous(layout):
            matched=[r["verified_gp"] for r in quality_anchor if r["layout"]==layout]
            return mean(matched) if matched else -1.
        tic=perf_counter()
        top=triinfer_style(candidates,desc)[:3]
        tri_order=[l for _,l in top]
        tri=sorted(tri_order,key=previous,reverse=True)
        fixed=max(candidates,key=lambda r:previous(r["layout"]))["layout"]
        out_cell=dict(group=key[:6],search_contract=json.loads(key[6]),manifest_sha256=key[7],
                      evaluation_family=key[8],
                      matched_trace_sha256=sorted(paired),empirical_best=best["layout"] if best else None,
                      best_verified_gp=best["verified_gp"] if best else None,
                      candidates=[{k:r[k] for k in ("layout","final_p95_ms","verified_gp","eligible","n_starts")}
                                  for r in candidates], models=[])
        def record(name,ranks,estimates=None,decode=None,gp=None,preflight=None):
            chosen=lookup[ranks[0]]
            choice=chosen["layout"] if decode is None or decode[chosen["layout"]]>=.95 else None
            if preflight is not None and not preflight[chosen["layout"]]["covered"]:
                choice=None
            qualified=chosen["verified_gp"] if choice and chosen["eligible"] else 0.
            # A deployment that abstains or violates the gate has no qualified capacity.
            regret=None if best is None else (best["verified_gp"]-qualified)/best["verified_gp"]
            item=dict(model=name, selected=chosen["layout"], ranking=ranks, held_regret=regret,
                      deployment_choice=choice, qualifying_gp=qualified,
                      measured_gp=chosen["verified_gp"], eligible=chosen["eligible"],
                      best_in_top3=best["layout"] in ranks[:3] if best else None)
            if estimates is not None:
                item["predicted_final_p95_ms"]=estimates
                err=[abs(estimates[k]-m)/m for k in estimates if (m:=lookup[k]["final_p95_ms"]) is not None]
                item["final_mape"]=mean(err) if err else None
                item.update(predicted_verified_gp=gp,predicted_decode=decode,
                            goodput_mae=mean(abs(gp[k]-lookup[k]["verified_gp"]) for k in gp),
                            rank_correlation=rank_correlation(
                                [gp[k] for k in gp],[lookup[k]["verified_gp"] for k in gp]),
                            feasibility_confusion={
                                f"pred{int(p)}_actual{int(y)}":sum(
                                    int((decode[k]>=.95)==p and lookup[k]["eligible"]==y) for k in decode)
                                for p in (False,True) for y in (False,True)})
            out_cell["models"].append(item)
        record("fixed_model_selected_on_calibration",[fixed])
        for template,label in (("T0","fixed_agg"),("T1","fixed_dedicated_v"),("T4","fixed_full_pdv")):
            choices=[r for r in candidates if family(slots(r)[0])==template]
            if choices:
                order=sorted(choices,key=lambda r:(previous(r["layout"]),r["layout"]),reverse=True)
                record(label,[r["layout"] for r in order[:1]])
        equal=sorted(candidates,key=lambda r:(np.var(slots(r)[1]),
                                               sum(len(role)>1 for role in slots(r)[0]),
                                               r["layout"]))
        record("equal_phase_slots",[r["layout"] for r in equal])
        proportional=sorted(candidates,key=lambda r:(pool_pressure(r,desc),r["layout"]))
        record("phase_demand_proportional",[r["layout"] for r in proportional])
        record("TriInfer_style_partial_proxy",tri)
        cap_order,capacity_anchors=capacity_replay(candidates,quality_anchor,key[3],desc)
        record("TriInfer_style_observed_SLO_envelope",cap_order,preflight=capacity_anchors)
        out_cell["models"][-1]["calibration_replays_by_layout"]=capacity_anchors
        for level,fit in fitted.items():
            begin=perf_counter()
            pred={r["layout"]:features(r,desc,level) for r in candidates}
            mlat={l:np.exp(fit["latency"](f)) for l,f in pred.items()}
            mgp={l:np.exp(fit["gp"](f)) for l,f in pred.items()}
            predicted_decode={l:fit["slo"](f) for l,f in pred.items()}
            order=sorted(pred,key=lambda l:(predicted_decode[l]>=.95,mgp[l],-mlat[l]),reverse=True)
            decision_ms=(perf_counter()-begin)*1000
            record(f"M{level}",order,mlat,predicted_decode,mgp)
            out_cell["models"][-1]["decision_ms"]=decision_ms
            if level==4:
                feedback_pred,feedback_lat,feedback_gp=pred,mlat,mgp
        begin=perf_counter()
        decode={l:np.exp(-beta0*desc["positive_gaps_per_request"]*np.exp(risk(f)))
                for l,f in feedback_pred.items()}
        order=sorted(feedback_pred,key=lambda l:(decode[l]>=.95,feedback_gp[l],-feedback_lat[l]),reverse=True)
        decision_ms=(perf_counter()-begin)*1000
        record("M5_gap_exposure",order,feedback_lat,decode,feedback_gp)
        out_cell["models"][-1]["calibration_cluster_factor"]=float(beta0)
        out_cell["models"][-1]["decision_ms"]=decision_ms
        out_cell["ranking_time_ms"]=(perf_counter()-tic)*1000
        out.append(out_cell)
    return dict(evidence="SIMULATED_PREDICTION_WITH_HELD_NATIVE_EVALUATION",
                reference=reference, training_files=[r["path"] for r in train],
                held_files=[r["path"] for r in evals], groups=out,
                calibration_measurement=dict(cohorts=len(train),
                    independent_starts=len({r["server_started_epoch"] for r in train}),
                    ridge_calibration_wall_ms=fit_ms,
                    serving_gpu_seconds=sum(r["gpu_budget"]*r["duration_s"] for r in train)),
                capacity_limit="SLO-trained host-cost proxy, not original TriInfer or physical service-demand rates.",
                regret_limit="Measured candidates only. Every start must pass Decode with positive Verified Goodput. "
                             "A no-feasible-deployment prediction represents abstention.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    write(a.out,benchmark(json.loads(a.runs.read_text())))


if __name__=="__main__":
    main()
