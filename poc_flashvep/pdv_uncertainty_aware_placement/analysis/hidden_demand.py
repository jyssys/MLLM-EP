"""Estimate unreleased Search work from as-of events and disjoint reference curves."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from math import inf
from pathlib import Path
import re
from statistics import mean

import numpy as np

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..joint import read
from ..queue_ablation import paired, project
from ..risk import accuracy, fit, score, vector
from ..signals import end_d, end_v, finished_by, offline_prefixes
from ..trace_facts import DEADLINES


CUTS=(32,64,128)
AGE=(0.,.0625,.125,.25,.5,.75,1.,1.5,2.,3.,4.,8.)
MODES=("clock","v_only","d_only","user","user_dv","user_dv_ready",
       "user_dv_cadence","user_dv_search")


def policy_name(policy):
    return "beam" if policy in ("beam","semantic_beam") else policy


def shape(pair, settings, policy=None):
    alg=policy_name(policy or settings["algorithm"])
    return (pair,alg,int(settings["width"]),int(settings.get("verify_every",1)),
            int(settings.get("fanout",2)),int(settings.get("rounds",1)))


def event_work(row, cut):
    """Use branch cardinality only after the relevant release or prepare event."""
    verified_prepared=verified_released=verified_pending=unreleased_ready=0
    d_released=d_pending=d_completed_tokens=0
    active_gen=blocking_feedback=known_feedback=0
    d_slot_unknown=0
    end=row.get("observed_complete",row.get("done",inf))
    for g in row.get("generations",()):
        if g.get("started",inf)>=cut:
            continue
        stop=g.get("ended",inf)
        active_gen+=stop>=cut and end>=cut
        if stop<cut:
            # This list is set after the whole generation group returns.
            d_completed_tokens+=sum(g.get("output_lengths",()))
        for slot in g.get("emissions",()):
            if slot.get("d_submit",inf)>=cut:
                continue
            n=slot.get("branches")
            if n is None:
                d_slot_unknown+=1
                n=1
            d_released+=n
            if end_d(slot,min(end,stop))>=cut:
                d_pending+=n
    for v in row.get("verifications",()):
        prepare=v.get("v_prepare",v.get("started",inf))
        submit=v.get("v_submit",inf)
        if min(prepare,submit)>=cut:
            continue
        branches=len(v.get("branches",()))
        if prepare<cut:
            verified_prepared+=branches
            if submit>=cut:
                unreleased_ready+=branches
        if submit>=cut:
            continue
        verified_released+=branches
        if end_v(v,end)>=cut:
            verified_pending+=branches
        if v.get("blocking"):
            if min(v.get("ended",v.get("v_ready",inf)),end)<cut:
                known_feedback+=1
            else:
                blocking_feedback+=1
    return dict(d=d_released,v=verified_released,d_token_done=d_completed_tokens,
        d_pending=d_pending,d_slot_unknown=d_slot_unknown,d_active_gen=active_gen,
        v_prepared=verified_prepared,v_ready_unsent=unreleased_ready,
        v_pending=verified_pending,v_blocking=blocking_feedback,
        completed_feedback=known_feedback,active=not finished_by(row,cut))


def observed_prefix(rows, *, settings, pair, deadline, cut, plans=None):
    records=[]
    for i,row in enumerate(rows):
        if row["scheduled"]>=cut:
            continue
        # A mixed policy plan is known before arrival. Do not use a trace's
        # eventual branch selection or observed Search policy as an input.
        key=shape(pair,settings,plans[i] if plans else None)
        x=event_work(row,cut)
        x.update(age=(cut-row["scheduled"])/deadline,shape=key)
        records.append(x)
    return records


def reference_curves(raw, pair, deadline, take=128):
    # This function is for historical references only. Its outputs may not
    # be built from current deployment requests or any held-out fold.
    corpus=defaultdict(list)
    rows=raw["rows"]
    planned=raw.get("capacity_client",{}).get("search_by_arrival")
    for i in np.linspace(0,len(rows)-1,min(take,len(rows)),dtype=int):
        row=rows[i]
        key=shape(pair,raw["settings"],planned[i] if planned else None)
        if key[1]=="cot":
            continue
        xs=[event_work(row,row["scheduled"]+a*deadline) for a in AGE]
        corpus[key].append([[x["d"],x["v"]] for x in xs])
    return [dict(shape=key,n=len(rows),curve=np.mean(rows,axis=0).tolist())
            for key,rows in corpus.items()]


def compress(root, meta, *, diagnostic=False):
    path=root/meta["path"]
    if not path.resolve().is_relative_to(root.resolve()) or sha(path)!=meta["sha256"]:
        raise ValueError(f"Raw trace identity changed: {path}.")
    with gzip.open(path,"rt") as f:
        raw=json.load(f)
    pair=meta["pair"]
    if len(raw["rows"])!=meta["count"]:
        raise ValueError(f"Wrong offered cohort: {path}.")
    deadline=DEADLINES[pair]
    snapshots=offline_prefixes(raw,deadline,ladder=CUTS,add_burst=False)
    plans=raw.get("capacity_client",{}).get("search_by_arrival")
    prefixes=[dict(rung=n,base=vector(snapshots[:i+1],deadline,"phase"),
                   snapshot=s,
                   requests=observed_prefix(raw["rows"][:n],settings=raw["settings"],pair=pair,
                                            deadline=deadline,cut=raw["rows"][n]["scheduled"],plans=plans))
              for i,s in enumerate(snapshots) if (n:=s["rung"])]
    window=meta["sustained"]["interior_windows"]
    arrivals=sum(x["arrived"] for x in window)
    good=sum(x["verified_by"][str(deadline)] for x in window)
    label=meta["sustained"]["label"]
    reference=not diagnostic and label=="STABLE_OBSERVED" and arrivals>0 and good/arrivals>=.90
    # Put windows and duplicate cohorts from the same dataset label in the
    # same fold. This is a retrospective split, not a new Native hold-out.
    base=re.sub(r"_(?:load)?\d+(?:_.*)?$","",meta["dataset"])
    return dict(path=str(path),raw_sha256=meta["sha256"],pair=pair,trace_key=meta["trace_key"],
        group=f"{pair}:{base}",dataset=meta["dataset"],layout=meta["layout"],
        role_case=meta["case"],prefixes=prefixes,deadline=deadline,diagnostic=diagnostic,
        label_deadline=int(good/arrivals<.90) if arrivals else None,
        label_instability=int(label=="UNSTABLE_OBSERVED") if label in
                          ("STABLE_OBSERVED","UNSTABLE_OBSERVED") else None,
        reference=reference_curves(raw,pair,deadline) if reference else [])


def crunch(args):
    root,meta,diagnostic=args
    return compress(root,meta,diagnostic=diagnostic)


def reference_bank(records):
    observed=defaultdict(list)
    used=set()
    for r in sorted(records,key=lambda r:r["path"]):
        identity=(r["pair"],r["trace_key"])
        if not r["reference"] or identity in used:
            continue
        used.add(identity)
        for b in r["reference"]:
            k=tuple(b["shape"])
            observed[k].append(b["curve"])
    return {k:dict(curve=np.median(vals,axis=0),reps=len(vals)) for k,vals in observed.items()}


def find_curve(k, bank):
    k=tuple(k)
    if k in bank:
        stored=bank[k]
        return stored["curve"],stored["reps"],"exact"
    # Permit only a round-cap fallback. Scale the eventual Beam work, but
    # report it as a transfer approximation. Do not transfer between Models.
    alternatives=[(abs(k[-1]-j[-1]),-v["reps"],j) for j,v in bank.items()
                  if j[:-1]==k[:-1] and k[1]=="beam"]
    if not alternatives:
        return None
    _,_,j=min(alternatives)
    y=bank[j]
    return y["curve"]*(k[-1]/j[-1]),y["reps"],"round_cap"


def potential(records, bank):
    sums=Counter()
    supported=Counter()
    for row in records:
        if row["shape"][1]=="cot":
            continue
        fit_curve=find_curve(row["shape"],bank)
        if fit_curve is None:
            continue
        curve,reps,match=fit_curve
        supported[match]+=1
        age=max(0.,row["age"])
        expected=[float(np.interp(age,AGE,curve[:,i])) for i in range(2)]
        for i,q in enumerate(("d","v")):
            sums["expected_"+q]+=expected[i]
            sums["actual_"+q]+=row[q]
            if row["active"]:
                sums["capacity_"+q]+=curve[-1,i]
        if not row["active"]:
            continue
        ps_d=max(0.,float(curve[-1,0])-row["d"])
        ps_v=max(0.,float(curve[-1,1])-row["v"]-row["v_ready_unsent"])
        sums["potential_d"]+=ps_d
        sums["potential_v"]+=ps_v
        # Cross-stage path state, not another outstanding RPC count. This
        # is expected work, not a claim that the remaining branch exists.
        if row["d_active_gen"] and not row["v_blocking"]:
            sums["d_blocks_potential_v"]+=ps_v*min(2.,age)
            sums["d_blocks_overdue_v"]+=max(0.,expected[1]-row["v"]-row["v_ready_unsent"])
        if row["v_blocking"] and not row["d_active_gen"]:
            sums["v_blocks_potential_d"]+=ps_d*min(2.,age)
            sums["v_blocks_overdue_d"]+=max(0.,expected[0]-row["d"])
        sums["feedback_progress"]+=row["completed_feedback"]
        sums["historical_support"]+=reps
    return sums,supported


def predictors(p, bank):
    x=p["base"]
    rows=p["requests"]
    count=max(1,len(rows))
    q=x[:4]
    active=[r for r in rows if r["active"]]
    ages=[r["age"] for r in active]
    user_age=[mean(ages) if ages else 0.,max(ages,default=0.)]
    by=lambda k:sum(r[k] for r in active)/count
    ready=[by("v_ready_unsent"),by("d_active_gen"),by("v_blocking")]
    observed=project(x,"generic_dv")+user_age+ready
    s,cover=potential(rows,bank)
    cadence=[(s["expected_"+k]-s["actual_"+k])/max(1.,s["expected_"+k]) for k in ("d","v")]
    progress=[s["d_blocks_potential_v"]/max(1.,s["capacity_v"]),
              s["v_blocks_potential_d"]/max(1.,s["capacity_d"]),
              s["d_blocks_overdue_v"]/max(1.,s["expected_v"]),
              s["v_blocks_overdue_d"]/max(1.,s["expected_d"]),
              s["feedback_progress"]/count]
    return dict(clock=q,v_only=q+project(x,"generic_v")[10:],
                d_only=q+project(x,"generic_d")[10:],user=x[:10]+user_age,
                user_dv=project(x,"generic_dv")+user_age,user_dv_ready=observed,
                user_dv_cadence=observed+cadence,user_dv_search=observed+cadence+progress),s,cover


def fit_groups(records, diagnostic):
    groups=defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    def bank_except(*omit):
        return reference_bank([r for group,v in groups.items() if group not in omit for r in v])
    def candidates(rs,bank,cut,target):
        for r in rs:
            y=r["label_"+target]
            if y is None:
                continue
            for p in r["prefixes"]:
                if p["rung"]==cut:
                    vectors,s,cover=predictors(p,bank)
                    if sum(cover.values()) < len(p["requests"])*.8:
                        continue
                    yield r,p,vectors,y
    panels={}
    for cut in CUTS:
        for target in ("deadline","instability"):
            preds={k:[] for k in MODES}
            whole=[]
            for left_out in sorted(groups):
                train=[(r,p,v,y) for g,rs in groups.items() if g!=left_out
                       for r,p,v,y in candidates(rs,bank_except(g,left_out),cut,target)]
                test=list(candidates(groups[left_out],bank_except(left_out),cut,target))
                whole.extend(test)
                for k in MODES:
                    m=fit([dict(x=v[k],label=y) for _,_,v,y in train])
                    if m:
                        preds[k].extend(dict(path=r["path"],group=r["group"],label=y,p=score(m,v[k]))
                                        for r,_,v,y in test)
            stats={k:accuracy(v) for k,v in preds.items()}
            gains={k:paired(dict(rows=v),dict(rows=preds["user_dv_ready"])) for k,v in preds.items()}
            prepared={}
            for mode in MODES:
                model=fit([dict(x=v[mode],label=y) for _,_,v,y in whole])
                prepared[mode]=model
            transfer=[]
            for r in diagnostic:
                for p in r["prefixes"]:
                    if p["rung"]!=cut:
                        continue
                    xs,amounts,support=predictors(p,bank_except())
                    transfer.append(dict(path=r["path"],case=r["role_case"],snapshot=p["snapshot"],
                        support=support,potential=amounts,
                        descriptive_risk={
                            k:score(m,xs[k]) if
                            (k not in ("user_dv_cadence","user_dv_search") or
                             sum(support.values())>=.8*len(p["requests"])) else None
                            for k,m in prepared.items() if m},
                        later_deadline_failure=r["label_deadline"],
                        later_instability=r["label_instability"]))
            outcomes={k:{v["path"]:v for v in rows} for k,rows in preds.items()}
            recovered={}
            for k,control in (("v_only","d_only"),("v_only","user"),("user","user_dv_ready"),
                              ("user_dv_ready","user_dv_cadence"),
                              ("user_dv_cadence","user_dv_search")):
                pairs=[(r["p"]>=.5,outcomes[control][r["path"]]["p"]>=.5)
                       for r in preds[k] if r["label"] and r["path"] in outcomes[control]]
                recovered[f"{k}_to_{control}"]=dict(
                    bad_starts=len(pairs),both_miss=sum(not a and not b for a,b in pairs),
                    recovered=sum(not a and b for a,b in pairs),
                    lost=sum(a and not b for a,b in pairs))
            panels[f"{cut}_{target}"]=dict(summaries=stats,brier_delta_vs_ready=gains,
                target_arms=len({r["path"] for r in records if r["label_"+target] is not None}),
                brier_delta_search_vs_cadence=paired(dict(rows=preds["user_dv_search"]),
                                                    dict(rows=preds["user_dv_cadence"])),
                false_feasible_transitions=recovered,preds=preds,motivation_transfer=transfer)
    return panels


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("history-root","facts","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--diagnostic-root",type=Path)
    p.add_argument("--diagnostic-index",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--reuse-features",type=Path,
                   help="Use a prior timestamp-gated extract without rewriting it.")
    p.add_argument("--native-out",type=Path)
    a=p.parse_args()
    if a.reuse_features:
        with gzip.open(a.reuse_features,"rt") as f:
            result=json.load(f)
    else:
        items=[x["meta"] for x in read(a.facts) if x["meta"]["pair"] in ("m1","m3")
               and x["meta"]["count"]>=512 and x["meta"]["warm"]["qualified"]
               and x["meta"]["warm"]["shape_jit_qualified"]
               and policy_name(x["meta"]["settings"]["algorithm"])=="beam"]
        jobs=[(a.history_root,m,False) for m in items]
        if a.diagnostic_index:
            diag=json.loads(a.diagnostic_index.read_text())["runs"]
            if not a.diagnostic_root:
                p.error("Set the root for diagnostic paths.")
            filter_diag=[m for m in diag if m["experiment"]=="pdvi_m1_scoring_sustain_cal_s1"]
            jobs.extend((a.diagnostic_root,dict(m,pair="m1"),True) for m in filter_diag)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            result=list(pool.map(crunch,jobs))
    background=[r for r in result if not r["diagnostic"]]
    diag=[r for r in result if r["diagnostic"]]
    a.out.mkdir(parents=True,exist_ok=False)
    with gzip.open(a.out/"asof_features.json.gz","xt") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
    value=fit_groups(background,diag)
    save(a.out/"hidden_demand_ablation.json",dict(scope="RETROSPECTIVE_PREFIX_ABLATION",
         historical_facts_sha256=sha(a.facts),features_sha256=sha(a.out/"asof_features.json.gz"),
         previous_extract_sha256=sha(a.reuse_features) if a.reuse_features else None,
         historical_arms=len(background),diagnostic_arms=len(diag),
         group_count=len({r["group"] for r in background}),results=value,
         caveat="Fold excludes the dataset group. Training features also exclude their own group. "
             "Historical release curves are expected work, not future observed leaves or physical capacity. "
             "A pending RPC or a behavior label is not Native GPU queue time."))
    if a.native_out:
        if a.native_out.exists():
            p.error("Use a new calibration receipt.")
        calibration=native_calibration(result)
        calibration.update(features_sha256=sha(a.out/"asof_features.json.gz"),
                           ablation_sha256=sha(a.out/"hidden_demand_ablation.json"))
        save(a.native_out,calibration)
    print(len(background),len(diag),{k:s["summaries"]["user_dv_search"] for k,s in value.items()})


def native_calibration(records):
    """Fit once on retrospective development. Never adapt during a Native choice."""
    past=[r for r in records if not r["diagnostic"]]
    groups=defaultdict(list)
    for arm in past:
        groups[arm["group"]].append(arm)
    folds={g:reference_bank([r for r in past if r["group"]!=g]) for g in groups}
    out={}
    modes=("user_dv_ready","user_dv_cadence","user_dv_search")
    for rung in CUTS:
        frames={k:[] for k in modes}
        for arm in past:
            if arm["label_deadline"] is None:
                continue
            for p in arm["prefixes"]:
                if p["rung"]!=rung:
                    continue
                xs,_,support=predictors(p,folds[arm["group"]])
                if sum(support.values())<.8*len(p["requests"]):
                    continue
                for k in frames:
                    frames[k].append(dict(x=xs[k],label=arm["label_deadline"]))
        out[str(rung)]={k:fit(v) for k,v in frames.items()}
    bank=[dict(shape=k,curve=r["curve"].tolist(),reps=r["reps"])
          for k,r in sorted(reference_bank(past).items())]
    return dict(scope="FROZEN_HISTORICAL_NATIVE_RISK",bank=bank,models=out,
                thresholds=dict(predict_failure=.5,minimum_reference_coverage=.8),
                groups=sorted(groups),calibration_arms=len(past))


if __name__=="__main__":
    main()
