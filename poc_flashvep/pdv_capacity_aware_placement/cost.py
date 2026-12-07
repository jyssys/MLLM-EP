"""Estimate phase pressure with native capacity and a finite-horizon fluid queue."""

from dataclasses import asdict
from math import exp, log, log1p
from statistics import median
from time import perf_counter

import numpy as np

from . import baselines, capacity, demand
from .online import arrivals
from .placement import ROLES, from_measurement, ratios


LEVELS=range(15)


def finite_queue(work, pressure):
    """A fluid service envelope. This does not simulate GPU slots or Native batches."""
    if not pressure or work.qps<=0:
        return dict(wait_p90_s=0.,wait_p95_s=0., backlog_s=0., slope=0.)
    traffic = work.arrival if work.arrival in ("poisson","constant","bursty") else "poisson"
    estimates=[]
    for seed in (912401,912533,912593):
        # The virtual horizon preserves the requested time span. Bound solver
        # effort for production forecasts longer than the test cohorts.
        grouping=max(1,work.offered//4096)
        schedule=arrivals(traffic,max(1,work.offered//grouping),work.qps/grouping,seed)
        per_req=grouping*pressure/work.qps
        clock=0.
        waits=[]
        for at in schedule:
            clock=max(at,clock)+per_req
            waits.append(clock-at-per_req)
        waits.sort()
        tail=[waits[min(len(waits)-1,int(q*len(waits)))] for q in (.90,.95)]
        estimates.append((*tail,clock-schedule[-1]))
    return dict(wait_p90_s=median(x[0] for x in estimates),wait_p95_s=median(x[1] for x in estimates),
                backlog_s=median(x[2] for x in estimates),
                slope=max(0.,1-1/pressure) if pressure else 0.)


def empirical_capacity_guard(refs,work,placement):
    """Defer an empirical choice only with local negative Native evidence."""
    if work.slo!="reasoning" or work.horizon<60. or work.configuration!="controlled":
        return None
    points=[]
    for x in refs.get(work.pair,{}).get("loads",[]):
        if (x["layout"]!=placement.key or tuple(x.get("search_contract",()))!=work.shape
                or abs(x.get("bon_share",0.)-work.bon_share)>1e-9
                or max(x["qps"],work.qps)>1.35*min(x["qps"],work.qps)):
            continue
        rates=x.get("window_valid_rates",[])
        if len(rates)<3 or min(rates)<=0.:
            continue
        if x["window_state"]=="STABLE_OBSERVED" and x["qps"]>=work.qps:
            return None
        smooth=(max(rates)-min(rates))/median(rates)<=.25
        if x["window_state"]=="STABLE_OBSERVED" or smooth:
            points.append(x)
    overload=[x for x in points if x["window_state"]=="UNSTABLE_OBSERVED"]
    if not overload:
        return None
    transfer=not any(x["arrival"]==work.arrival for x in overload)
    observed_rate=max(rate for x in points for rate in x["window_valid_rates"])
    optimistic_rate=observed_rate*(1.10 if transfer else 1.)
    wait=finite_queue(work,work.qps/optimistic_rate)["wait_p90_s"]
    return dict(warn=wait>work.deadline,estimated_wait_p90_s=wait,
                optimistic_rate_req_s=optimistic_rate,arrival_transfer=transfer,
                observed_high_rate_req_s=observed_rate,
                sources=[x["path"] for x in points],overload_sources=[x["path"] for x in overload],
                evidence="PAST_NATIVE_WINDOWS_WITH_MODELED_RISK_NOT_A_CAPACITY_BOUND")


def fallback_stage_rates(refs,w,placement,amount):
    if "v" not in amount or amount["v"]<=0:
        return None
    if w.pair not in ("m2","m4","m5") and placement.v_tp==1:
        return None
    records=[x for x in refs.get(w.pair,{}).get("v_rates",[])
             if x["tp"]==placement.v_tp and x["rate_per_worker"]>0.]
    if not records:
        return None
    # A Native observed rate without a saturation signal is a lower bound.
    # Use the best observed reference and keep the source label explicit.
    best=max(records,key=lambda x:x["rate_per_worker"])
    return dict(rate=best["rate_per_worker"],source="MEASURED_RATE_LOWER_BOUND",
                paths=[best["path"]],scope="not a sustainable capacity estimate")


def capacity_features(work, placement, book, micro, refs, level):
    if level not in LEVELS:
        raise ValueError("Ablation level must be 0–14.")
    predicted=demand.estimate(book,work,search_aware=level>=1)
    x=predicted["work"]
    runtime_type = ("generative" if work.pair in ("m2","m4") else "scoring")
    v_items=x["v_candidates"] if level>=1 else x["v_calls"]
    if runtime_type=="generative" and level>=2:
        v_items=x["v_critique"]
    think=(capacity.think_service(micro,work.pair,work,x) if runtime_type=="generative" and
           level>=2 and v_items>0 else None)
    typical={"p":x["p_input"]/max(1.,x["p_calls"]),
             "d":x["p_input"]/max(1.,x["p_calls"]),
             "v":x["v_input"]/max(1.,x["v_candidates"])}
    p_cache=capacity.cache_ratio(refs,work,placement) if level>=3 else dict(ratio=1.,basis="GROSS_CONTEXT")
    amounts=dict(p=x["p_input"]*p_cache["ratio"],d=x["d_tokens"],v=v_items)
    stage_counts=placement.worker_counts()
    joint_batch=capacity.largest_joint_batch(micro,work.pair) if level==10 and work.slo=="reasoning" else 8
    rates={}
    missing=[]
    for role in ROLES:
        if amounts[role]<=0:
            continue
        length=typical[role] if level>=2 else (256. if role=="v" else 128.)
        use_joint=level>=4 and placement.gen_tp==placement.v_tp==1 and any(
            role in group and sum(amounts[x]>0 for x in group)>1 for group in placement.slots)
        if role!="v" and placement.gen_tp>1:
            rate=None
        else:
            rate=capacity.curve(micro,work.pair,role,length=length,deadline=work.deadline,
                                interactive=work.slo=="interactive" and level>=3,joint=use_joint,
                                joint_batch=joint_batch,tp=placement.v_tp if role=="v" else placement.gen_tp)
        if role=="v":
            # A colocated online rate already includes some interference.
            # Do not use it again inside the joint slowdown equation.
            native=(capacity.native_v_rate(refs,work,placement,context=typical["v"])
                    if level>=6 and "v" in placement.slots else None)
            measured_split=(dict(rate=v_items/think["service_s"],source=think["source"],
                                 think_service=think) if think and think["service_s"]>0. else None)
            rate=native or measured_split or rate or fallback_stage_rates(refs,work,placement,amounts)
            if rate is not None:
                core_unit="critique_tokens" if runtime_type=="generative" else "scored_candidates"
                scale=1.
                if level<2 and runtime_type=="generative":
                    scale*=x["v_candidates"]/max(1.,x["v_critique"])
                if level==0:
                    scale*=x["v_calls"]/max(1.,x["v_candidates"])
                rate=dict(rate,rate=rate["rate"]*scale,core_unit=core_unit,reference_rate=rate["rate"],
                          rate_unit_scale=scale)
        if not rate or rate["rate"]<=0. or stage_counts[role]==0:
            missing.append(role)
        else:
            rates[role]=rate
    if missing:
        return dict(workload=asdict(work),placement_key=placement.key,demand=predicted,amounts=amounts,
                    rates=rates,unknown_capacity_roles=missing)

    service={r:amounts[r]/rates[r]["rate"] if r in rates else 0. for r in ROLES}
    pressures={r:work.qps*service[r]/max(1,stage_counts[r]) for r in ROLES}
    pools={}
    for roles, n in ratios(placement).items():
        resident=[r for r in roles if amounts[r]>0]
        if not resident:
            continue
        stage_pressure={r:pressures[r] for r in resident}
        total=sum(stage_pressure.values())
        same_device=len(resident)>1 and placement.gen_tp==placement.v_tp==1
        if level>=4 and same_device:
            joint=capacity.ray_multiplier(micro,work.pair,resident,
                                         {r:v/total for r,v in stage_pressure.items()},
                                         context=typical,batch=joint_batch)
            rate=total/joint["factor"]
        else:
            joint=dict(source="INDEPENDENT_PHASE_RATE",factor=1.)
            rate=max(stage_pressure.values())
        pools[roles]=dict(rate_fraction=rate,gpu_slots=n,role_pressure=stage_pressure,joint=joint)
    hot=max(pools,key=lambda k:pools[k]["rate_fraction"]) if pools else None
    maximum=pools[hot]["rate_fraction"] if hot else 0.
    bottleneck=max(pools[hot]["role_pressure"],key=pools[hot]["role_pressure"].get) if hot else None
    cap=work.qps/maximum if maximum>0 else None
    native_floor=(capacity.observed_completion_floor(refs,work,placement,stable_local=level==14)
                  if level in (9,14) else None)
    sat_proxy=capacity.sustained_rate_proxy(refs,work,placement) if level==12 else None
    if level in (13,14):
        sat_proxy=capacity.local_sustained_rate_proxy(refs,work,placement)
    # Separate development candidate A9. A Native engine operating at a
    # larger continuous batch can exceed a small fixed-wave structural
    # rate. Do not predict a lower throughput than two observed interior
    # windows of a matched, earlier calibration.
    effective=max(cap,native_floor["rate"]) if cap and native_floor else cap
    if sat_proxy:
        effective=max(sat_proxy["rate"],native_floor["rate"]) if native_floor else sat_proxy["rate"]
    if effective and cap and effective!=cap:
        maximum=work.qps/effective
    backlog=(finite_queue(work,maximum) if level>=6 else dict(wait_p95_s=0.,backlog_s=0.,slope=0.))
    communication=(capacity.transport(refs,work,placement,x) if level>=5 else
                   dict(feature_ms=0.,source="FEATURE_ABLATED",paths=[]))
    comm=communication["feature_ms"]
    # A0–A7 differ by declared features only. All use the same candidate and
    # train/test sets. No actual target queue, completion or score enters here.
    features=[
        log1p(work.qps),log1p(amounts["p"]),log1p(amounts["d"]),log1p(amounts["v"]),
        log1p(sum(service.values())),log1p(pressures["p"]),log1p(pressures["d"]),log1p(pressures["v"]),
        log1p(maximum),max(0.,maximum-1.),log1p(backlog["wait_p95_s"]),
        log1p(backlog["backlog_s"]),log1p(comm),log1p(x["blocking_v"] if level==7 else 0.),
        log1p(predicted["uncertainty"]["v_candidates"]-1.) if level==7 else 0.,
        *(int(placement.template==t) for t in ("T0","T1","T2","T3","T4")),
        log1p(stage_counts["d"]),log1p(stage_counts["v"]),log1p(work.deadline),
    ]
    expansion=None
    if level==11:
        # Same D token count does not imply the same launch/release rate:
        # BoN can coalesce sibling samples in one generation group. This is
        # a search-workload feature, not a measurement of blocking GPU time.
        expansion=dict(generation_groups_per_worker_s=work.qps*x["p_calls"]/max(1,stage_counts["d"]),
                       generated_tokens_per_group=x["d_tokens"]/max(1.,x["p_calls"]),
                       scoring_candidates_per_group=x["v_candidates"]/max(1.,x["v_calls"]))
        features.extend(map(log1p,expansion.values()))
    return dict(workload=asdict(work),placement_key=placement.key,demand=predicted,amounts=amounts,
                v_runtime_type=runtime_type,verifier_work_unit=("critique output tokens" if
                    runtime_type=="generative" and level>=2 else "candidates" if level>=1 else "groups"),
                cache_adjustment=p_cache,rates=rates,role_s_per_request=service,stage_pressure=pressures,
                pools=pools,maximum_pressure=maximum,predicted_bottleneck=bottleneck,joint_batch=joint_batch,
                structural_capacity_req_s=cap,effective_capacity_req_s=effective,
                capacity_floor=native_floor,saturated_proxy=sat_proxy,
                queue=backlog,transport_feature=communication,
                launch_shape=expansion,
                calibration_bracket=capacity.interpolate_capacity(refs,work,placement),
                features=features,unknown_capacity_roles=[])


def zlogit(numerator, denominator):
    p=(numerator+.5)/(denominator+1.)
    return log(p/(1-p))


def condition_targets(row,w):
    values=baselines.truth(row,w)
    if values["p95_ms"] is None:
        return None
    # Learn the useful completion rate separately from the coverage gate.
    return [log1p(values["p95_ms"]/1000.),
            log1p(values["goodput"]),log1p(values["correct_goodput"]),
            zlogit(values["pass_rate"]*row["count"],row["count"]),
            zlogit(values["decode_pass_rate"]*row["count"],row["count"])]


def ridge(samples, penalty):
    if not samples:
        return None
    x=np.asarray([features for features,_ in samples],dtype=float)
    y=np.asarray([target for _,target in samples],dtype=float)
    mean,std=x.mean(axis=0),np.maximum(x.std(axis=0),.04)
    norm=(x-mean)/std
    design=np.column_stack((np.ones(len(norm)),norm))
    reg=np.eye(design.shape[1])*penalty
    reg[0,0]=0
    coeff=np.linalg.solve(design.T@design+reg,design.T@y)
    return dict(mean=mean.tolist(),std=std.tolist(),beta=coeff.tolist(),samples=len(samples),penalty=penalty)


def fit(rows,micro,*,levels=LEVELS,penalty=5.,deadlines=None):
    if penalty<=0:
        raise ValueError("Use a positive ridge penalty.")
    book=demand.fit(rows)
    refs=capacity.pair_refs(rows)
    artifacts={}
    masked={}
    for level in levels:
        data={}
        for profile in ("reasoning","interactive"):
            samples=[]
            for r in rows:
                if not demand.qualified(r) or r["pair"] not in book or r.get("counter_period"):
                    continue
                if r["algorithm"]=="cot":
                    continue
                deadline=(deadlines or {}).get(r["pair"],30) if profile=="reasoning" else 60
                work=demand.from_run(r,deadline,slo=profile)
                p=from_measurement(r)
                key=r["pair"],r["trace_key"]
                if key not in masked:
                    masked[key]=capacity.omit_trace(refs,*key)
                f=capacity_features(work,p,book,micro,masked[key],level)
                targets=condition_targets(r,work)
                if targets is not None and "features" in f:
                    samples.append((f["features"],targets))
            data[profile]=ridge(samples,penalty) if len(samples)>=12 else None
        artifacts[str(level)]=data
    return dict(demand=book,profile=micro,native_refs=refs,models=artifacts,training_paths=sorted(
        x["path"] for x in rows if demand.qualified(x)))


def rate_from_log(t):
    return max(0.,exp(min(t,15.))-1.)


def probability(x):
    return 1/(1+exp(-max(-30.,min(30.,x))))


def estimate(model,w,p,level):
    start=perf_counter()
    f=capacity_features(w,p,model["demand"],model["profile"],model["native_refs"],level)
    r=model["models"][str(level)][w.slo]
    if r is None or "features" not in f:
        return dict(f,estimate_available=False,prediction_ms=(perf_counter()-start)*1000.)
    x=(np.asarray(f["features"])-r["mean"])/r["std"]
    y=np.r_[1.,np.clip(x,-8.,8.)]@np.asarray(r["beta"])
    p95,g,c,passed,decode=y
    pass_p,decode_p=probability(passed),probability(decode)
    bracket=f["calibration_bracket"]
    supported_at_load=bracket["lower_qps"] is not None and bracket["lower_qps"]>=w.qps
    # Development variant A8. An empirical predictor can extrapolate a high
    # pass rate to a huge V pool with too little generation capacity. Treat a
    # severe unvalidated rate deficit as a feasibility warning, not as proof
    # of impossibility and not as an irreversible prune.
    guard=(level==8 and w.horizon>=60. and not supported_at_load and
           f["structural_capacity_req_s"] is not None and f["structural_capacity_req_s"]<.80*w.qps and
           f["queue"]["wait_p95_s"]>.35*w.deadline)
    # A12 targets sustained, measured capacity. The wait forecast is a
    # separate gate; it does not label a prior observed throughput as an
    # absolute capacity limit.
    guard=(guard or (level==12 and f["saturated_proxy"] is not None and w.horizon>=60. and
                     not supported_at_load and f["queue"]["wait_p90_s"]>w.deadline))
    # A13 requires local overload support. Do not reject a finite SLA solely
    # on the median: the most optimistic observed window must also fail.
    if level in (13,14) and f["saturated_proxy"] is not None and w.horizon>=60.:
        high=f["saturated_proxy"]["highest_observed_window_rate"]
        if f["capacity_floor"]:
            high=max(high,f["capacity_floor"]["rate"])
        guard=finite_queue(w,w.qps/high)["wait_p90_s"]>w.deadline
    return dict(f,estimate_available=True,key=p.key,p95_ms=1000*rate_from_log(p95),
                goodput=min(w.qps,rate_from_log(g)),correct_goodput=min(w.qps,rate_from_log(c)),
                pass_rate=pass_p,decode_pass_rate=decode_p,
                guarded_capacity_warning=guard,
                feasible=not guard and pass_p>=.9 and (w.slo!="interactive" or decode_p>=.95),
                prediction_ms=(perf_counter()-start)*1000.)
