"""Calibrate effective stage rates without equating native wall time with GPU time."""

from collections import defaultdict
from bisect import bisect_left
import gzip
import json
from pathlib import Path
from statistics import mean, median

from .demand import qualified
from .placement import ROLES, from_measurement


def read_probes(paths):
    profiles={}
    for path in paths:
        with gzip.open(path,"rt") as f:
            item=json.load(f)
        if item["evidence"]!="MEASURED_MICROBENCHMARK":
            raise ValueError("Native wave data must be identified as a microbenchmark.")
        profile=profiles.setdefault(item["pair"],{"isolated":[],"joint":[],"paths":[]})
        profile["paths"].append(str(path))
        profile["isolated"].extend(dict(role=r["role"],bucket=r["bucket"],batch=r["submitted_batch"],source=str(path),
                                       **r["summary"]) for r in item["isolated"])
        for value in item["envelopes"]:
            ratios={}
            growth={}
            for role, windows in value["stats"].items():
                offered=sum(x["offered_work"] for x in windows)
                if offered:
                    ratios[role]=sum(x["completed_work"] for x in windows)/offered
                    growth[role]=(windows[-1]["unsettled_end"]-windows[0]["unsettled_start"])/max(
                        1,sum(x["submitted"] for x in windows))
            keys=tuple(sorted(value["role_share"]))
            shares={k:value["role_share"][k] for k in keys if value["role_share"][k]>0}
            ok=set(ratios)==set(shares) and min(ratios.values(),default=0.)>=.9 and max(
                growth.values(),default=0.)<=.1
            profile["joint"].append(dict(mix=value["mix"],pressure=value["coefficient"],
                                         shares=shares,observed_completion_fraction=ratios,
                                         observed_outstanding_growth=growth,passes=ok,
                                         context={r:x["mean_input_tokens"] for r,x in value["work"].items()
                                                  if x.get("mean_input_tokens")},
                                         shape_bucket=value.get("shape_bucket","long"),
                                         joint_batch=value.get("joint_batch",8),
                                         source=str(path),
                                         offered_seconds=value["offered_seconds"]))
    return profiles


def add_think_profiles(profiles,descriptors):
    """Load critique and one-token verdict controls without pooling their units."""
    for spec in descriptors:
        pair,name=spec.split(":",1)
        if pair not in ("m2","m4"):
            raise ValueError("ThinkPRM phase probes are for the two generative pairs.")
        path=Path(name)
        with gzip.open(path,"rt") as f:
            raw=json.load(f)
        if raw.get("evidence")!="MEASURED_MICROBENCHMARK":
            raise ValueError("ThinkPRM phase calibration must be isolated native microbenchmark evidence.")
        slot=profiles.setdefault(pair,{"isolated":[],"joint":[],"paths":[]})
        slot["paths"].append(str(path))
        for c in raw["cases"]:
            width=c["submitted_width"]
            starts=[]
            prompt_work=decode_work=0
            input_span=decode_span=0.
            for i in range(0,len(c["samples"]),width):
                wave=c["samples"][i:i+width]
                first=min(x["arrival"] for x in wave)
                delivered=max(x["arrival"]+.001*x["token_delivery_ms"][0] for x in wave)
                done=max(x["rpc_ready_s"] for x in wave)
                starts.append(done-first)
                prompt_work+=sum(x["input_tokens"] for x in wave)
                decode_work+=sum(max(0,x["output_tokens"]-1) for x in wave)
                input_span+=(done if c["phase"]=="verdict" else delivered)-first
                decode_span+=max(0.,done-delivered)
            if starts and input_span>0:
                slot.setdefault("think_phases",[]).append(dict(
                    phase=c["phase"],width=width,input_tokens_per_s=prompt_work/input_span,
                    critique_tokens_per_s=decode_work/decode_span if decode_span>0 else 0.,
                    worst_wave_ms=1000*max(starts),source=str(path)))
    return profiles


def think_service(profiles,pair,w,demand):
    rows=profiles.get(pair,{}).get("think_phases",[])
    critique=[x for x in rows if x["phase"]=="critique" and x["critique_tokens_per_s"]>0]
    verdict=[x for x in rows if x["phase"]=="verdict"]
    if not critique or not verdict:
        return None
    # These two stages share a worker but have different native service curves.
    # The longest profiles are diagnostic for a service deadline, even though
    # a short wave is not a prediction of an end-to-end request deadline.
    crit=max((x for x in critique if x["worst_wave_ms"]<=.30*w.deadline*1000),
             key=lambda x:x["critique_tokens_per_s"],default=critique[0])
    end=max(verdict,key=lambda x:x["input_tokens_per_s"])
    parts=dict(critique_prefill=demand["v_input"]/crit["input_tokens_per_s"],
               critique_decode=demand["v_critique"]/crit["critique_tokens_per_s"],
               verdict=demand["v_verdict_input"]/end["input_tokens_per_s"])
    return dict(service_s=sum(parts.values()),parts=parts,selected=[crit,end],
                source="ISOLATED_NATIVE_CRITIQUE_AND_VERDICT_WAVES",
                limitation="Client-clock wave rates include runtime overhead. They are not kernel time.")


def add_score_profiles(profiles,scoring,ranked):
    """Keep scoring rates in candidates/s per Native worker, with explicit TP width."""
    def store(pair,path,cell):
        rec=profiles.setdefault(pair,{"isolated":[],"joint":[],"paths":[]})
        if str(path) not in rec["paths"]:
            rec["paths"].append(str(path))
        rec["isolated"].append(dict(role="v",source=str(path),**cell))

    for desc in scoring:
        pair,name=desc.split(":",1)
        p=Path(name)
        raw=json.loads(p.read_text())
        if raw.get("evidence_scope")!="ISOLATED_SCORING_MICROBENCHMARK":
            raise ValueError("Expected an isolated scoring profile.")
        for g in raw["groups"]:
            wall=g["clean_http_ms"]
            if not g["qualified"] or not wall["p50"] or wall["p50"]<=0.:
                continue
            rate=g["batch"]*1000./wall["p50"]
            store(pair,p,dict(bucket=g["bucket"],batch=g["batch"],tp=1,wall_ms=wall,
                       mean_input_tokens=g["mean_input_tokens"],waves=1,actual_success=1,
                       median_rate=rate,wall_rate_over_sum=rate,rate_kind="MATCHED_CLEAN_HTTP_P50"))
    for desc in ranked:
        pair,tp,name=desc.split(":",2)
        p=Path(name)
        raw=json.loads(p.read_text())
        samples=defaultdict(list)
        for r in raw["runs"]:
            if "profile" in r["label"].lower():
                continue
            for x in r["samples"]:
                if x["v_ready"]>x["v_submit"] and x["num_inputs"]==x["batch"]:
                    samples[x["bucket"],x["batch"]].append(x)
        for (bucket,batch),xs in samples.items():
            spans=sorted(x["v_ready"]-x["v_submit"] for x in xs)
            rate=batch/median(spans)
            store(pair,p,dict(bucket=bucket,batch=batch,tp=int(tp),waves=len(spans),
                      actual_success=len(spans),median_rate=rate,wall_rate_over_sum=len(spans)*batch/sum(spans),
                      wall_ms=dict(p50=1000*median(spans),p95=1000*spans[int(.95*(len(spans)-1))]),
                      mean_input_tokens=mean(t for x in xs for t in x["input_tokens"]),
                      rate_kind="NATIVE_TP_HOST_WAVE"))
    return profiles


def percentile(row, key, which):
    return row.get(key,{}).get(which)


def curve(profiles, pair, role, *, length, deadline, interactive=False, joint=False,joint_batch=8,tp=1):
    # M2 uses the M1 generator and M4/M5 use the M3 generator.
    shared={"m2":"m1","m4":"m3","m5":"m3"}
    source=shared.get(pair,pair) if role!="v" else pair
    data=profiles.get(source,{}).get("isolated",[])
    buckets=defaultdict(list)
    for cell in data:
        if (cell["role"]!=role or cell.get("tp",1)!=tp or (joint and cell["batch"]!=joint_batch) or
                cell["actual_success"]!=cell["waves"] or not cell["wall_rate_over_sum"]>0.):
            continue
        if interactive and role=="d":
            tpot,tbt=percentile(cell,"d_tpot_ms","p95"),percentile(cell,"d_tbt_ms","p99")
            if tpot is None or tbt is None or tpot>33. or tbt>34.:
                continue
        # As in the TriInfer-style baseline, the input budget is service-SLO
        # qualified. V has no streaming token SLO in this adaptation.
        limit=2500. if interactive and role=="p" else deadline*250.
        if cell["wall_ms"]["p95"]<=limit:
            group=cell["bucket"],round(cell["mean_input_tokens"]/64)*64
            buckets[group].append(cell)
    def candidate(rows):
        by_batch=defaultdict(list)
        for r in rows:
            by_batch[r["batch"]].append(r)
        scored=[dict(batch=b,mean_input_tokens=median(r["mean_input_tokens"] for r in reps),
                     median_rate=median(r["median_rate"] for r in reps)) for b,reps in by_batch.items()]
        return max(scored,key=lambda x:x["median_rate"])
    supports=sorted((candidate(v) for v in buckets.values()),
                    key=lambda x:x["mean_input_tokens"])
    if not supports:
        return None
    i=bisect_left([x["mean_input_tokens"] for x in supports],length)
    l,h=supports[max(0,i-1)],supports[min(i,len(supports)-1)]
    left,right=l["mean_input_tokens"],h["mean_input_tokens"]
    t=max(0.,min(1.,(length-left)/(right-left))) if right>left else 0.
    # Interpolate service time per work unit rather than an unbounded rate.
    unit_s=(1-t)/l["median_rate"]+t/h["median_rate"]
    return dict(rate=1/unit_s,source="BATCH_CONDITIONED_NATIVE_CONTROL",
                pair_reference=source,length=length,tp=tp,supported_range=[
                    supports[0]["mean_input_tokens"],supports[-1]["mean_input_tokens"]],
                local_support=[left,right],batch_support=[l["batch"],h["batch"]],
                outside_profile=not supports[0]["mean_input_tokens"]<=length<=supports[-1]["mean_input_tokens"],
                paths=profiles[source]["paths"])


def ray_multiplier(profiles,pair,roles,shares,context=None,batch=8):
    """Interpolate nearby measured offered-work directions, not GPU utilization."""
    data=profiles.get(pair,{}).get("joint",[])
    if pair=="m5" or not data:
        gen={"m2":"m1","m4":"m3","m5":"m3"}.get(pair)
        if "v" not in roles and gen:
            data=profiles.get(gen,{}).get("joint",[])
    grouped=defaultdict(list)
    for x in data:
        if set(x["shares"])==set(roles) and x.get("joint_batch",8)==batch:
            grouped[tuple(sorted(x["shares"].items())),x.get("shape_bucket","long")].append(x)
    if not grouped:
        return dict(factor=1.,source="SHARED_LINEAR_FALLBACK",support=[])
    points=[]
    for (coords,shape),values in grouped.items():
        q=dict(coords)
        good=[x["pressure"] for x in values if x["passes"]]
        tested=[x["pressure"] for x in values]
        low=max(good) if good else min(
            x["pressure"]*min(x["observed_completion_fraction"].values(),default=.5) for x in values)
        # A failed finite arm is not an upper bound on the physical capacity.
        distance=sum(abs(q[k]-shares[k]) for k in q)
        if context:
            differences=[abs((context[r]-x["context"][r])/max(64.,context[r],x["context"][r]))
                         for x in values for r in q if x.get("context",{}).get(r)]
            distance+=.35*median(differences) if differences else .35
        points.append((distance,max(.35,min(1.35,low)),q,shape,sorted(tested),sorted(good)))
    selected=sorted(points,key=lambda x:(x[0],x[1]))[:2]
    weights=[1/(.1+x[0]) for x in selected]
    return dict(factor=sum(x[1]*w for x,w in zip(selected,weights,strict=True))/sum(weights),
                source="JOINT_NATIVE_WAVE_CONTROL",
                support=[dict(distance=d,factor=value,shares=q,shape_bucket=shape,tested=t,passing=p)
                         for d,value,q,shape,t,p in selected])


def largest_joint_batch(profiles,pair):
    return max((x.get("joint_batch",8) for x in profiles.get(pair,{}).get("joint",[])),default=8)


def queue_ms(row, role):
    return row["native"].get(role,{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms")


def producer_cache_misses(native):
    """Use producer counters; a Decode-side KV lookup may be satisfied by NIXL."""
    return {r:x["query_miss_tokens"] for r,x in native.items()
            if r in ("p","agg") and x["query_miss_tokens"] is not None}


def pair_refs(rows):
    """Fallback rate observations and saturation-filtered verifier rates."""
    records=defaultdict(lambda:dict(v_rates=[],cache=[],loads=[],connector=[]))
    for r in rows:
        minimum=16 if r["settings"]["verifier"]=="think" else 32
        if not qualified(r) or r["count"]<minimum or r["settings"].get("algorithm")=="cot":
            continue
        w=from_measurement(r)
        ref=records[r["pair"]]
        counts=r.get("nixl",{}).get("d",{})
        transfer_count=counts.get("transfers",0.)
        if transfer_count and counts.get("transfer_wall",{}).get("mean_ms") is not None:
            calls=r["per_offered_work"]["p_calls"]*r["count"]
            if calls:
                ref["connector"].append(dict(
                    template=w.template,shape=[r["algorithm"],r["width"],r["verify_every"]],
                    transfers_per_generation_call=transfer_count/calls,
                    native_transfer_mean_ms=counts["transfer_wall"]["mean_ms"],
                    bytes_per_transfer=counts["bytes_transferred"]/transfer_count,
                    trace_key=r["trace_key"],path=r["path"]))
        uncached=producer_cache_misses(r.get("native_work",{}))
        logical=r["per_offered_work"]["p_input"]*r["count"]
        if logical and uncached:
            ratio=sum(uncached.values())/logical
            if .03<=ratio<=2.:
                ref["cache"].append(dict(layout=w.key,template=w.template,
                                         shape=[r["algorithm"],r["width"],r["verify_every"]],
                                         ratio=ratio,source=r["path"],trace_key=r["trace_key"],
                                         native_producer_roles=sorted(uncached)))
        windows=r["sustained"]["interior_windows"]
        if not windows:
            continue
        v_workers=len(r["observed_verifier_workers"])
        if not v_workers:
            continue
        carry=queue_ms(r,"v")
        pmean=r["per_verified_work"]["v_input"]["mean"]
        size=r["per_verified_work"]["v_candidates"]["mean"]
        if not size or pmean is None:
            continue
        v_critique=r["settings"]["verifier"]=="think"
        ratefield="v_completed_critique_tokens" if v_critique else "v_completed_candidates"
        rates=[x[ratefield]/max(1e-9,x["duration_s"])/v_workers for x in windows]
        pending=[min(x["v_outstanding_start"],x["v_outstanding_end"]) for x in windows]
        queued=(carry is not None and carry>=80. and sum(p>=v_workers for p in pending)>=2
                and r["sustained"]["label"] in ("STABLE_OBSERVED","UNSTABLE_OBSERVED"))
        ref["v_rates"].append(dict(template=w.template,layout=w.key,tp=w.v_tp,queue_ms=carry,
                                  queued_capacity_observation=queued,critique=v_critique,
                                  rate_per_worker=median(rates),input_tokens_per_candidate=pmean/size,
                                  realized_qps=r.get("realized_qps"),path=r["path"],
                                  sample_label=r["sustained"]["label"],trace_key=r["trace_key"]))
        if r["sustained"]["label"] in ("STABLE_OBSERVED","UNSTABLE_OBSERVED"):
            ref["loads"].append(dict(layout=w.key,shape=[r["algorithm"],r["width"],r["verify_every"]],
                                     search_contract=[r["algorithm"],r["width"],r["verify_every"],
                                                      r["settings"]["rounds"],r["settings"]["fanout"]],
                                     qps=r["qps"],window_state=r["sustained"]["label"],
                                     arrival=r.get("arrival_kind","poisson"),
                                     bon_share=r["settings"].get("bon_fraction") or 0.,
                                     valid_done_rate=sum(x["valid_done"] for x in windows)/
                                                     sum(x["duration_s"] for x in windows),
                                     window_valid_rates=[x["valid_done"]/x["duration_s"] for x in windows],
                                     path=r["path"],trace_key=r["trace_key"]))
    return dict(records)


def omit_trace(refs,pair,trace):
    """Training rows cannot condition their empirical capacity on their own outcome."""
    return {**refs,pair:{k:[x for x in rows if x.get("trace_key")!=trace]
                         for k,rows in refs.get(pair,{}).items()}}


def cache_ratio(refs,w,placement):
    rows=refs.get(w.pair,{}).get("cache",[])
    shape=[w.algorithm,w.width,w.interval]
    choices=[r for r in rows if r["layout"]==placement.key and r["shape"]==shape]
    choices=choices or [r for r in rows if r["template"]==placement.template and r["shape"]==shape]
    choices=choices or [r for r in rows if r["template"]==placement.template]
    if not choices:
        return dict(ratio=1.,basis="NO_MATCHED_COUNTER")
    return dict(ratio=median(x["ratio"] for x in choices),basis="PAST_NATIVE_PRODUCER_COUNTER_PROXY",
                samples=len(choices),limitation="Consumer-side KV lookups can include transferred work. The proxy is not FLOPs and does not charge D residual prefill.")


def native_v_rate(refs,w,placement,*,context,require_queue=True):
    found=[x for x in refs.get(w.pair,{}).get("v_rates",[]) if x["template"]==placement.template
           and x["tp"]==placement.v_tp and x["rate_per_worker"]>0
           and (x["queued_capacity_observation"] or not require_queue)]
    if not found:
        return None
    points=sorted(found,key=lambda x:abs(x["input_tokens_per_candidate"]-context))[:4]
    # Use a median of actual calibrated worker rates. A cohort with no V wait
    # is a lower-bound observation, not a capacity measurement.
    return dict(rate=median(p["rate_per_worker"] for p in points),
                source="QUEUE_SUPPORTED_NATIVE_RATE" if require_queue else "UNCHECKED_LOAD_RATE",
                paths=[x["path"] for x in points],source_capacity_labels=[x["sample_label"] for x in points],
                native_queue_ms=[x["queue_ms"] for x in points])


def matching_load(observations,w,placement):
    shape=[w.algorithm,w.width,w.interval]
    return [x for x in observations.get(w.pair,{}).get("loads",[])
            if x["layout"]==placement.key and x["shape"]==shape and
            x.get("arrival","poisson")==w.arrival and abs(x.get("bon_share",0.)-w.bon_share)<1e-9]


def interpolate_capacity(observations,w,placement):
    """A matched online bracket for diagnostics, not a process-independent constant."""
    points=matching_load(observations,w,placement)
    stable=[x["qps"] for x in points if x["window_state"]=="STABLE_OBSERVED"]
    unstable=[x["qps"] for x in points if x["window_state"]=="UNSTABLE_OBSERVED"]
    lo=max(stable,default=None)
    hi=min(unstable,default=None)
    inconsistent=lo is not None and hi is not None and hi<=lo
    return dict(lower_qps=lo,upper_qps=hi,inconsistent=inconsistent,
                sources=[x["path"] for x in points])


def observed_completion_floor(observations,w,placement,*,stable_local=False):
    """Use two sustained interior windows, not a one-window throughput spike."""
    candidates=[]
    for x in matching_load(observations,w,placement):
        if stable_local and (x["window_state"]!="STABLE_OBSERVED" or
                             max(x["qps"],w.qps)>1.30*min(x["qps"],w.qps)):
            continue
        v=sorted(x.get("window_valid_rates",[]))
        if len(v)>=3 and v[-2]>0:
            candidates.append((v[-2],x["path"]))
    if not candidates:
        return None
    rate,path=max(candidates)
    return dict(rate=rate,path=path,matched_calibrations=len(candidates),
                source=("LOCAL_STABLE_COMPLETION_RATE_WITNESS" if stable_local
                        else "OBSERVED_SUSTAINED_COMPLETION_RATE_LOWER_BOUND"),
                limitation="Observed interior throughput, not a maximum or an SLO capacity. "
                           "Matched pair, layout, search shape and traffic mix only.")


def sustained_rate_proxy(observations,w,placement):
    """Use prior saturated service only if all three rates are reasonably consistent."""
    found=[]
    for x in matching_load(observations,w,placement):
        if x["window_state"]!="UNSTABLE_OBSERVED":
            continue
        v=x.get("window_valid_rates",[])
        if len(v)<3 or min(v)<=0.:
            continue
        center=median(v)
        if (max(v)-min(v))/center>.25:
            continue
        found.append((center,x["path"],x["qps"]))
    if not found:
        return None
    rate=median(x[0] for x in found)
    # A faster, stable observed window contradicts this point estimate.
    support=observed_completion_floor(observations,w,placement)
    if support and support["rate"]>1.15*rate:
        return None
    return dict(rate=rate,paths=[x[1] for x in found],offered_qps=[x[2] for x in found],
                source="MATCHED_SATURATED_NATIVE_THROUGHPUT_PROXY",
                limitation="A finite overloaded trace gives an operating-point proxy, not a maximum or a deadline.")


def local_sustained_rate_proxy(observations,w,placement,*,max_qps_ratio=1.30):
    """Use nearby overload observations, without assuming a constant service rate."""
    points=matching_load(observations,w,placement)
    if any(x["window_state"]=="STABLE_OBSERVED" and x["qps"]>=w.qps for x in points):
        # The higher stable offered rate is only a witness. Do not replace
        # the phase estimate by an overloaded service rate below that point.
        return None
    groups=defaultdict(list)
    for x in points:
        vals=x.get("window_valid_rates",[])
        if (x["window_state"]!="UNSTABLE_OBSERVED" or len(vals)<3 or min(vals)<=0. or
                max(x["qps"]/w.qps,w.qps/x["qps"])>max_qps_ratio):
            continue
        center=median(vals)
        if (max(vals)-min(vals))/center<=.25:
            groups[x["qps"]].append((center,max(vals),x["path"]))
    if not groups:
        return None
    lower=max((x for x in groups if x<=w.qps),default=None)
    upper=min((x for x in groups if x>=w.qps),default=None)
    support=list(dict.fromkeys(x for x in (lower,upper) if x is not None))
    means=[median(x[0] for x in groups[q]) for q in support]
    if len(support)==2:
        t=(w.qps-support[0])/(support[1]-support[0])
        rate=(1-t)*means[0]+t*means[1]
    else:
        rate=means[0]
    optimistic=max(x[1] for q in support for x in groups[q])
    return dict(rate=rate,highest_observed_window_rate=optimistic,support_qps=support,
                paths=[x[2] for q in support for x in groups[q]],
                max_qps_ratio=max_qps_ratio,source="LOAD_LOCAL_SATURATED_NATIVE_RATE_PROXY",
                limitation="Nearby finite overloaded rates only. The window maximum is a sensitivity check, not a confidence bound.")


def transport(refs,w,placement,work_estimate):
    if not any("p" in r and "d" not in r for r in placement.slots):
        return dict(feature_ms=0.,source="NO_P_TO_D_DISAGGREGATION",paths=[])
    shape=[w.algorithm,w.width,w.interval]
    found=refs.get(w.pair,{}).get("connector",[])
    choices=[x for x in found if x["shape"]==shape and x["template"]==placement.template]
    choices=choices or [x for x in found if x["shape"]==shape] or found
    if not choices:
        return dict(feature_ms=work_estimate["p_calls"]+work_estimate["p_append"]/1024.,
                    source="STRUCTURAL_RPC_PROXY",paths=[])
    calls=work_estimate["p_calls"]
    return dict(feature_ms=calls*median(x["transfers_per_generation_call"]*
                                       x["native_transfer_mean_ms"] for x in choices),
                expected_bytes=calls*median(x["transfers_per_generation_call"]*
                                           x["bytes_per_transfer"] for x in choices),
                source="PAST_NATIVE_NIXL_TRANSFER_ACTIVITY",paths=[x["path"] for x in choices],
                limitation="The overlapping native transfer times are a feature, not exposed latency.")
