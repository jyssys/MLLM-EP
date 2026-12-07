"""Train, recommend, and emit native placement plans without reading test outcomes."""

import argparse
import csv
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
from time import perf_counter, time

from . import baselines, capacity, cost, demand
from .demand import Workload
from .placement import Placement, enumerate_placements, explain_memory, physical_assignment
from .plans import PAIRS, arm, suite


MODEL_NAMES = {
    "m":"models--Qwen--Qwen3-8B",
    "m14":"models--Qwen--Qwen3-14B",
    "p":"models--Qwen--Qwen2.5-Math-PRM-7B",
    "think":"models--launch--ThinkPRM-14B",
    "rm34":"models--tkitsers--Llemma-reward-model",
}
DEADLINES = {"m1":30,"m2":180,"m3":60,"m4":180,"m5":60}


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as f:
        json.dump(value,f,indent=1,ensure_ascii=False,allow_nan=False)


def compact(r):
    keys=("pair","dataset","gpus","scope","run_purpose","path","sha256","trace_key","layout","budget","gen_tp","verifier_tp",
          "qps","count","warm","settings","arrival_kind","counter_period","accuracy","native","final_ms",
          "duration_s","interactive","service_deadlines","startup_epoch")
    return {k:r[k] for k in keys if k in r}


def read_training(paths,*,matched_short_replay=False):
    rows={}
    for p in paths:
        data=json.loads(p.read_text())
        for r in data["runs"]:
            name=r["dataset"].lower()
            if matched_short_replay:
                if name!="cap_replay" or not r["experiment"].endswith("_replay"):
                    raise ValueError(f"Only registered short replay records are accepted: {r['path']}.")
            elif name=="cap_replay" or r["experiment"].endswith("_replay"):
                raise ValueError(f"A disjoint replay frame cannot enter capacity fit: {r['path']}.")
            if (name.startswith(("cap_extended_final", "cap_extended_confirm", "cap_math500_new",
                                 "aime26_hold", "aime25_new", "amc23_new", "science_hold", "code_hold"))
                    or ("final" in r["experiment"].split("_")
                                                    and not matched_short_replay)
                    or "heldout" in r["experiment"].split("_")):
                raise ValueError(f"Final evaluation row cannot enter fit: {r['path']}.")
            key=r["path"]
            if key in rows and rows[key]["sha256"]!=r["sha256"]:
                raise ValueError("A repeated calibration path changed its content.")
            rows[key]=r
    return list(rows.values())


def fit_bundle(rows,prof,environment,*,levels=cost.LEVELS,penalty=5.,deadlines=None,runtime_choices=None):
    final_deadlines={**DEADLINES,**(deadlines or {})}
    started=perf_counter()
    # Keep the bounded settings experiment separate from the controlled
    # capacity surface. Emitted tuned placements are evaluated separately.
    fixed=[r for r in rows if not {"tune","resident"}&set(r.get("experiment","").split("_"))]
    learning=cost.fit(fixed,prof,levels=levels,penalty=penalty,deadlines=final_deadlines)
    return dict(schema=1, cost=learning, hardware=environment, deadlines=final_deadlines,
                calibrated=[compact(x) for x in fixed if demand.qualified(x)],
                runtime_choices=runtime_choices or {},
                fit_wall_s=perf_counter()-started, fitted_epoch=time(),
                scope="CALIBRATED_MODEL_NOT_ONLINE_EVIDENCE")


def limits(bundle,work):
    calib=bundle["hardware"]
    pp=PAIRS[work.pair]
    weights=calib["models"]
    # The hardware receipt independently records memory capacity and UUID.
    lines=list(csv.reader(calib["gpu"]["output"].splitlines()))
    sizes=[int(r[3].strip().split()[0])*2**20 for r in lines if r and r[0].strip().isdigit()]
    if not sizes:
        raise ValueError("The environment receipt lacks GPU memory capacity.")
    if len(set(sizes))!=1:
        raise ValueError("This optimizer requires equally sized GPUs.")
    return dict(gpu_bytes=sizes[0],
                gen_weight_bytes=weights[MODEL_NAMES[pp.generator]]["weights_bytes"],
                verifier_weight_bytes=weights[MODEL_NAMES[pp.verifier]]["weights_bytes"],
                gen_kv_bytes=pp.g_kv*2**30,verifier_kv_bytes=pp.v_kv*2**30)


def bin_key(record):
    return (not record["feasible"],-record["goodput"],record["p95_ms"],record["key"])


def group_rank(rows):
    """Use lower latency if qualified predicted goodput is within two percent."""
    feasible=[r for r in rows if r["feasible"]]
    infeasible=sorted((r for r in rows if not r["feasible"]),key=bin_key)
    if not feasible:
        return infeasible
    best=max(r["goodput"] for r in feasible)
    ties=sorted((r for r in feasible if r["goodput"]>=.98*best),key=lambda r:(r["p95_ms"],r["key"]))
    tail=sorted((r for r in feasible if r["goodput"]<.98*best),key=bin_key)
    return ties+tail+infeasible


def replay_rank(rows,work,placements,*,guarded=()):
    measured=baselines.empirical(rows,work,placements,short_replay=True,exact_stage=True)
    support=[]
    for p in placements:
        if p.key not in measured:
            continue
        observed=measured[p.key]
        support.append(dict(key=p.key,template=p.template,**observed,feasible=p.key not in guarded
                            and observed["pass_rate"]>=.9 and (work.slo!="interactive"
                            or observed["decode_pass_rate"]>=.95)))
    return group_rank(support)


def triinfer_control(bundle,work,candidates,micro, *, stage_replay=None,replay_budget=5):
    # Use batch curves and the same learned search demand. The difference is
    # the proportional per-template allocation and short calibration replay.
    per_role=[]
    for p in candidates:
        f=cost.capacity_features(work,p,bundle["cost"]["demand"],micro,bundle["cost"]["native_refs"],3)
        if "role_s_per_request" in f:
            per_role.append(f["role_s_per_request"])
    if not per_role:
        return dict(choice=None,shortlist=[],phase_service=None)
    service={k:median(x[k] for x in per_role) for k in "pdv"}
    partitions=baselines.proportional(work,candidates,service)
    # Order the candidate templates by the isolated-phase bottleneck.
    # Allocate within each one using phase demand. We do not use joint
    # capacity, feedback, or a final test row to promote a replay arm.
    chosen=sorted((v["placement"] for v in partitions.values()),
                  key=lambda p:(max(service[r]/max(1,n) for r,n in p.worker_counts().items()),p.key))
    # Stage replay must precede any final evaluation, use separate prompts,
    # and have a matched native configuration if supplied.
    shortlist=chosen[:replay_budget]
    ranked=replay_rank(stage_replay,work,shortlist) if stage_replay is not None else []
    replay_used=len(ranked)
    if ranked:
        replay_kind="MATCHED_DISJOINT_SHORT_ONLINE_REPLAY"
    else:
        obtained=baselines.empirical(bundle["calibrated"],work,shortlist,short_replay=True)
        ranked=group_rank([dict(key=p.key,template=p.template,**obtained[p.key],
                               feasible=obtained[p.key]["pass_rate"]>=.9 and (
                               work.slo!="interactive" or obtained[p.key]["decode_pass_rate"]>=.95))
                           for p in shortlist if p.key in obtained])
        replay_kind=("HISTORICAL_FALLBACK_NO_QUALIFIED_MATCHED_REPLAY" if stage_replay is not None
                     else "HISTORICAL_SHORT_CALIBRATION_ONLY")
    return dict(choice=ranked[0]["key"] if ranked and ranked[0]["feasible"] else None,
                emergency=ranked[0]["key"] if ranked else None,
                shortlist=[p.key for p in shortlist],independent_ranking=[p.key for p in chosen],
                replay_budget=replay_budget,replay_used=replay_used,replay_kind=replay_kind,
                profiled_template_partitions={
                    k:dict(v,placement=v["placement"].key) for k,v in partitions.items()},
                phase_service=service, replays=ranked,
                evidence="TRIINFER_STYLE_ADAPTATION_NOT_ORIGINAL_REPRODUCTION")


def choose(bundle,w,gpus,*,levels=None,candidate_keys=None,tp_pairs=((1,1),),top_k=3,
           replay_rows=None,prune_risk=True):
    start=perf_counter()
    if tuple(gpus)!=tuple(sorted(set(gpus))) or len(gpus)!=w.budget or not set(gpus)<=set(range(8)):
        raise ValueError("Supply the exact sorted set of authorized H100 GPU IDs.")
    if w.pair not in bundle["cost"]["demand"]:
        raise ValueError(f"No calibration for {w.pair}.")
    if top_k not in (1,3,5):
        raise ValueError("Replay budget must be top-1, top-3, or top-5.")
    ordered=list(enumerate_placements(w.budget,tp_pairs))
    scope=[x for x in ordered if candidate_keys is None or x.key in candidate_keys]
    if candidate_keys is not None and set(candidate_keys)!={x.key for x in scope}:
        missing=set(candidate_keys)-{x.key for x in scope}
        raise ValueError(f"Unknown candidate IDs: {sorted(missing)}")
    mappings, compatible, pruned = {}, [], {}
    memory=limits(bundle,w)
    tuned=bundle.get("runtime_choices",{}).get(w.pair,{}).get(str(w.budget),{})
    for c in scope:
        config=tuned.get(c.key) if w.configuration=="best_tuned" else None
        flags=list(config["worker"] if config else PAIRS[w.pair].worker_args())
        if w.pair=="m5" and c.template=="T0" and c.gen_tp==c.v_tp==2:
            flags[flags.index("--gen-kv")+1]="6"
            flags[flags.index("--v-kv")+1]="2"
        mem=explain_memory(c,**{**memory,"gen_kv_bytes":int(flags[flags.index("--gen-kv")+1])*2**30,
                                                  "verifier_kv_bytes":int(flags[flags.index("--v-kv")+1])*2**30})
        if mem["status"] in ("MEMORY_INFEASIBLE","TP_GROUP_INFEASIBLE"):
            pruned[c.key]=mem
            continue
        compatible.append(c)
        mappings[c.key]=dict(template=c.template,assignment=physical_assignment(c,gpus),
                             memory=mem,native_worker_args=flags,
                             configuration_profile=(config["profile"] if config else "controlled"),
                             config_tuning_support=config and config["matched_traces"],
                             gen_tp=c.gen_tp,v_tp=c.v_tp)
    empirical=baselines.empirical(bundle["calibrated"],w,compatible)
    score_rows=[]
    for p in compatible:
        if p.key not in empirical:
            continue
        out=empirical[p.key]
        score_rows.append(dict(out,key=p.key,feasible=out["pass_rate"]>=.9 and (
            w.slo!="interactive" or out["decode_pass_rate"]>=.95)))
    known={}
    for row in group_rank(score_rows):
        known[row["key"]]=row
    empirical_warnings={}
    for p in compatible:
        if p.key in known and known[p.key]["feasible"]:
            val=cost.empirical_capacity_guard(bundle["cost"]["native_refs"],w,p)
            if val:
                empirical_warnings[p.key]=val
    vetoed={k for k,x in empirical_warnings.items() if x["warn"]}
    empirical_remaining=[k for k in known if k not in vetoed]
    learned={}
    replayed={}
    for level in levels if levels is not None else sorted(map(int,bundle["cost"]["models"])):
        estimates=[]
        for p in compatible:
            entry=cost.estimate(bundle["cost"],w,p,level)
            if entry["estimate_available"]:
                # Hard risk exclusion needs both an earlier unstable long
                # observation and an out-of-deadline model forecast.
                bracket=entry["calibration_bracket"]
                high=bracket["upper_qps"]
                strong=(prune_risk and level>=6 and high is not None and not bracket["inconsistent"]
                        and len(set(bracket["sources"]))>=2 and w.qps>=1.10*high and
                        entry["pass_rate"]<.75 and entry["p95_ms"]>1000*w.deadline)
                if strong:
                    entry.update(model_pruned=True,reason="CALIBRATED_LONG_QUEUE_AND_SLO_RISK")
                else:
                    entry["model_pruned"]=False
            elif p.key in known:
                prior=known[p.key]
                entry.update(prior,estimate_available=True,model_pruned=False,
                             evidence="EMPIRICAL_FALLBACK_NO_PHASE_CAPACITY")
            estimates.append(entry)
        ranked=group_rank([r for r in estimates if r["estimate_available"] and not r["model_pruned"]])
        learned[str(level)]=dict(
            choice=ranked[0]["key"] if ranked and ranked[0]["feasible"] else None,
            emergency=ranked[0]["key"] if ranked else None,shortlist=[x["key"] for x in ranked[:top_k]],
            ranking=[x["key"] for x in ranked],
            model_pruned=[x["key"] for x in estimates if x.get("model_pruned")],predictions=estimates)
        if replay_rows is not None:
            estimate=learned[str(level)]
            shortlist=estimate["shortlist"]
            by_id={p.key:p for p in compatible}
            stage=replay_rank(replay_rows,w,[by_id[k] for k in shortlist],
                              guarded={x["key"] for x in estimates if x.get("guarded_capacity_warning")})
            replayed[str(level)]=dict(
                choice=(stage[0]["key"] if stage[0]["feasible"] else None) if stage else estimate["choice"],
                emergency=stage[0]["key"] if stage else estimate["emergency"],
                ranking=[x["key"] for x in stage] if stage else shortlist,shortlist=shortlist,
                replay_used=len(stage),replay_budget=top_k,replays=stage,
                replay_kind="MATCHED_DISJOINT_SHORT_ONLINE_REPLAY" if stage
                else "MODEL_FALLBACK_NO_QUALIFIED_MATCHED_REPLAY")
    tri=triinfer_control(bundle,w,compatible,bundle["cost"]["profile"],stage_replay=replay_rows,
                         replay_budget=top_k)
    fixed=baselines.fixed_layouts(bundle["calibrated"],w,compatible)
    full=[p for p in compatible if p.template=="T4"]
    eq=min(full or compatible,key=lambda p:(sum((p.worker_counts()[r]-w.budget/3)**2
                                               for r in "pdv"),p.key),default=None)
    service=tri.get("phase_service")
    proportional=None
    if service:
        capable=[p for p in compatible if all(p.worker_counts()[r] for r in "pdv")]
        if capable:
            proportional=min(capable,key=lambda p:(max(service[r]/p.worker_counts()[r] for r in "pdv"),p.key)).key
    return dict(scope="PREDICTED_DEPLOYMENT_PLAN",workload=asdict(w),physical_gpus=list(gpus),
                counts=dict(enumerated=len(ordered),retained_protocol=len(scope),
                            structural_pruned=len(pruned),memory_possible=len(compatible)),
                compatible=mappings,structurally_pruned=pruned,methods=learned,replayed_methods=replayed,
                baselines={**fixed,"B4_Equal":{"key":eq.key if eq else None},
                           "B5_Proportional":{"key":proportional},"B6_TriInferStyle":tri,
                           "B7_Empirical":{"key":next((k for k,v in known.items() if v["feasible"]),None),
                                           "ranking":list(known),"calibration":known},
                           "P_EmpiricalCapacityGuard":{
                               "key":next((k for k in empirical_remaining if known[k]["feasible"]),None),
                               "ranking":empirical_remaining,"model_pruned":sorted(vetoed),
                               "risk_evidence":empirical_warnings,"basis":"B7 empirical order, no extra replays"}},
                decision_wall_ms=(perf_counter()-start)*1000.)


def deployment(decision,keys,*,manifest,port,arrival_seed,warm_manifest="cap_warm",warm=32,
               warm_open_loop=False):
    """Emit real native serving arms for the same offered test trace."""
    data=decision["workload"]
    w=Workload(**data)
    placements={k:decision["compatible"][k] for k in keys}
    if not placements:
        raise ValueError("No launchable candidate.")
    settings,layouts={},{}
    tp=(w.pair=="m4" or any(v["gen_tp"]!=1 or v["v_tp"]!=1 for v in placements.values()))
    for k,value in placements.items():
        safe=k.replace("/","_").replace(":","_")
        layouts[safe]=",".join(value["assignment"]["slot_roles"])
        flags=list(value["native_worker_args"])
        if tp:
            flags+=["--gen-tp",str(value["gen_tp"]),"--v-tp",str(value["v_tp"])]
            if w.pair=="m4":
                # Native starts the producer first. Leave its weights and all
                # explicit KV allocations unchanged on the H100.
                flags+=["--v-utilization","0.47"]
            if w.pair=="m5" and value["v_tp"]>1:
                util="0.60" if value["template"]=="T0" and value["gen_tp"]==2 else "0.55"
                flags+=["--v-utilization",util]
        settings[safe]=flags
    extras=["--rounds",str(w.rounds),"--fanout",str(w.fanout)]
    if w.arrival in ("bursty","constant"):
        extras+=["--arrival-kind",w.arrival]
    if w.bon_share:
        extras+=["--bon-fraction",str(w.bon_share)]
    if warm_open_loop:
        extras+=["--warm-open-loop"]
    native_arm=arm("matched_online",w.pair,algorithm=w.algorithm,width=w.width,verify_every=w.interval,
                   qps=w.qps,count=w.offered,manifest=manifest,warm_manifest=warm_manifest,
                   warm=warm,arrival_seed=arrival_seed,extra=extras)
    return dict(tp_launcher=tp,cases=suite(w.pair,layouts,[native_arm],port=port,settings=settings))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="mode",required=True)
    f=subs.add_parser("fit")
    for name in ("out","environment"):
        f.add_argument("--"+name,type=Path,required=True)
    f.add_argument("--runs",type=Path,action="append",required=True)
    f.add_argument("--probe",type=Path,action="append",required=True)
    f.add_argument("--think-probe",action="append",default=[],metavar="PAIR:PATH")
    f.add_argument("--score-profile",action="append",default=[],metavar="PAIR:PATH")
    f.add_argument("--tp-profile",action="append",default=[],metavar="PAIR:TP:PATH")
    f.add_argument("--penalty",type=float,default=5.)
    f.add_argument("--tuning",type=Path)
    s=subs.add_parser("select")
    for name in ("bundle","workload","out"):
        s.add_argument("--"+name,type=Path,required=True)
    s.add_argument("--gpus",required=True)
    s.add_argument("--level",type=int,action="append")
    s.add_argument("--candidate",action="append")
    s.add_argument("--top-k",type=int,choices=(1,3,5),default=3)
    s.add_argument("--verifier-tp",type=int,action="append")
    s.add_argument("--generator-tp",type=int,action="append")
    s.add_argument("--replay",type=Path,action="append")
    d=subs.add_parser("deployment")
    for name in ("decision","out"):
        d.add_argument("--"+name,type=Path,required=True)
    d.add_argument("--candidate",action="append",required=True)
    d.add_argument("--manifest",required=True)
    d.add_argument("--arrival-seed",type=int,required=True)
    d.add_argument("--port",type=int,required=True)
    d.add_argument("--warm-open-loop",action="store_true")
    a=p.parse_args()
    if a.mode=="fit":
        profile=capacity.add_think_profiles(capacity.read_probes(a.probe),a.think_probe)
        capacity.add_score_profiles(profile,a.score_profile,a.tp_profile)
        data=fit_bundle(read_training(a.runs),profile,
                        json.loads(a.environment.read_text()),penalty=a.penalty,
                        runtime_choices=json.loads(a.tuning.read_text()) if a.tuning else None)
        data["input_fingerprints"]={str(path):sha(path) for path in [
            *a.runs,*a.probe,a.environment,*([a.tuning] if a.tuning else []),
            *(Path(s.split(":",1)[1]) for s in [*a.think_probe,*a.score_profile]),
            *(Path(s.split(":",2)[2]) for s in a.tp_profile)]}
        save(a.out,data)
        print(f"Fitted {len(data['calibrated'])} calibration records in {data['fit_wall_s']:.3f}s.")
    elif a.mode=="select":
        tp_pairs=tuple((g,q) for g in sorted({1,*(a.generator_tp or [])})
                       for q in sorted({1,*(a.verifier_tp or [])}))
        result=choose(json.loads(a.bundle.read_text()),Workload(**json.loads(a.workload.read_text())),
                      tuple(map(int,a.gpus.split(","))),levels=a.level,candidate_keys=a.candidate,
                      tp_pairs=tp_pairs,top_k=a.top_k,
                      replay_rows=read_training(a.replay,matched_short_replay=True) if a.replay else None)
        save(a.out,result)
        print(json.dumps(dict(counts=result["counts"],choices={
            arm:value["choice"] for arm,value in result["methods"].items()})))
    else:
        result=deployment(json.loads(a.decision.read_text()),a.candidate,manifest=a.manifest,
                          port=a.port,arrival_seed=a.arrival_seed,warm_open_loop=a.warm_open_loop)
        save(a.out,result["cases"])
        print(json.dumps({"tp_launcher":result["tp_launcher"],"cases":len(result["cases"])}))


if __name__=="__main__":
    main()
