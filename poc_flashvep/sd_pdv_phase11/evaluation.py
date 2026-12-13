"""Score observed serving and keep screening separate from capacity."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from json import JSONDecodeError
from pathlib import Path
import re
from statistics import median

import numpy as np

from ..pd_prefill_acceleration_composability.benchmark import percentile, request_metrics
from ..sd_pdv_phase7.common import digest, fingerprint, origin, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.latency_predictor import SLO
from ..sd_pdv_phase7.test_contracts import scheduled
from ..sd_pdv_phase8.serving import load_stats, utilization, worker_queues
from ..sd_pdv_phase8.summary import document_ci


def primary(workload):
    return SLO(ttft_ms=5000 if workload in {"mix","shift","w1"} else 2000,
               tpot_ms=10.,burst_ms=100.)


def prefill_intervals(row):
    """Return exposed client intervals, not physical Prefill or KV costs."""
    times=(row.get("p_send"),row.get("p_ready"))
    received=row.get("token_times") or []
    if (row["status"]!="OK" or not received or any(v is None for v in times)
            or not row["scheduled"]<=times[0]<=times[1]<=received[0]):
        return (None,None)
    return ((times[1]-times[0])*1000,(received[0]-times[1])*1000)


def quantify(rows, contract):
    sample=[]
    for r in rows:
        done=r["status"]=="OK"
        a=request_metrics(r) if done else {}
        vals=[a.get("ttft_ms"),a.get("tpot_ms"),a.get("e2e_ms"),
              percentile(a.get("positive_delivery_gaps_ms",[]),.95)]
        cap=r["expected_output_tokens"]
        ok=(done and all(v is not None for v in vals)
            and vals[0]<=contract.ttft_ms and vals[1]<=contract.tpot_ms
            and vals[2]<=contract.e2e_slack_ms+cap*contract.e2e_per_cap_ms
            and vals[3]<=contract.burst_ms)
        sample.append(dict(document=r.get("document_group") or origin(r),passed=bool(ok),
            cap=cap,normal=done,values=vals,output=len(r["output_ids"]),
            prefill_intervals_ms=prefill_intervals(r)))
    return sample


def stability(data):
    s=load_stats(data)
    elapsed=s["arrival_window_s"]
    if elapsed<=0:
        return s|dict(stable=False,scheduled_steady_req_s=None)
    first=data["rows"][0]["scheduled"]
    lo,hi=first+.20*elapsed,first+.85*elapsed
    rate=sum(lo<r["scheduled"]<=hi for r in data["rows"])/(hi-lo)
    growth_limit=max(.10,.05*rate)
    all_ok=all(r["status"]=="OK" for r in data["rows"])
    okay=(all_ok and rate>0 and s["achieved_steady_req_s"]>=.93*rate
          and s["queue_growth_req_s"]<=growth_limit)
    return s|dict(stable=okay,scheduled_steady_req_s=rate,queue_growth_limit_req_s=growth_limit)


def speculate(rows):
    stats=[r["speculative_decoding"] for r in rows
           if r.get("speculative_decoding") and r["status"]=="OK"]
    draft=sum(x.get("num_draft_tokens",0) for x in stats)
    accepted=sum(x.get("num_accepted_draft_tokens",0) for x in stats)
    rounds=sum(x.get("num_spec_steps",0) for x in stats)
    output=sum(max(0,len(r["output_ids"])-1) for r in rows
               if r.get("speculative_decoding") and r["status"]=="OK")
    return dict(round_coverage=len(stats),rounds=rounds,proposed=draft,accepted=accepted,
                acceptance=accepted/draft if draft else None,
                post_first_output_per_round=output/rounds if rounds else None,
                rounds_per_post_first_output=rounds/output if output else None)


def tail_ci(sample, idx, draws=1000):
    """Resample source documents, keeping all requests of each draw together."""
    groups=defaultdict(list)
    for point in sample:
        value=point["values"][idx]
        if value is not None:
            groups[point["document"]].append(value)
    if len(groups)<4:
        return None
    values=list(groups.values())
    rng=np.random.default_rng(80518)
    draws_of_documents=rng.integers(0,len(values),size=(draws,len(values)))
    tails=[np.quantile(np.concatenate([values[i] for i in block]),.95)
           for block in draws_of_documents]
    return np.quantile(tails,[.025,.975]).tolist()


def memory_telemetry(path, rows):
    """Keep optional NVML telemetry separate from the serving receipt."""
    try:
        source=read(path)
    except FileNotFoundError:
        return {},"UNMEASURED"
    except (JSONDecodeError, OSError):
        # A live worker or an interrupted monitor can leave an incomplete
        # sidecar. Do not treat that sidecar as a failed serving cohort.
        return {},"HOLD_TELEMETRY_FILE"
    use=utilization(source,rows) or {}
    return use, "SAMPLED_NVML" if use else "NO_ALIGNED_SAMPLES"


def scores(file, arm=None, lock_hash=None, *, latency_ci=False):
    r=read(file)
    path=file.parents[1]
    receipt=read(path.with_suffix(".phase11.json"))
    plan=read(file.with_name("plan.json"))
    idx=int(file.name.split("_",1)[0])
    declared=receipt["args"][receipt["args"].index("--workloads")+1].split(",")[idx].split(":")
    workload=r.get("workload",declared[0])
    qps=r.get("qps",float(declared[1]))
    cfg=receipt["routing"]
    point=next((x for x in arm["points"] if x["workload"]==workload and x["qps"]==qps),None) if arm else None
    n=len(r.get("rows",[]))
    if arm and (receipt["args"]!=arm["args"] or receipt["banks"]!=arm["banks"]
                or cfg!=arm["routing"] or lock_hash!=receipt["lock_sha256"] or not point):
        raise ValueError(f"The held-out receipt does not match the lock: {file}")
    roles=plan["servers"]
    gpus=sorted({int(g) for s in roles for g in s.get("target_physical_gpus",[s["gpu"]])}
                      |{int(s["draft_physical_gpu"]) for s in roles if "draft_physical_gpu" in s})
    match=re.fullmatch(r"\d+p_(\d+)dv",r["layout"])
    ks=cfg["ks"] or ([r["k"]]*int(match[1]) if match else [r["k"]])
    config=fingerprint([r["method"],r["layout"],cfg["ks"],r["k"],cfg["policy"],cfg["fit_sha256"],gpus])
    base=dict(run=path.name,path=str(file),workload=workload,qps=qps,method=r["method"],
              layout=r["layout"],gpus=gpus,budget=len(gpus),policy=cfg["policy"],
              workers_k=ks,producer_k=r["k"],heterogeneous=len(set(ks))>1,
              deployment_hash=config,phase11_receipt_sha256=digest(path.with_suffix(".phase11.json")),
              source_sha256=digest(file),offered=n,bank_sha256=r["manifest_sha256"],bank_split=r.get("split"),
              arrival=r.get("arrival"),arrival_seed=r.get("arrival_seed"),
              prompt_order_sha256=fingerprint([x["prompt_sha256"] for x in r["rows"]]) if n else None,
              repeat=arm.get("repeat",1) if arm else 1,system=arm.get("system") if arm else None,
              protocol=arm.get("protocol") if arm else "DEVELOPMENT")
    if point and r.get("summary"):
        if n!=point["n"] or sorted(arm["gpus"])!=gpus:
            raise ValueError("The executed request count or GPU budget differs.")
        expect=scheduled(n,qps,point["arrival"],point["seed"])
        trace=r["rows"]
        actual=[x["scheduled"]-trace[0]["scheduled"] for x in trace]
        if any(abs(a-b)>2e-6 for a,b in zip(expect,actual,strict=True)):
            raise ValueError("The open-loop arrival trace differs.")
        if fingerprint([x["prompt_sha256"] for x in trace])!=point["prompt_order_sha256"]:
            raise ValueError("The ordered prompt hashes differ.")
    if not r.get("summary") or not n:
        return base|dict(evidence="HOLD_SERVING",actual_status=r["status"]),[],[],[]
    s=primary(workload)
    sample=quantify(r["rows"],s)
    conventional=quantify(r["rows"],SLO())
    passed=sum(x["passed"] for x in sample)
    base_stab=stability(r)
    seconds=r["summary"]["first_arrival_to_drain_s"]
    tp=base|base_stab|dict(
        evidence=("SUSTAINED_HELDOUT" if base_stab["arrival_window_s"]>=180 else "SCREENING_HELDOUT")
                  if arm else "DEVELOPMENT_SCREEN",
        completed=sum(x["normal"] for x in sample),attaining=passed,attainment=passed/n,
        primary_ttft_ms=s.ttft_ms,primary_tpot_ms=s.tpot_ms,primary_burst_ms=s.burst_ms,
        primary_feasible=base_stab["stable"] and passed/n>=s.minimum,
        conventional_attaining=sum(x["passed"] for x in conventional),
        conventional_attainment=sum(x["passed"] for x in conventional)/n,
        e2e_deadline_per_cap_ms=s.e2e_per_cap_ms,throughput_tok_s=r["summary"]["output_tok_s"],
        goodput=passed/seconds,goodput_per_gpu=passed/seconds/len(gpus),
        conventional_goodput=sum(x["passed"] for x in conventional)/seconds,
        goodput_ci95=[v*n/seconds for v in ci] if (ci:=document_ci(sample,lambda y:y["passed"])) else None,
        unique_documents=len({x["document"] for x in sample}),e2e_window_s=seconds,
        output_p50=percentile([x["output"] for x in sample if x["normal"]],.5),
        output_p95=percentile([x["output"] for x in sample if x["normal"]],.95))
    violations=Counter()
    for x in sample:
        if not x["normal"]:
            violations["completion"]+=1
            continue
        for key,value,limit in zip(("ttft","tpot","e2e","burst"),x["values"],
                (s.ttft_ms,s.tpot_ms,s.e2e_slack_ms+s.e2e_per_cap_ms*x["cap"],s.burst_ms),
                strict=True):
            if value is None or value>limit:
                violations[key]+=1
    tp["nonexclusive_primary_slo_failures"]=dict(violations)
    for key,idx in zip(("ttft","tpot","e2e","burst"),range(4),strict=True):
        vals=[x["values"][idx] for x in sample if x["values"][idx] is not None]
        tp[f"{key}_ms_mean"]=float(np.mean(vals)) if vals else None
        for lbl,cut in (("p50",.5),("p95",.95),("p99",.99)):
            tp[f"{key}_ms_{lbl}"]=percentile(vals,cut)
        if latency_ci:
            tp[f"{key}_ms_p95_ci95"]=tail_ci(sample,idx)
    for key,i in (("prefill_http",0),("prefill_ready_to_first",1)):
        vals=[x["prefill_intervals_ms"][i] for x in sample
              if x["prefill_intervals_ms"][i] is not None]
        tp[f"{key}_n"]=len(vals)
        tp[f"{key}_ms_mean"]=float(np.mean(vals)) if vals else None
        tp[f"{key}_ms_p95"]=percentile(vals,.95)
    tp.update(speculate(r["rows"]))
    detail=[]
    pools=defaultdict(list)
    for i,(x,y) in enumerate(zip(r["rows"],sample,strict=True)):
        rr = x.get("routing")
        if not rr:
            continue
        vals=y["values"]
        pools[rr["dv_gpu"],rr["dv_k"],rr["cls"]].append((x,y))
        detail.append(dict(run=path.name,workload=workload,qps=qps,request_ordinal=i,
            document_hash=fingerprint(y["document"]),p_target=x.get("p_target"),dv_target=x.get("emitter_target"),
            arrival_s=x["scheduled"]-r["zero"],decision_s=rr["epoch"]-r["zero"],route=rr,
            completed=y["normal"],slo_pass=y["passed"],ttft=vals[0],tpot=vals[1],e2e=vals[2],
            burst_p95=vals[3],committed=y["output"]))
    tp.update(routing_p95_us=percentile([x["route"]["decision_ns"]/1000 for x in detail],.95),
              routing_aggregate_disagreements=sum(x["route"]["spillover_from_aggregate"] for x in detail),
              feedback_updates=len(r.get("routing_feedback",[])))
    stage_queue,skipped=worker_queues(r)
    tp.update(prefill_queue_snapshots=stage_queue.get("p",{}).get("samples",0),
              prefill_queue_peak=stage_queue.get("p",{}).get("peak"),
              prefill_queue_slope_req_s=stage_queue.get("p",{}).get("slope_req_s"),
              dv_queue_snapshots=stage_queue.get("d",{}).get("samples",0),
              dv_queue_peak=stage_queue.get("d",{}).get("peak"),
              dv_queue_slope_req_s=stage_queue.get("d",{}).get("slope_req_s"),
              incomplete_queue_samples=skipped)
    use,mem_evidence=memory_telemetry(file.with_name("device_memory.json"),r["rows"])
    tp.update(memory_evidence=mem_evidence)
    roles_by_gpu={}
    for s in roles:
        for g in s.get("target_physical_gpus",[s["gpu"]]):
            roles_by_gpu[int(g)]=s["role"]
        if "draft_physical_gpu" in s:
            roles_by_gpu[int(s["draft_physical_gpu"])]="draft"
    worker=[]
    for (gpu,k,cls), xs in sorted(pools.items()):
        xx,yy=zip(*xs)
        worker.append(dict(run=path.name,workload=workload,qps=qps,role="d",gpu=gpu,k=k,cls=cls,
             assigned=len(xs),completed=sum(x["normal"] for x in yy),passing=sum(x["passed"] for x in yy),
             tokens=sum(x["output"] for x in yy),request_share=len(xs)/n,
             tpot_p95=percentile([x["values"][1] for x in yy if x["values"][1] is not None],.95),
             avg_active_before=float(np.mean([x["routing"]["active_before"] for x in xx])),
             observed_throughput_tok_s=sum(x["output"] for x in yy)/seconds,
             resource_scope="Native HTTP routing and sampled NVML. Not kernel-active time.",
             memory_evidence=mem_evidence,
             memory=use.get(str(gpu)) or use.get(gpu))|speculate(xx))
    for gpu,usage in sorted(use.items()):
        if int(gpu) not in {k[0] for k in pools}:
            role=roles_by_gpu.get(int(gpu),"unattributed")
            worker.append(dict(run=path.name,workload=workload,qps=qps,gpu=gpu,role=role,
                               resource_scope="Sampled NVML. Not kernel-active time.",
                               memory_evidence=mem_evidence,memory=usage))
    feed=[dict(run=path.name,workload=workload,qps=qps)|x for x in r.get("routing_feedback",[])]
    return tp, detail, worker, feed


def table_capacity(rows):
    rows=[r for r in rows if r.get("protocol") in {"A","B"}]
    families=defaultdict(list)
    for r in rows:
        families[(r["system"],r["method"],r["budget"],r["workload"],r["protocol"])].append(r)
    for (system,method,budget,workload,protocol), series in sorted(families.items()):
        cells=defaultdict(list)
        for r in series:
            if r["evidence"]=="SUSTAINED_HELDOUT":
                cells[r["qps"]].append(r)
        estimates={}
        for x,g in sorted(cells.items()):
            if len({r["run"] for r in g})!=len(g):
                raise ValueError("An independent start cannot be counted twice.")
            estimates[x]=dict(qps=x,starts=len(g),goodput=median(r["goodput"] for r in g),
                              feasible=all(r["primary_feasible"] for r in g))
        f=[r for r in estimates.values() if r["feasible"]]
        peak=max(f,key=lambda r:r["goodput"],default=None)
        top=max(f,key=lambda r:r["qps"],default=None)
        upper=min((x for x,r in estimates.items() if top and x>top["qps"]
                   and not r["feasible"]),default=None)
        yield dict(system=system,method=method,budget=budget,workload=workload,protocol=protocol,
                   maximum_measured_sustainable_qps=top["qps"] if top else None,
                   minimum_tested_infeasible_qps_above=upper,
                   peak_feasible_goodput=peak["goodput"] if peak else None,
                   peak_goodput_qps=peak["qps"] if peak else None,
                   eligible_points=len(f),sustained_points=len(cells),
                   starts_at_capacity=top["starts"] if top else 0,points=list(estimates.values()),
                   evidence="MEASURED_SUSTAINED" if top else
                         "NO_SUSTAINED_FEASIBLE_POINT" if cells else "UNMEASURED",
                   scope="Measured low/high bracket. No interpolation.")


def comparisons(rows, *, development=False):
    families=defaultdict(list)
    for r in rows:
        key=(r["method"],r["budget"],r["workload"],r["qps"],r["repeat"],r["protocol"])
        if development and r["evidence"]=="DEVELOPMENT_SCREEN" and r.get("heterogeneous"):
            key+=tuple(r["gpus"])+(-1,)+tuple(r["workers_k"])+(r["producer_k"],)
            role={"aggregate":"H8","hswa":"H9","rr":"H6","random":"H6_RANDOM","queue":"H7",
                  "feedback":"FEEDBACK"}.get(r["policy"],r["policy"])
            families[key].append(r|dict(system=role))
        elif not development and r["evidence"] in {"SUSTAINED_HELDOUT","SCREENING_HELDOUT"}:
            families[key].append(r)
    for key, arms in sorted(families.items()):
        ours=next((r for r in arms if r["system"]=="H9"),None)
        if not ours:
            continue
        r=read(Path(ours["path"]))
        y=quantify(r["rows"],primary(ours["workload"]))
        for other in arms:
            if other["system"]=="H9" or other["gpus"]!=ours["gpus"]:
                continue
            a=read(Path(other["path"]))
            if a["manifest_sha256"]!=r["manifest_sha256"] or len(a["rows"])!=len(r["rows"]):
                continue
            z1,z2=(b["rows"][0]["scheduled"] for b in (a,r))
            if any(u["prompt_sha256"]!=v["prompt_sha256"] or
                   u["expected_output_tokens"]!=v["expected_output_tokens"] or u["natural"]!=v["natural"]
                   or abs((u["scheduled"]-z1)-(v["scheduled"]-z2))>2e-6
                   for u,v in zip(a["rows"],r["rows"],strict=True)):
                continue
            x=quantify(a["rows"],primary(other["workload"]))
            n=len(x)
            paired=[dict(document=u["document"],delta=int(v["passed"])-int(u["passed"]),
                         goodput_difference=n*(int(v["passed"])/ours["e2e_window_s"]-
                                               int(u["passed"])/other["e2e_window_s"]))
                    for u,v in zip(x,y,strict=True)]
            agree=[(u,v) for u,v,xx,yy in zip(x,y,a["rows"],r["rows"],strict=True)
                   if u["normal"] and v["normal"] and xx["output_ids"]==yy["output_ids"]]
            routed=[(u["routing"]["dv_k"],v["routing"]["dv_k"])
                    for u,v in zip(a["rows"],r["rows"],strict=True)
                    if u.get("routing") and v.get("routing")]
            matched_delta=[dict(document=u["document"],delta_ms=v["values"][1]-u["values"][1])
                           for u,v in agree if v["values"][1] is not None and u["values"][1] is not None]
            g=lambda field: (ours[field]/other[field]-1) if ours.get(field) is not None and other.get(field) else None
            checks=[g(field) for field in ("ttft_ms_p95","e2e_ms_p95","throughput_tok_s")]
            yt=g("tpot_ms_p95")
            latency={}
            fields=[(m,"values",i) for i,m in enumerate(("ttft","tpot","e2e","burst"))]
            fields.extend((m,"prefill_intervals_ms",i) for i,m in
                          enumerate(("prefill_http","prefill_ready_to_first")))
            for metric,key_ms,idx in fields:
                seen=[dict(document=u["document"],delta_ms=v[key_ms][idx]-u[key_ms][idx])
                      for u,v in zip(x,y,strict=True)
                      if u[key_ms][idx] is not None and v[key_ms][idx] is not None]
                latency[f"paired_{metric}_count"]=len(seen)
                latency[f"paired_{metric}_mean_delta_ms"]=(
                    float(np.mean([d["delta_ms"] for d in seen])) if seen else None)
                latency[f"paired_{metric}_mean_delta_ci95_ms"]=document_ci(seen,lambda d:d["delta_ms"])
            yield dict(method=key[0],budget=key[1],workload=key[2],qps=key[3],repeat=key[4],protocol=key[5],
                       ours=ours["run"],other=other["system"],other_run=other["run"],
                       scope=ours["evidence"] if ours["evidence"]==other["evidence"] else "MIXED_DURATION",
                       goodput_gain=g("goodput"),tpot_reduction=-yt if yt is not None else None,
                       ours_feasible=ours["primary_feasible"],other_feasible=other["primary_feasible"],
                       guard_met=checks[0]<=.05 and checks[1]<=.05 and checks[2]>=-.05
                       if all(t is not None for t in checks) else None,
                       ttft_change=checks[0],e2e_change=checks[1],throughput_change=checks[2],
                       paired_attainment_difference=sum(t["delta"] for t in paired)/len(paired),
                       paired_attainment_ci95=document_ci(paired,lambda t:t["delta"]),
                       paired_goodput_difference_req_s=ours["goodput"]-other["goodput"],
                       paired_goodput_difference_ci95_req_s=document_ci(
                           paired,lambda t:t["goodput_difference"]),
                       exact_matched_completion_outputs=len(agree),
                       paired_routing_observations=len(routed),
                       paired_different_k_assignments=sum(i!=j for i,j in routed),
                       same_worker_k_vector=ours["workers_k"]==other["workers_k"],
                       same_producer_k=ours["producer_k"]==other["producer_k"],
                       matched_output_tpot_mean_delta_ms=float(np.mean([d["delta_ms"] for d in matched_delta]))
                                                       if matched_delta else None,
                       matched_output_tpot_delta_ci95_ms=document_ci(matched_delta,lambda d:d["delta_ms"]),
                       unique_documents=len({u["document"] for u in paired}),valid_pairs=len(paired))|latency


def headroom(dev):
    cells=defaultdict(list)
    for x in dev:
        if (x["evidence"]=="DEVELOPMENT_SCREEN" and x["tpot_ms_p95"] is not None and
                (x["layout"]=="pd" or re.fullmatch(r"\d+p_\d+dv",x["layout"]))):
            cells[(x["method"],x["budget"],x["workload"],x["qps"],x["prompt_order_sha256"],
                   x["offered"],x["arrival"],x["arrival_seed"],tuple(x["gpus"]))].append(x)
    for (m,b,w,q,_,n,arrival,seed,gpus), arms in sorted(cells.items()):
        hv=[z for z in arms if not z["heterogeneous"]]
        mx=[z for z in arms if z["heterogeneous"]]
        if not hv or not mx:
            continue
        rank=lambda z:(z["primary_feasible"],z["goodput"],-z["tpot_ms_p95"])
        a,h=max(hv,key=rank),max(mx,key=rank)
        yield dict(method=m,budget=b,gpus=gpus,workload=w,qps=q,requests=n,arrival=arrival,
                    arrival_seed=seed,best_homogeneous_run=a["run"],
                    best_heterogeneous_run=h["run"],homogeneous_feasible=a["primary_feasible"],
                    heterogeneous_feasible=h["primary_feasible"],homogeneous_goodput=a["goodput"],
                    heterogeneous_goodput=h["goodput"],
                    gain=(h["goodput"]/a["goodput"]-1) if a["goodput"] else None,
                    homogeneous_tpot=a["tpot_ms_p95"],heterogeneous_tpot=h["tpot_ms_p95"],
                    homogeneous_arms=len(hv),heterogeneous_arms=len(mx),
                    evidence="DEVELOPMENT_SCREEN_MEASURED_ORACLE_ONLY",
                    qualification_scope="Clean development screen; consult the exact-vector registry before promotion.")


def sensitivity(rows):
    for r in rows:
        if r["evidence"] not in {"SUSTAINED_HELDOUT","SCREENING_HELDOUT"}:
            continue
        data=read(Path(r["path"]))
        details=quantify(data["rows"],primary(r["workload"]))
        x=np.asarray([z["values"] for z in details],dtype=float)
        cap=np.asarray([z["cap"] for z in details],dtype=int)
        eligible=np.asarray([z["normal"] for z in details]) & (x[:,2]<=5000+33*cap)
        for t,p,b in product((1000,2000,5000),(5,10,15,20,33),(50,100,150)):
            n=int((eligible & (x[:,0]<=t) & (x[:,1]<=p) & (x[:,3]<=b)).sum())
            rate=n/len(details)
            yield dict(run=r["run"],workload=r["workload"],qps=r["qps"],system=r["system"],
                       method=r["method"],budget=r["budget"],repeat=r["repeat"],
                       ttft_ms=t,tpot_ms=p,burst_p95_ms=b,offered=len(details),passing=n,
                       attainment=rate,goodput=n/r["e2e_window_s"],stable=r["stable"],
                       feasible_85=r["stable"] and rate>=.85,feasible_90=r["stable"] and rate>=.90,
                       feasible_95=r["stable"] and rate>=.95,
                       serving_evidence=r["evidence"],evidence="OFFLINE_SLO_SENSITIVITY")


def oracle(rows):
    groups=defaultdict(list)
    for r in rows:
        if (r["evidence"] in {"SCREENING_HELDOUT","SUSTAINED_HELDOUT"} and
                (r["layout"]=="pd" or re.fullmatch(r"\d+p_\d+dv",r["layout"]))):
            s=(r["method"],tuple(r["gpus"]),r["workload"],r["qps"],r["repeat"],r["protocol"],
               r["prompt_order_sha256"],r["arrival_seed"])
            groups[s].append(r)
    for (_,_,_,_,_,_,_,_),arms in groups.items():
        feasible=[r for r in arms if r["primary_feasible"]]
        best=max(feasible,key=lambda r:(r["goodput"],-r["tpot_ms_p95"]),default=None)
        for r in arms:
            yield {k:r[k] for k in ("run","workload","qps","system","method","budget","repeat","goodput")}|dict(
                measured_candidates=len(arms),eligible_candidates=len(feasible),
                oracle_run=best["run"] if best else None,oracle_goodput=best["goodput"] if best else None,
                regret=1-r["goodput"]/best["goodput"] if best and r["primary_feasible"] else None,
                evidence="OFFLINE_MEASURED_SUBSET_ORACLE")


def analyze(raw,out,locks=()):
    data,details,usage,feed=[],[],[],[]
    dev_path=sorted((raw/"runs").glob("dev_*/*/0*_0.json"))
    for file in dev_path:
        x,a,b,c = scores(file)
        data.append(x)
        details.extend(a)
        usage.extend(b)
        feed.extend(c)
    main=[]
    for lock in locks:
        for name,arm in read(lock)["arms"].items():
            for i,point in enumerate(arm["points"]):
                path=raw/"runs"/name/arm["layout"]/f"{i:02d}_{point['workload']}_0.json"
                if not path.is_file():
                    main.append(dict(run=name,workload=point["workload"],qps=point["qps"],planned_n=point["n"],
                        layout=arm["layout"],system=arm["system"],method=arm["method"],budget=len(arm["gpus"]),
                        protocol=arm["protocol"],repeat=arm["repeat"],evidence="NOT_RUN_OR_NO_SERVING_RECEIPT"))
                    continue
                x,a,b,c=scores(path,arm,digest(lock),latency_ci=True)
                main.append(x)
                details.extend(a)
                usage.extend(b)
                feed.extend(c)
    out.mkdir()
    outputs=dict(main_qps_sweep=main,heldout_online_serving=main,development_online=data,
                 heterogeneous_headroom=list(headroom(data)),routing_decisions=details,
                 routing_feedback=feed,worker_utilization=usage,
                 sustainable_capacity=list(table_capacity(main)),
                 slo_sensitivity=list(sensitivity(main)),
                 oracle_results=list(oracle(main)),
                 method_ablation=list(comparisons(main)),
                 development_policy_comparison=list(comparisons(data,development=True)),
                 homogeneous_baseline_results=[r for r in data+main if r.get("heterogeneous") is False],
                 heterogeneous_aggregate_results=[r for r in data+main if r.get("policy")=="aggregate"],
                 tp_baseline_results=[r for r in main if (r.get("system") or "").startswith("TP")])
    for name,rows in outputs.items():
        csv_write(out/(name+".csv"), rows or [{"evidence":"UNMEASURED"}])
    write(out/"serving_receipt.json",dict(dev=len(data),heldout=len(main),
        sustained_count=sum(r["evidence"]=="SUSTAINED_HELDOUT" for r in main),
        locks={str(l):digest(l) for l in locks}))
    print("Serving cohorts:",len(data),"development;",len(main),"registered held-out",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--lock",type=Path,action="append",default=[])
    a=p.parse_args()
    analyze(a.raw,a.out,a.lock)


if __name__=="__main__":
    main()
