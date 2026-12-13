"""Separate external reproduction, correctness, and common-platform serving."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3

from ..pd_prefill_acceleration_composability.benchmark import request_metrics
from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase7.history_dataset import percentile, validate_profile
from ..sd_pdv_phase8.accounting import same_logical_request
from ..sd_pdv_phase8.serving import summarize
from .records import PRIMARY
from .tp_activity import compare as compare_physical, physical as tp_physical_capture


PINS = {
    "MineDraft": ("MineDraft","272c8556797495fe9c9f6a3008337bcd5cc2d031"),
    "StarSD": ("StarSD","3a661436ca123c273d983e2963e70b9c3dabc837"),
    "SwiftSpec": ("SwiftSpec","d1697270050fb184d0b270f83592d30523ae64a0"),
    "SPECTRE": ("SPECTRE","1a8520879c53462b7ac1861d3aad7de4bf5860d4"),
}


def replay_records(raw):
    for path in sorted((raw/"plans").glob("*.results.jsonl")):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            yield r|{"scope":path.name.removesuffix(".results.jsonl")}


def discover_failure(d):
    pattern=r"OutOfMemoryError|ModuleNotFoundError|ImportError|RuntimeError|AssertionError|TypeError|ValueError"
    found=[]
    for p in sorted(d.glob("*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if re.search(pattern,line):
                found.append(line.strip()[:300])
    return found[-4:]


def full_pair(a,b,index,output="output_ids"):
    left={index(x):x for x in a}
    right={index(x):x for x in b}
    if len(left)!=len(a) or len(right)!=len(b) or left.keys()!=right.keys():
        return dict(matched_requests=len(left.keys()&right.keys()),exact=0,status="HOLD_TRACE_MATCH")
    comparisons=[(left[k].get(output),right[k].get(output)) for k in left
                 if left[k].get("status","OK")=="OK" and right[k].get("status","OK")=="OK"
                 and left[k].get(output) and right[k].get(output)]
    n=sum(x==y for x,y in comparisons)
    prefixes=[next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
              for x,y in comparisons if x!=y]
    return dict(matched_requests=len(left),exact=n,normal_output_pairs=len(comparisons),
                first_token_divergences=prefixes.count(0),
                median_common_prefix_tokens_for_mismatches=percentile(prefixes,.5),
                status="OFFICIAL_CORRECTNESS_QUALIFIED" if len(left) and n==len(left) else "HOLD_CORRECTNESS")


def span_union(intervals):
    lo=hi=None
    busy=0
    for x,y in sorted(intervals):
        if hi is None or x>hi:
            if hi is not None:
                busy+=hi-lo
            lo,hi=x,y
        elif y>hi:
            hi=y
    return busy+((hi-lo) if hi is not None else 0)


def nsys_activity(path):
    # Restrict the denominator to the annotated steady window.
    with sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        try:
            marks=list(db.execute(
                "SELECT n.start, n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id "
                "WHERE COALESCE(n.text,s.value)='phase10-window' AND n.end>n.start"))
            if len(marks)!=1:
                return None
            lo,hi=marks[0]
            cur=db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end>? AND start<?",
                           (lo,hi))
            kernels=[(max(lo,x),min(hi,y)) for x,y in cur if x is not None and y is not None]
        except sqlite3.Error:
            return None
    return dict(window_s=(hi-lo)/1e9, kernel_records=len(kernels), kernel_active=span_union(kernels)/(hi-lo))


def star_profile(raw):
    names=("official_star_vicuna_same_ar_clean_a","official_star_vicuna_same_ar_profile",
           "official_star_vicuna_same_ar_clean_b")
    locations=[raw/"runs"/x for x in names]
    if not all((p/"reference_result.json").is_file() for p in locations):
        return []
    clean,probe,repeat=[read(p/"reference_result.json") for p in locations]
    dt=lambda a,b:abs(a/b-1)
    drift=dt(repeat["e2e_p95_ms"],clean["e2e_p95_ms"])
    overhead=max(dt(probe["e2e_p95_ms"],x["e2e_p95_ms"]) for x in (clean,repeat))
    output=True
    for target in ("target0","target1"):
        u,v,w=[read(p/f"{target}.serving.json") for p in locations]
        output &= all(full_pair(u,t,lambda row:row["index"])["status"]=="OFFICIAL_CORRECTNESS_QUALIFIED"
                      for t in (v,w))
    same_ar=all(x.get("ar_contract")=="same-target" and x["ar_exact"]==x["ar_checked"]>0
                for x in (clean,probe,repeat))
    data=[]
    for path in sorted(locations[1].glob("*.sqlite")):
        stat=nsys_activity(path)
        if stat:
            window_coverage=stat["window_s"]/26
            data.append(stat|dict(process=path.stem,clean_drift=drift,profile_change=overhead,
                repeats_exact=output,ar_exact_all_starts=same_ar,window_coverage=window_coverage,
                source=str(path),evidence="QUALIFIED_PHYSICAL_REFERENCE"
                if drift<=.05 and overhead<=.05 and output and same_ar and
                   window_coverage>=.98 else "DIAGNOSTIC"))
    return data


def mine_common_slo(data):
    rows=data["rows"]
    normal=[r for r in rows if r["status"]=="OK"]
    passed=0
    for r in normal:
        m=request_metrics(r)
        gaps=sorted(m["positive_delivery_gaps_ms"])
        if not gaps or m["tpot_ms"] is None:
            continue
        q=(len(gaps)-1)*.95
        tail=gaps[int(q)]+(q%1)*(gaps[min(int(q)+1,len(gaps)-1)]-gaps[int(q)])
        passed+=int(m["ttft_ms"]<=5000 and m["tpot_ms"]<=33 and tail<=150 and
                    m["e2e_ms"]<=5000+33*r["expected_output_tokens"])
    span=data["summary"]["first_arrival_to_drain_s"] if data.get("summary") else None
    return dict(phase_x_reference_slo_count=passed if rows else None,
                phase_x_reference_slo_goodput=passed/span if span else None)


def external(raw):
    summaries,online=[],[]
    records={r["name"]:r for r in replay_records(raw)}
    mine_ar=[r for r in (raw/"runs").glob("*mine*ar*")]
    spectre_ar=[r for r in (raw/"runs").glob("*spectre*ar*")]
    for name, record in records.items():
        if not name.startswith("official_"):
            continue
        d=raw/"runs"/name
        family=next((x for mode,x in (("mine","MineDraft"),("star","StarSD"),("swift","SwiftSpec"),
                    ("spectre","SPECTRE")) if name.startswith("official_"+mode)),None)
        if not family:
            continue
        status="NOT_RUN" if "exit_status" not in record else "HOLD_ENVIRONMENT"
        common=dict(run=name,system=family,scope=record["scope"],raw=str(d),
                    seq_mode="OFFICIAL_RUNTIME_REFERENCE",same_platform=False)
        if (d/"reference_result.json").is_file():
            file=d/"reference_result.json"
            y=read(file)
            common["artifact_sha256"]=digest(file)
            status=y.get("status","REFERENCE_ONLY")
            if family=="StarSD":
                gate=(y.get("ar_exact")==y.get("ar_checked",0)>0 and y.get("ar_contract")=="same-target")
                common.update({k:y.get(k) for k in ("ar_exact","ar_checked","ar_contract","profile_window",
                                                     "offered","completed","actual_gpus")})
                common["correctness_status"]="OFFICIAL_CORRECTNESS_QUALIFIED" if gate else "HOLD_CORRECTNESS"
                status="OFFICIAL_CORRECTNESS_QUALIFIED" if gate else "REFERENCE_ONLY"
                online.append(common|y|dict(evidence=status))
            elif family=="SPECTRE":
                status="REFERENCE_ONLY"
                ref=max((read(x/"reference_result.json") for x in spectre_ar
                          if (x/"reference_result.json").is_file()),default=None,
                        key=lambda r:len(r.get("rows",[])))
                if y["role"]=="spectre" and ref:
                    pairs=full_pair(ref["rows"],y["rows"],lambda r:(r["id"],r["source"]))
                    common.update(pairs)
                    common["per_service_parity"]={
                        s:full_pair([r for r in ref["rows"] if r["service"]==s],
                                    [r for r in y["rows"] if r["service"]==s],lambda r:(r["id"],r["source"]))
                        for s in ("main","secondary")}
                    status=pairs["status"]
                    if not y["services"]["main"].get("verify_steps",0):
                        status="REFERENCE_ONLY" if y["rows"] else "HOLD_ENVIRONMENT"
                    common["verification_observed"]=bool(y["services"]["main"].get("verify_steps",0))
                online.extend(common|r|dict(evidence=status,service=service,role=y["role"],budget=len(y["gpus"]))
                              |{"target_overlap_scheduler":y.get("settings",{}).get("target_overlap_scheduler")}
                              for service,r in y["services"].items())
                if y["rows"]:
                    rows=y["rows"]
                    n=len(y["gpus"])
                    span=max(r["done"] for r in rows)-y["zero"]
                    complete=[r for r in rows if r["status"]=="OK"]
                    tokens=sum(len(r["output_ids"]) for r in complete)
                    passed=sum(r["slo_count"] for r in y["services"].values())
                    online.append(common|dict(evidence=status,service="combined",role=y["role"],
                        budget=n,offered=len(rows),completed=len(complete),service_window_s=span,
                        committed_tok_s=tokens/span,committed_tok_s_per_gpu=tokens/span/n,
                        slo_count=passed,slo_goodput=passed/span,slo_goodput_per_gpu=passed/span/n,
                        scope="Both services, common first-arrival-to-last-completion window"))
            elif family=="SwiftSpec":
                common.update(y)
        elif (d/"engine"/"result.json").is_file():
            file=d/"engine"/"result.json"
            y=read(file)
            data=read(d/"engine"/"plan.json")
            role=data["requests"]["role"]
            status="REFERENCE_ONLY"
            common.update(artifact_sha256=digest(file),role=role,actual_gpus=data["active_gpu_count"],
                          tetris_requested=data["requests"]["tetris"],eager=data["requests"]["eager"],
                          engine_mode=y.get("engine_type"))
            matches=[]
            for candidate in mine_ar:
                base=candidate/"engine"/"plan.json"
                result=candidate/"engine"/"result.json"
                if base.is_file() and result.is_file():
                    request=read(base)["requests"]
                    if all(request[k]==data["requests"][k] for k in
                           ("tp","cap","context","seed","n","qps","arrival")):
                        matches.append((request["eager"]==data["requests"]["eager"],candidate,read(result)))
            if matches and role!="ar" and y["rows"]:
                equivalent,reference,ref=max(matches,key=lambda m:(m[0],len(m[2]["rows"])))
                if ref["rows"]:
                    response=full_pair(ref["rows"],y["rows"],lambda r:(r["id"],r["prompt_sha256"]))
                    status=response["status"] if equivalent else "REFERENCE_ONLY"
                    common.update(reference=str(reference),same_graph_mode=equivalent,
                                  comparison_only=None if equivalent else "Different CUDA Graph mode")
                    common.update(response)
                    common["independent_ar_checks"]=[
                        dict(reference=str(path),same_graph_mode=mode) |
                        full_pair(data2["rows"],y["rows"],lambda r:(r["id"],r["prompt_sha256"]))
                        for mode,path,data2 in matches]
            if name.endswith("_diagnostic"):
                stage=(d/"engine.log").read_text(errors="replace")
                common["tetris_selector_invocations"]=stage.count(
                    "Phase X diagnostic: applied TETRIS proposal selection")
                status="DIAGNOSTIC"
            online.append(common|(y.get("summary") or {})|mine_common_slo(y)|dict(evidence=status))
        summaries.append(common|dict(evidence=status,exit_status=record.get("exit_status"),
                                     failure=discover_failure(d) if status=="HOLD_ENVIRONMENT" else []))
    return summaries,online


def mine_ar_controls(raw):
    root=raw/"runs"
    ar=[root/name/"engine"/"result.json" for name in (
        "official_mine_tp2_ar_eager_reference","official_mine_tp2_ar_reference",
        "official_mine_tp2_ar_eager_repeat")]
    for j in (1,2):
        if ar[0].is_file() and ar[j].is_file():
            a,b=[read(p)["rows"] for p in (ar[0],ar[j])]
            yield dict(reference=str(ar[0]),candidate=str(ar[j]),same_graph_mode=j==2,
                       scope="OFFICIAL_TARGET_AR_REFERENCE_REPEATABILITY") | full_pair(
                           a,b,lambda r:(r["id"],r["prompt_sha256"]))


def common_tp(raw,gates):
    names=("agg_tp2","agg_tp4","agg_tp8","pv_tp2_d","pv_tp4_d")
    for source in sorted((raw/"runs").glob("tp_online_*/*/0*_0.json")):
        r=summarize(source,raw)
        if not r:
            continue
        data=read(source)
        l=r["layout"]
        key=(data["method"],data["k"],r["budget"],l)
        if l not in names:
            continue
        try:
            validate_profile(read(source.parent/"plan.json"))
        except ValueError as exc:
            evidence,reason="HOLD_PLATFORM_CONTRACT",str(exc)
        else:
            evidence,reason=("COMMON_PLATFORM_QUALIFIED",None) if gates.get(key) else (
                "HOLD_CORRECTNESS","Same-TP correctness gate is not qualified")
        telemetry=source.parents[1]/f"{l}.shared_draft_metrics.json"
        actor={}
        if telemetry.is_file():
            counters=read(telemetry)
            for key in ("calls","full_graph_forwards","rows","cpu_payload_bytes","peer_payload_bytes",
                        "result_payload_bytes","host_batch_s","scope"):
                actor[f"draft_actor_{key}"]=counters.get(key)
            actor["draft_telemetry_sha256"]=digest(telemetry)
        yield r | streaming(data) | dict(system="Agg+TP" if l.startswith("agg") else "PV/D+TP",
                     evidence=evidence,reason=reason,source=str(source)) | actor


def streaming(data):
    passed=0
    for row in data["rows"]:
        if row["status"]!="OK":
            continue
        m=request_metrics(row)
        tail=percentile(m["positive_delivery_gaps_ms"],.95)
        if None in (m["ttft_ms"],m["tpot_ms"],m["e2e_ms"],tail):
            continue
        cap=row["expected_output_tokens"]
        passed+=int(m["ttft_ms"]<=PRIMARY.ttft_ms and m["tpot_ms"]<=PRIMARY.tpot_ms
                    and tail<=PRIMARY.burst_ms and
                    m["e2e_ms"]<=PRIMARY.e2e_slack_ms+cap*PRIMARY.e2e_per_cap_ms)
    n=len(data["rows"])
    return dict(streaming_slo_count=passed,streaming_attainment=passed/n,
                streaming_goodput=passed/data["summary"]["first_arrival_to_drain_s"],
                streaming_feasible=passed/n>=PRIMARY.minimum)


def trace_key(data):
    return (data["manifest_sha256"],data["workload"],data["method"],data["k"],
            data["qps"],data["arrival_seed"],data["arrival"],len(data["rows"]))


def matched_trace(a,b):
    if trace_key(a)!=trace_key(b):
        return False
    first_a,first_b=(t["rows"][0]["scheduled"] for t in (a,b))
    return all(same_logical_request(u,v,i) and
               u["expected_output_tokens"]==v["expected_output_tokens"] and
               u["natural"]==v["natural"] and
               abs((u["scheduled"]-first_a)-(v["scheduled"]-first_b))<=2e-6
               for i,(u,v) in enumerate(zip(a["rows"],b["rows"],strict=True)))


def matched_tp(raw,cohorts):
    # The comparison baseline is either the sealed 3-GPU candidate or the
    # same-lease 2-GPU TP1 P/DV reference. Do not infer speedups for a HOLD arm.
    alternatives=defaultdict(list)
    choices={}
    for directory in raw.glob("sealed*"):
        lock=directory/"selection_lock.json"
        predictions=directory/"predictions.json"
        if lock.is_file() and predictions.is_file():
            d=read(predictions)
            for arm in read(lock)["arms"].values():
                policies=d[arm["case"]]["decisions"]
                picks=[]
                for name in ("C3","C7","C8"):
                    p=policies[name]
                    c=p["selected"] or p.get("best_effort")
                    if c and (c["layout"],c["k"])==(arm["layout"],arm["k"]):
                        picks.append(name+("" if p["selected"] else "_BEST_EFFORT"))
                choices[arm["name"]]=picks
    paths=[*(raw/"runs").glob("tp_online_agg*/pd/0*_0.json"),
           *(raw/"runs").glob("test_g3*/*/0*_0.json")]
    for path in sorted(paths):
        r=read(path)
        if not r.get("summary") or not r.get("rows") or "p_" not in path.parent.name and path.parent.name!="pd":
            continue
        try:
            validate_profile(read(path.parent/"plan.json"))
            if path.parents[1].name.startswith("test_"):
                phase=read(path.parents[1].with_suffix(".phase10.json"))
                if not phase.get("lock_sha256") or path.parents[1].name not in choices:
                    continue
        except (ValueError,FileNotFoundError):
            continue
        alternatives[trace_key(r)].append((path,r))
    for tp in cohorts:
        if tp["evidence"]!="COMMON_PLATFORM_QUALIFIED":
            continue
        source=Path(tp["source"])
        a=read(source)
        for path,b in alternatives.get(trace_key(a),[]):
            baseline=summarize(path,raw)
            if tp["same_gpu_set"]!=baseline["same_gpu_set"] or not matched_trace(a,b):
                continue
            conform=streaming(b)
            policies=choices.get(path.parents[1].name,[])
            for regime,head in (("CONVENTIONAL","slo_"),("PRIMARY_STREAMING","streaming_")):
                x=tp[head+"goodput"]
                y=baseline["slo_goodput"] if regime=="CONVENTIONAL" else conform["streaming_goodput"]
                v=tp["attainment"] if regime=="CONVENTIONAL" else tp["streaming_attainment"]
                w=baseline["attainment"] if regime=="CONVENTIONAL" else conform["streaming_attainment"]
                yield dict(system=tp["system"],layout=tp["layout"],baseline=baseline["layout"],
                           policies=policies,method=tp["method"],k=tp["k"],budget=tp["budget"],
                           physical_gpus=tp["same_gpu_set"],scope=tp["serving_scope"],slo=regime,
                           qps=tp["qps"],workload=tp["workload"],n=tp["offered"],
                           tp_attainment=v,native_attainment=w,tp_goodput=x,native_goodput=y,
                           tp_n=evidence_count(tp,regime),native_n=evidence_count(baseline|conform,regime),
                           tp_tpot_p95_ms=tp["tpot_ms_p95"],native_tpot_p95_ms=baseline["tpot_ms_p95"],
                           tp_ttft_p95_ms=tp["ttft_ms_p95"],native_ttft_p95_ms=baseline["ttft_ms_p95"],
                           tp_e2e_p95_ms=tp["e2e_ms_p95"],native_e2e_p95_ms=baseline["e2e_ms_p95"],
                           tp_source=str(source),native_source=str(path),
                           evidence="MEASURED_MATCHED_PLATFORM")


def evidence_count(r,regime):
    return r["slo_count"] if regime=="CONVENTIONAL" else r["streaming_slo_count"]


def tp_observer(raw,qualified):
    paths=[raw/"runs"/f"tp_activity_pv2_{arm}" for arm in ("before","probe","after")]
    file=paths[1]/"tp_activity.json"
    if not file.is_file():
        return None,[]
    result=read(file)
    if result.get("unmapped_kernel_records"):
        probe=paths[1]
        try:
            recovered=tp_physical_capture(probe,"pv_tp2_d",probe/"tp_capture.nsys-rep",
                                          recover_logged_ranks=True)
            if recovered["unmapped_kernel_records"]<result["unmapped_kernel_records"]:
                result=result|recovered|dict(
                    original_unmapped_kernel_records=result["unmapped_kernel_records"],
                    original_capture_receipt_sha256=digest(file))
        except (OSError,KeyError,sqlite3.Error,ValueError):
            pass
    try:
        paths=[next((path/"pv_tp2_d").glob("0*_0.json")) for path in paths]
        gate=compare_physical(*paths)
    except (StopIteration,ValueError,KeyError,ZeroDivisionError) as exc:
        gate=dict(observer_qualified=False,reason=str(exc))
    eligible=(result.get("physical_coverage") and gate["observer_qualified"]
              and qualified.get(("dflash",15,3,"pv_tp2_d"),False))
    status="QUALIFIED_PHYSICAL_REFERENCE" if eligible else "DIAGNOSTIC"
    return result|gate|dict(evidence=status,causal_request_accounting=False),[
        r|dict(process=f"TP2 {r['role']} {i}",source=str(file),evidence=status,
               window_s=result.get("window_s"),system="PV/D+TP",
               draft_idle_given_target_active=result.get("draft_idle_given_target_active"),
               both_active=result.get("both_active")) for i,r in enumerate(result.get("device_rows",[]))
        if r.get("kernel_records")]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--correctness",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows,online=external(a.raw)
    receipts=[r for path in a.correctness for r in read(path)]
    joined=defaultdict(list)
    for r in receipts:
        if r.get("method") in ("dflash","eagle3"):
            joined[r["method"],r["k"],r["budget"],r["layout"]].append(r["qualified"])
    qualified={k:all(r) for k,r in joined.items()}
    # Preserve TP4's independent-start HOLD until the original instability
    # is resolved, not merely absent in one repeat. Also gate TP2 on AR.
    for key in qualified:
        if key[-1] in ("agg_tp4","pv_tp4_d"):
            qualified[key]=False
        elif key[-1] in ("agg_tp2","pv_tp2_d"):
            controls=[r for r in receipts if r.get("method")=="ar" and r.get("layout")=="agg_tp2"]
            qualified[key] &= len(controls)>=2 and all(r["qualified"] for r in controls)
    physical=star_profile(a.raw)
    tp_gate,tp_physical=tp_observer(a.raw,qualified)
    a.out.mkdir()
    tp_online=list(common_tp(a.raw,qualified))
    columns={"external_baseline_reproduction":rows,"external_baseline_online_results":online+
         tp_online,"external_physical_activity":physical+tp_physical,
         "tp_matched_online_results":list(matched_tp(a.raw,tp_online)),
         "external_ar_repeatability":list(mine_ar_controls(a.raw))}
    for name,values in columns.items():
        csv_write(a.out/(name+".csv"),values or [{"evidence":"NOT_RUN"}])
    write(a.out/"external_baseline_registry.json",dict(pinned=PINS,attempts=rows,
        common_tp=[dict(method=m,k=k,budget=n,layout=l,status="QUALIFIED_SAME_TP_GREEDY"
                    if ok else "HOLD_CORRECTNESS") for (m,k,n,l),ok in sorted(qualified.items())],
        unavailable_tp=[dict(layout=l,budget=n,status=s) for l,n,s in
                        (("agg_tp3",3,"UNSUPPORTED"),("agg_tp5",5,"UNSUPPORTED"),
                         ("agg_tp8",8,"NOT_RUN"))],
        note="A native TP4 recheck does not remove inherited instability. It needs an independent resolution."))
    write(a.out/"tp_correctness_receipts.json",receipts)
    write(a.out/"tp_physical_qualification_receipt.json",tp_gate or dict(evidence="UNMEASURED"))
    print("External attempts:",len(rows),"physical observations:",len(physical),flush=True)


if __name__=="__main__":
    main()
