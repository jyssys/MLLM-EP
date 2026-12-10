"""Collect physical profiles, replay controls, and actual runtime receipts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import numpy as np

from ..sd_pdv_motivation_discovery.analyze import compare_gate, counters, perf
from ..sd_pdv_phase2.activity import merge, physical as capture_sum, span, timeline_segments, unpack
from ..sd_pdv_phase2.review import write_csv, write_json
from ..sd_pdv_phase3.overlap import distinct_pairs, measure, stage_intervals


LANE=re.compile(r"SD4 draft lane=(\d+) rounds=(\d+) requests=(\d+)")


def unpack_native(file,tags,workers,left,right):
    if "activity_device_uuid" in tags:
        return unpack(file,left,right)
    # The older collector has no device-UUID exporter. Decode a display copy
    # only when a registered Native worker saw exactly one known GPU.
    worker=workers.get(file.stem)
    if not worker or worker["env"]["CUDA_VISIBLE_DEVICES"]!=worker["uuid"]:
        raise ValueError("Legacy trace cannot be bound to one registered physical GPU")
    devices=np.loadtxt(file,delimiter=",",skiprows=1,usecols=(0,6),ndmin=1,
                       dtype=[("kind","S1"),("device","i8")])
    ids=np.unique(devices["device"][devices["kind"]==b"K"])
    if len(ids)!=1:
        raise ValueError("Legacy trace did not record one kernel device")
    with TemporaryDirectory(prefix="sd4-excerpt-") as temp:
        view=Path(temp)/file.name
        view.symlink_to(file.resolve())
        raw=tags|{"activity_device_uuid":{str(ids[0]):worker["uuid"]}}
        view.with_suffix(".ranges.json").write_text(json.dumps(raw))
        return unpack(view,left,right)


def native_excerpt(path,profile,plan):
    """Choose a display excerpt from the complete capture, not a latency estimator."""
    cohort=json.loads(sorted(path.glob("0*_*.json"))[1].read_text())
    files=sorted(path.glob("gpu*.csv"))
    lo,hi=cohort["window"]
    tags=[json.loads(f.with_suffix(".ranges.json").read_text()) for f in files]
    left=max(lo,max(t["clock_start"][1]*1e-9 for t in tags))
    right=min(hi,min(t["clock_end"][1]*1e-9 for t in tags))
    workers={f"gpu{s['gpu']}":s for s in plan["servers"]}
    traces=[(f.stem,unpack_native(f,t,workers,left,right))
            for f,t in zip(files,tags,strict=True)]
    shapes=defaultdict(list)
    for _,trace in traces:
        kernel=trace["records"]["kind"]==b"K"
        for stage in ("P","D","V","MIX"):
            if stage not in trace["names"]:
                continue
            matched=kernel&(trace["labels"]==trace["names"].index(stage))
            for key in np.unique(trace["markers"][matched]):
                shape=trace["ranges"].get(int(key),{}).get("shape") or {}
                tokens=shape.get("tokens",[])
                if tokens:
                    shapes[stage+"_requests"].append(len(tokens))
                    if stage!="D":
                        shapes[stage+"_target_input_tokens"].append(sum(tokens))
    profile["qualified_launch_shapes"]={k:dict(ranges=len(values),p50=float(np.median(values)),
                                              p95=float(np.percentile(values,95)))
                                         for k,values in shapes.items()}
    indexed={}
    for _,t in traces:
        for dev,uid in t["mapping"].items():
            for stage in ("P","D","V"):
                if stage not in t["names"]:
                    continue
                ix=(t["records"]["kind"]==b"K")&(t["records"]["device"]==dev)&(
                    t["labels"]==t["names"].index(stage))
                rows=merge([t["intervals"][ix]])
                if len(rows):
                    indexed[uid,stage]=rows
    start,end=round(left*1e9),round(right*1e9)
    size=100_000_000
    if not indexed or end-start<size:
        return profile.get("actual_excerpt")
    choices=[]
    for l in range(start,end-size+1,size//4):
        r=l+size
        present=set()
        for key,rows in indexed.items():
            last=np.searchsorted(rows[:,0],r,side="left")-1
            if last>=0 and rows[last,1]>l:
                present.add(key)
        choices.append((len({gpu for gpu,_ in present}),len({stage for _,stage in present}),-l))
    l=-max(choices)[2]
    return dict(offset_from_window_ns=l-start,duration_ns=size,segments=[
        seg for f,t in traces for seg in timeline_segments(t,f,l,l+size)])


def shared_profile(path, plan):
    before,cohort,after=(json.loads(f.read_text()) for f in sorted(path.glob("0*_*.json")))
    files=sorted(path.glob("gpu*.csv"))
    targets={x["uuid"] for x in plan["servers"]}
    drafts={x["draft_uuid"] for x in plan["servers"]}
    if len(drafts)!=1 or targets&drafts or len(files)!=len(targets|drafts):
        raise ValueError("Incomplete shared Draft device receipts")
    tags=[json.loads(f.with_suffix(".ranges.json").read_text()) for f in files]
    lo,hi=cohort["window"]
    left=max(lo,max(x["clock_start"][1]/1e9 for x in tags))
    right=min(hi,min(x["clock_end"][1]/1e9 for x in tags))
    if right<=left:
        raise ValueError("No common physical capture window")
    window=round((right-left)*1e9)
    coverage=(right-left)/(hi-lo)
    joined=capture_sum(files,left,right,with_samples=True)
    if set(joined["devices"])!=targets|drafts:
        raise ValueError("CUPTI device IDs do not match the registered roles")
    active=Counter()
    for uuid,data in joined["devices"].items():
        for label,amount in data["active_ns"].items():
            if uuid in targets and label in {"D","D_INIT","D_MIX","D_FEATURE"}:
                label="D_STAGING"
            active[label]+=amount
    whole=sum(active.values())
    if not whole:
        raise ValueError("No measured kernels in the shared Draft window")
    unknown=active["UNCLASSIFIED"]/whole
    shares={role:active[role]/whole for role in ("P","D","V")}
    gate=compare_gate(before,cohort,after)
    complete=all(x["summary"]["completed"]==x["summary"]["offered"]
                 for x in (before,cohort,after))
    trace_ok=not joined["trace_errors"]
    valid=complete and trace_ok and gate["passed"] and unknown<=.05 and coverage>=.98
    finished=sum(left<=v["done"]<right and v["status"]=="OK" for v in cohort["rows"])
    emitted=sum(left<=t<right for v in cohort["rows"] for t in v["token_times"])
    d_ranges,v_ranges,traces=[],[],[]
    for f in files:
        trace=unpack(f,left,right)
        traces.append((f.stem,trace))
        d_ranges.extend(stage_intervals(trace,next(iter(drafts)),"D",f.stem))
        for uuid in targets:
            v_ranges.extend(stage_intervals(trace,uuid,"V",f.stem))
    intersect=[(l,r) for l,r,_,_ in distinct_pairs(d_ranges,v_ranges)]
    duration=span(merge([np.asarray(intersect,dtype="i8").reshape(-1,2)]))
    excerpt=None
    if intersect:
        cut=max(intersect,key=lambda t:t[1]-t[0])[0]
        start,end=max(round(left*1e9),cut-4_000_000),min(round(right*1e9),cut+4_000_000)
        excerpt=dict(offset_from_window_ns=start-round(left*1e9),duration_ns=end-start,segments=[
            s for source,trace in traces for s in timeline_segments(trace,source,start,end)])
    return dict(evidence="QUALIFIED_PHYSICAL_PROFILE" if valid else "DIAGNOSTIC_PROFILE",
                method=cohort["method"],k=cohort["k"],layout=cohort["layout"],
                source=str(path),qps=cohort["qps"],workload=cohort["workload"],
                measured_seconds=right-left,expected_seconds=hi-lo,overlap_coverage=coverage,
                completed_in_same_time_window=finished,committed_in_same_time_window=emitted,
                full_gate=gate,exact_tokens=gate["same_tokens"],complete_offered_cohorts=complete,
                trace_gate=trace_ok,unknown=unknown,physical_shares=shares,
                stage_exclusive_ns=dict(active),exclusive_gpu_ns=whole,
                regimes=[r+"-heavy" for r,f in shares.items() if f>=.5],
                gpu_ms_per_emitted_token={r:active[r]/emitted/1e6 for r in shares} if emitted else None,
                gpu_ms_per_window_completion={r:active[r]/finished/1e6 for r in shares} if finished else None,
                devices=joined["devices"],cohort_speculation=counters(cohort),source_run=perf(cohort),
                distinct_request_overlap=dict(overlap_ns=duration,window_ns=window,
                                              overlap_window_fraction=duration/window),
                actual_excerpt=excerpt)


def profile_row(p):
    gate=p["full_gate"]
    role_fields={}
    for role in ("P","D","V"):
        role_fields.update({
            role+"_share_pct":100*p["physical_shares"][role],
            role+"_active_gpu_s":p["stage_exclusive_ns"].get(role,0)/1e9,
            role+"_gpu_ms_per_emission":(p["gpu_ms_per_emitted_token"] or {}).get(role),
            role+"_gpu_ms_per_completion":(p["gpu_ms_per_window_completion"] or {}).get(role),
        })
    c=p["cohort_speculation"]
    overlap=p.get("distinct_request_overlap") or {}
    return dict(method=p["method"],k=p["k"],layout=p["layout"],qps=p["qps"],
                graph=p.get("graph"),observer_evidence=p.get("observer_evidence"),
                workload=p["workload"],evidence=p["evidence"],source=p["source"],
                window_s=p["measured_seconds"],completed_in_window=p["completed_in_same_time_window"],
                tokens_in_window=p["committed_in_same_time_window"],all_gpu_active_s=p["exclusive_gpu_ns"]/1e9,
                per_device_kernel_busy=json.dumps({k:v.get("observed_busy")
                                                   for k,v in p["devices"].items()}),
                launch_shapes=json.dumps(p.get("qualified_launch_shapes")),
                exact_tokens=p["exact_tokens"],complete_offered_cohorts=p["complete_offered_cohorts"],
                max_abs_observer_delta=max(map(abs,gate["observer_delta"].values())),
                max_clean_drift=max(gate["clean_delta"].values()),trace_gate=p["trace_gate"],
                unclassified_share=p["unknown"],regimes="/".join(p["regimes"]),
                acceptance=c["acceptance"],accepted_per_round=c["accepted_per_round"],
                verify_rounds=c["rounds"],proposed_tokens=c["proposed"],accepted_tokens=c["accepted"],
                distinct_dv_overlap_s=(overlap["overlap_ns"]/1e9 if overlap else None),
                **role_fields)


def replay(path):
    data=json.loads(path.read_text())
    match={"pd":"P+D","dv":"D+V","pv":"P+V","mix":"P+V mixed"}
    roles=data["summary"]
    name=path.parent.name.removesuffix("_recheck")
    data.update(pair=next((label for k,label in match.items()
                          if name.endswith("_"+k)), "/".join(roles)),source=str(path))
    return data


def runtime_receipts(root):
    evidence=[]
    for path in sorted(root.glob("*/*/plan.json")):
        run=path.parent.parent
        spec=json.loads(path.read_text())
        lane_info={}
        for log in path.parent.glob("*.log"):
            with log.open(errors="replace") as f:
                for line in f:
                    m=LANE.search(line)
                    if m:
                        lane,rounds,n=map(int,m.groups())
                        lane_info[lane]=dict(rounds=rounds,requests=n,log=log.name)
        log=run/(path.parent.name+".shared_draft.log")
        final_log=run/(path.parent.name+".shared_draft_metrics.json")
        actor=[]
        if log.is_file():
            with log.open(errors="replace") as f:
                for line in f:
                    if line.startswith('{"event"'):
                        msg=json.loads(line)
                        actor.append(msg)
        if actor or lane_info:
            evidence.append(dict(source=str(path),model=spec["method"],k=spec["k"],
                                 layout=spec["layout"],draft_lanes=lane_info,shared_actor=actor,
                                 final_actor_stats=(json.loads(final_log.read_text())
                                                    if final_log.is_file() else None)))
    return evidence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--exclude",action="append",default=[])
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    profiles,failed,replays=[],[],[]
    for directory in sorted(a.runs.iterdir()):
        if not directory.is_dir() or directory.name in a.exclude:
            continue
        if (directory/"result.json").is_file() and "_replay_" in directory.name:
            replays.append(replay(directory/"result.json"))
        for path in sorted(directory.glob("*/plan.json")):
            folder=path.parent
            files=list(folder.glob("gpu*.csv"))
            has_profile="--profile" in json.loads((directory/"invocation.json").read_text())["argv"]
            if not files and not has_profile:
                continue
            try:
                plan=json.loads(path.read_text())
                shared=any(s.get("draft_residency")=="one_shared_actor" for s in plan["servers"])
                result=shared_profile(folder,plan) if shared else measure(folder)
                result["graph"]=plan["graph"]
                label={}
                for s in plan["servers"]:
                    label[s["uuid"]]=int(str(s["gpu"]).partition("-")[0])
                    if "draft_uuid" in s:
                        label[s["draft_uuid"]]=s["draft_physical_gpu"]
                result["physical_gpu_ids"]=label
                if result["graph"]=="NONE":
                    result["observer_evidence"]=result["evidence"]
                    result["evidence"]="DIAGNOSTIC_PROFILE"
                    result["diagnostic_reason"]="Target and Native worker CUDA graphs disabled."
                if result["evidence"]=="QUALIFIED_PHYSICAL_PROFILE" and not shared and all(
                        s["role"] in ("p","d") and "draft_uuid" not in s for s in plan["servers"]):
                    try:
                        result["actual_excerpt"]=native_excerpt(folder,result,plan)
                    except (ValueError,ArithmeticError,FileNotFoundError,KeyError,IndexError) as exc:
                        failed.append(dict(profile=str(folder),stage="display_excerpt",
                                           error=type(exc).__name__,reason=str(exc)))
                profiles.append(result)
            except (ValueError,ArithmeticError,FileNotFoundError,KeyError,IndexError) as exc:
                failed.append(dict(profile=str(folder),error=type(exc).__name__,reason=str(exc)))
    write_json(a.out/"profiles.json",profiles)
    write_csv(a.out/"profiles.csv",[profile_row(p) for p in profiles])
    write_json(a.out/"capture_failures.json",failed)
    write_json(a.out/"replays.json",replays)
    write_json(a.out/"runtime_receipts.json",runtime_receipts(a.runs))


if __name__=="__main__":
    main()
