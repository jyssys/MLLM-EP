"""Measure physical activity, not CPU launch overlap."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..sd_pdv_phase2.activity import (intersection_intervals as intersect, merge, span,
                                       timeline_segments)
from ..sd_pdv_phase4.physical import unpack_native
from ..sd_pdv_phase3.overlap import distinct_pairs, stage_intervals
from .account import Trace, actor_spans, qualified_cohort, read, request_row


def intervals(rows):
    return merge([np.asarray(rows,dtype=np.int64).reshape(-1,2)])


def duration(x):
    return span(x) if len(x) else 0


def complement(x,left,right):
    start=left
    result=[]
    for lo,hi in x:
        if lo>start:
            result.append((start,int(lo)))
        start=max(start,int(hi))
    if start<right:
        result.append((start,right))
    return intervals(result)


def exclusive(parts):
    """One physical GPU can contribute at most one nanosecond per nanosecond."""
    blocks={k:merge(v) for k,v in parts.items()}
    events=[]
    for i,rows in enumerate(blocks.values()):
        bit=1<<i
        events.extend([(rows[:,0],np.full(len(rows),bit,dtype=np.int64)),
                       (rows[:,1],np.full(len(rows),-bit,dtype=np.int64))])
    if not events:
        return {}
    time=np.concatenate([t for t,_ in events])
    delta=np.concatenate([x for _,x in events])
    order=np.argsort(time,kind="stable")
    mask=np.cumsum(delta[order])[:-1]
    dt=np.diff(time[order])
    return {k:int(dt[mask==(1<<i)].sum()) for i,k in enumerate(blocks)} | {
            "OVERLAP":int(dt[(mask>0)&((mask&(mask-1))!=0)].sum())}


def roles(plan):
    target={s["uuid"]:int(s["gpu"]) for s in plan["servers"]}
    draft={s["draft_uuid"]:s["draft_physical_gpu"] for s in plan["servers"]
           if s.get("draft_residency")=="one_shared_actor"}
    return target,draft


def clocks(path):
    tags=read(path.with_suffix(".ranges.json"))
    d0,h0=tags["clock_start"]
    d1,h1=tags["clock_end"]
    return tags,h0,h1,(h1-h0)/max(1,d1-d0)


def actor_ready(trace, lo, hi):
    if trace.errors:
        return None
    # Only a message that entered the queue but has not started setup is
    # classified as enqueued. No queue event does not prove no ready work.
    waits, inbound, setup, observed = [], [], [], 0
    for key,(a,j,_) in trace.actors.items():
        if a["end"]<=lo or message_start(trace,key)>=hi:
            continue
        message=actor_spans(trace,key)
        if message is None:
            continue
        waits.append((max(lo,a["ready"][j]),min(hi,a["t"])))
        for l,r,stage,_ in message["spans"]:
            if l<hi and r>lo:
                span=(max(lo,l),min(hi,r))
                if stage=="v_to_d_control_protocol":
                    inbound.append(span)
                elif stage=="actor_input_staging":
                    setup.append(span)
        observed+=1
    if not observed:
        return None
    return dict(enqueued=intervals([(a,b) for a,b in waits if a<b]),
                control=intervals(inbound),setup=intervals(setup),count=observed)


def message_start(trace,key):
    return trace.calls.get(key,{}).get("t",float("inf"))


def analyze(folder, subset_limit=64):
    cohort_path,=folder.glob("0*_1.json")
    cohort,gate=qualified_cohort(folder,cohort_path)
    plan=read(folder/"plan.json")
    files=sorted(folder.glob("gpu*.csv"))
    if not files:
        raise ValueError("No CUPTI records.")
    target,draft=roles(plan)
    tags=[clocks(f) for f in files]
    window=cohort["window"]
    left=max(round(window[0]*1e9),max(x[1] for x in tags))
    right=min(round(window[1]*1e9),min(x[2] for x in tags))
    if right <= left:
        raise ValueError("No common capture interval.")
    requested=round((window[1]-window[0])*1e9)
    workers={f"gpu{s['gpu']}":s for s in plan["servers"]}
    bundle=[unpack_native(f,t[0],workers,left/1e9,right/1e9)
            for f,t in zip(files,tags,strict=True)]
    # Retain only requests whose device and host lifecycle lies inside the window.
    sample=[r for r in cohort["rows"] if r["status"]=="OK" and
            left <= round(r["scheduled"]*1e9) and round(r["done"]*1e9) <= right][:subset_limit]
    trace=Trace.read(folder)
    need={trace.alias(r.get(k)) for r in sample for k in ("emitter_id","p_id")}
    need.discard(None)
    request_intervals=defaultdict(list)
    request_streams=defaultdict(list)
    control_copies=defaultdict(list)
    device, stages, errors, copies = defaultdict(list),defaultdict(lambda:defaultdict(list)),[],[]
    draft_stages,verify_stages=[],[]
    mixed_pv=defaultdict(list)
    mixed_batches=defaultdict(set)
    shapes=defaultdict(list)
    for f,x in zip(files,bundle,strict=True):
        if x["invalid"] or x["faults"]:
            errors.append(str(f)+": CUPTI fault or invalid interval")
        records=x["records"]
        xspan=x["intervals"]
        kernel=records["kind"]==b"K"
        if not set(records[kernel]["device"].tolist())<=set(x["mapping"]):
            errors.append(str(f)+": unmapped kernel device")
        pv_markers=set()
        for mid,tag in x["ranges"].items():
            shape=tag.get("shape") or {}
            counts=shape.get("counts",())
            if tag["label"]=="TARGET" and len(counts)>=2 and counts[0] and counts[1]:
                pv_markers.add(mid)
        mixed_attributed=np.isin(x["markers"],list(pv_markers))
        for g in draft:
            draft_stages.extend(stage_intervals(x,g,"D",f.stem))
        if draft:
            for g in target:
                verify_stages.extend(stage_intervals(x,g,"V",f.stem))
        for local,uid in x["mapping"].items():
            mask=records["device"]==local
            device[uid].append(xspan[kernel&mask])
            cpv=kernel&mask&mixed_attributed
            if cpv.any():
                mixed_pv[uid].append(merge([xspan[cpv]]))
                mixed_batches[uid].update((f.stem,int(m)) for m in x["markers"][cpv])
            for code,key in enumerate(x["names"]):
                active=kernel&mask&(x["labels"]==code)
                if active.any():
                    stages[uid][key].append(xspan[active])
                    if key in ("P","D","V","MIX") and not (key=="D" and draft and uid not in draft):
                        for marker in np.unique(x["markers"][active]):
                            shape=(x["ranges"].get(int(marker),{}).get("shape") or {})
                            if shape.get("req"):
                                shapes[uid,key].append(len(shape["req"]))
            m=mask&(records["kind"]==b"M")
            if m.any():
                copies.append(dict(device=uid,kind="LOCAL_COPY",n=int(m.sum()),
                                   bytes=int(records[m]["extra"].sum()),union_ns=duration(merge([xspan[m]]))))
        for group in np.unique(records[records["kind"]==b"X"]["graph"]):
            mask=(records["kind"]==b"X")&(records["graph"]==group)
            copies.append(dict(kind="PEER_COPY",src=x["mapping"].get(int(group)>>16),
                               dst=x["mapping"].get(int(group)&0xffff),n=int(mask.sum()),
                               bytes=int(records[mask]["extra"].sum()),union_ns=duration(merge([xspan[mask]]))))
        for ident,mark in x["ranges"].items():
            if mark["label"] not in ("FEATURE_PEER_COPY","PROPOSAL_D2H",
                                      "PROPOSAL_H2D","PACK_CONTROL_D2H"):
                continue
            selected=np.isin(records["kind"],[b"X",b"M"])&(x["markers"]==ident)
            if selected.any():
                shape=mark["shape"]
                copies.append(dict(kind="DIRECTIONAL_COPY_MARK",label=mark["label"],
                                   lane=shape["lane"],tick=shape["tick"],n=int(selected.sum()),
                                   tensor_bytes=shape.get("payload_bytes"),
                                   source_tensor_uuid=shape.get("source_tensor_uuid"),
                                   destination_tensor_uuid=shape.get("destination_tensor_uuid"),
                                   bytes=int(records[selected]["extra"].sum()),
                                   union_ns=duration(merge([xspan[selected]]))))
                if mark["label"]=="PACK_CONTROL_D2H":
                    for device_id,stream_id in set(zip(records[selected]["device"].tolist(),
                                                       records[selected]["stream"].tolist())):
                        actual=selected&(records["device"]==device_id)&(records["stream"]==stream_id)
                        control_copies[shape["lane"],shape["tick"]].append((
                            f.stem,device_id,stream_id,merge([xspan[actual]])))
        lookup=x["ranges"]
        has_pack_mark=any(m["label"]=="PACK_CONTROL_D2H" for m in lookup.values())
        # The marks include only batch-membership metadata, not prompt text.
        relevant={i for i,r in lookup.items() if need.intersection((r.get("shape") or {}).get("req",()))}
        for ident in relevant:
            sel=kernel&(x["markers"]==ident)
            if not sel.any():
                continue
            marked=lookup[ident]
            shape=marked.get("shape") or {}
            label=shape.get("stage","UNCLASSIFIED") if marked["label"]=="TARGET" else marked["label"]
            mapped={"P":"prefill_kernel","V":"verify_kernel","D":"draft_kernel",
                    "D_INIT":"draft_init_kernel","D_MIX":"draft_mixed_kernel",
                    "D_FEATURE":"draft_feature_kernel","MIX":"target_mixed_kernel","AR":"ar_kernel",
                    "SAMPLE":"sampling_kernel","ACCEPT":"sampling_kernel",
                    "ROLLBACK":"rollback_kernel"}.get(label)
            if mapped:
                spans=[(int(l),int(r),mapped) for l,r in merge([xspan[sel]])]
                for req in need.intersection(shape.get("req",())):
                    request_intervals[req].extend(spans)
                    if has_pack_mark:
                        for d,s in set(zip(records[sel]["device"].tolist(),records[sel]["stream"].tolist())):
                            match=sel&(records["device"]==d)&(records["stream"]==s)
                            request_streams[req,f.stem,d,s].append(merge([xspan[match]]))
    active={g:merge(parts) for g,parts in device.items()}
    target_any=merge([active[g] for g in target if g in active])
    draft_any=merge([active[g] for g in draft if g in active])
    window_ns=right-left
    arrivals_start=round(cohort["zero"]*1e9)
    arrivals_end=round(max(r["scheduled"] for r in cohort["rows"])*1e9)
    arrival_capture=intervals([(max(left,arrivals_start),min(right,arrivals_end))]) if (
        max(left,arrivals_start)<min(right,arrivals_end)) else intervals([])
    both=duration(intersect(target_any,draft_any))
    t_only=duration(target_any)-both
    d_only=duration(draft_any)-both
    joint=dict(target_active_draft_idle_ns=t_only,draft_active_target_idle_ns=d_only,
               both_active_ns=both,both_idle_ns=window_ns-t_only-d_only-both)
    if draft:
        readiness=actor_ready(trace,left,right)
        if readiness is not None:
            idle_target=intersect(target_any,complement(draft_any,left,right))
            ready=duration(intersect(idle_target,readiness["enqueued"]))
            joint.update(target_active_draft_idle_with_enqueued_work_ns=ready,
                         target_active_draft_idle_without_observed_queue_ns=t_only-ready,
                         target_active_draft_idle_inbound_control_ns=duration(
                             intersect(idle_target,readiness["control"])),
                         target_active_draft_idle_actor_input_staging_ns=duration(
                             intersect(idle_target,readiness["setup"])),
                         matched_actor_ready_messages=readiness["count"])
    overlap, example = [], None
    for l,r,d,v in distinct_pairs(draft_stages,verify_stages):
        overlap.append((l,r))
        if example is None or r-l>example["end_ns"]-example["start_ns"]:
            example=dict(start_ns=l,end_ns=r,draft_requests=sorted(d[2]),verify_requests=sorted(v[2]))
    overlap_ns=duration(intervals(overlap))
    counts={g:dict(kernel_active_ns=duration(interval),active_fraction=duration(interval)/window_ns,
                  stage_ns=exclusive(stages[g]),pv_mixed_batch_kernel_ns=duration(merge(mixed_pv[g])),
                  pv_mixed_batch_ranges=len(mixed_batches[g]),
                  observed_batch_width={key:dict(n=len(values),p50=float(np.median(values)),
                                          p95=float(np.percentile(values,95)))
                                          for (gpu,key),values in shapes.items() if gpu==g and values})
            for g,interval in active.items()}
    missing=(set(target)|set(draft)) - counts.keys()
    unknown=sum(v["stage_ns"].get("UNCLASSIFIED",0) for v in counts.values())
    all_time=sum(v["kernel_active_ns"] for v in counts.values())
    fraction=unknown/max(1,all_time)
    if any(sum(x["stage_ns"].values())!=x["kernel_active_ns"] for x in counts.values()):
        errors.append("Stage-exclusive totals do not equal kernel union.")
    aligned=all(abs(x[3]-1.)<=.001 for x in tags)
    valid=bool(gate["passed"] and aligned and not errors and not missing and
               window_ns/requested>=.98 and fraction<=.05 and all_time)
    trials=[]
    by_batch=defaultdict(list)
    for key in trace.calls:
        item=actor_spans(trace,key)
        if item:
            for j,req in enumerate(item["tx"]["ids"]):
                by_batch[item["target_gpu"],item["batch"],req].append((item,j))
    for row in sample:
        lookup={}
        # Pass windows independently of worker launch order. Map each
        # request's physical marks once to its first traced batch.
        for req in (trace.alias(row.get("emitter_id")),trace.alias(row.get("p_id"))):
            if req and trace.requests[req].get("batch_keys") and req in request_intervals:
                g,b,_=trace.requests[req]["batch_keys"][0]
                lookup[g,b,req]=request_intervals[req]
        result,_=request_row(row,trace,by_batch,lookup)
        req=result.get("engine_id")
        if req and control_copies:
            dur=defaultdict(int)
            recorded=0
            for key,marks in control_copies.items():
                ids=trace.tx.get(key,{}).get("ids",())
                if req not in ids or trace.tx[key]["prefill"][ids.index(req)] or key not in trace.packed:
                    continue
                pack=trace.packed[key]
                a,b=pack["copy_enter"],pack["copy_return"]
                if not left<=a<b<=right or len(marks)!=1:
                    continue
                file,d,s,copy=marks[0]
                block=intervals([(a,b)])
                stream=merge(request_streams[req,file,d,s])
                dur["host_blocking_ns"]+=b-a
                dur["raw_control_dma_ns"]+=duration(intersect(copy,block))
                dur["same_cuda_stream_request_kernel_overlap_ns"]+=duration(intersect(stream,block))
                recorded+=1
            if recorded:
                result["marked_pack_control"]=dict(records=recorded,**dur)
        trials.append(result)
    excerpt_start=left if example is None else max(left,example["start_ns"]-30_000_000)
    excerpt_end=min(right,excerpt_start+120_000_000)
    emissions=sum(left<=round(t*1e9)<right for r in cohort["rows"] for t in r["token_times"])
    completed=sum(left<=round(r["done"]*1e9)<right and r["status"]=="OK" for r in cohort["rows"])
    return dict(evidence="QUALIFIED_PHYSICAL_PROFILE" if valid else "DIAGNOSTIC",
                source=str(cohort_path),layout=cohort["layout"],method=cohort["method"],k=cohort["k"],
                workload=cohort["workload"],qps=cohort["qps"],window_ns=window_ns,
                planned_coverage=window_ns/requested,host_clock_scales=[x[3] for x in tags],
                capture_inside_arrivals_fraction=duration(arrival_capture)/window_ns,
                device_active_inside_arrivals_ns={g:duration(intersect(u,arrival_capture))
                                                  for g,u in active.items()},
                clock_gate=aligned,window_committed_tokens=emissions,window_completed=completed,
                full_gate=gate,device_ids=target|draft,target_device_ids=target,draft_device_ids=draft,
                devices=counts,joint=joint if draft else None,unknown_stage_fraction=fraction,
                distinct_draft_verify_overlap_ns=overlap_ns if draft else None,
                overlap_witness=example,
                errors=errors,missing=sorted(missing),host_trace_errors=trace.errors,
                copies=copies,peer_copy_present=any(c["kind"]=="PEER_COPY" for c in copies),
                requests_fully_inside=trials,excerpt_offset_ns=excerpt_start-left,
                actual_excerpt=[s for f,t in zip(files,bundle,strict=True)
                                for s in timeline_segments(t,f.stem,excerpt_start,excerpt_end)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    value=analyze(a.arm)
    with a.out.open("x") as stream:
        json.dump(value,stream,separators=(",", ":"))
    print(value["evidence"],value["layout"],value["joint"],flush=True)


if __name__=="__main__":
    main()
