"""Account for exposed, recurrent D/V edges after physical completion."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..sd_pdv_phase2.activity import merge, span
from ..sd_pdv_phase4.physical import unpack_native
from ..sd_pdv_phase6.account import Trace, actor_spans, partition, request_row
from ..sd_pdv_phase6.device import analyze, clocks
from ..sd_pdv_phase6.gates import exact
from .common import fingerprint, origin, read, write


EXTRA_HOST=frozenset(("v_to_d_control_protocol","d_to_v_reply_protocol",
                      "target_control_prepare_host","target_control_serialize_host",
                      "target_reply_decode_submit","actor_single_message_result_encode"))
COMMON=frozenset(("SAMPLE","ACCEPT","D_FEATURE","ROLLBACK","POSTPROCESS","SCHED_INPUT","KV"))
OBSERVED_WAIT="target_blocking_cpu_copy_or_prior_gpu"
PHYSICAL_ROLE={"P":"prefill_kernel","V":"verify_kernel","D":"draft_kernel",
               "D_MIX":"draft_mixed_kernel","D_INIT":"draft_init_kernel",
               "MIX":"target_mixed_kernel","AR":"ar_kernel","SAMPLE":"sampling_kernel",
               "ACCEPT":"sampling_kernel","ROLLBACK":"rollback_kernel",
               "D_FEATURE":"draft_feature_kernel","KV":"kv_kernel",
               "POSTPROCESS":"state_update_kernel","SCHED_INPUT":"input_prepare_kernel"}


def host_launches(trace):
    events=defaultdict(list)
    types={"target_submit":"TARGET","sample_inner":"SAMPLE",
           "sample_postprocess":"POSTPROCESS","draft_rollback":"ROLLBACK"}
    for (gpu,_),b in trace.batches.items():
        desc=b.get("batch")
        if not desc:
            continue
        for event,kind in types.items():
            if event in b:
                item=b[event]
                events[gpu,kind].append((item["t"],item["end"],desc))
                if kind=="SAMPLE":
                    events[gpu,"ACCEPT"].append((item["t"],item["end"],desc))
    return {key:([x[0] for x in sorted(values,key=lambda x:x[0])],
                 sorted(values,key=lambda x:x[0])) for key,values in events.items()}


def launch_match(marks,gpu,kind,start,end):
    keys,values=marks.get((gpu,kind),([],[]))
    i=bisect_right(keys,start)-1
    if i>=0 and start<=end<=values[i][1]:
        return values[i][2]
    return None


def kernel_marks(folder, cohort, draft_uuids, trace):
    files=sorted(folder.glob("gpu*.csv"))
    cl=[clocks(f) for f in files]
    lo=max(round(cohort["window"][0]*1e9),max(x[1] for x in cl))
    hi=min(round(cohort["window"][1]*1e9),min(x[2] for x in cl))
    workers={f"gpu{s['gpu']}":s for s in read(folder/"plan.json")["servers"]}
    host=host_launches(trace)
    by_req=defaultdict(list)
    for file,(tag,_,_,_) in zip(files,cl,strict=True):
        x=unpack_native(file,tag,workers,lo/1e9,hi/1e9)
        records=x["records"]
        part=np.flatnonzero((records["kind"]==b"K") & (x["markers"]>0))
        order=np.argsort(x["markers"][part],kind="stable")
        part=part[order]
        ids,items=np.unique(x["markers"][part],return_index=True)
        cuts=np.r_[items,len(part)]
        for index,key in enumerate(ids):
            match=part[cuts[index]:cuts[index+1]]
            mark=x["ranges"].get(int(key),{})
            shape=mark.get("shape") or {}
            raw_kind=mark["label"]
            gpu=workers.get(file.stem,{}).get("gpu")
            launch=launch_match(host,gpu,raw_kind,mark.get("start_ns",0),mark.get("end_ns",0))
            req=shape.get("req", ()) or (launch["ids"] if launch else ())
            if not req:
                continue
            if launch and list(req)!=launch["ids"]:
                launch=None
            kind=raw_kind
            if kind=="TARGET":
                kind=shape.get("stage","UNCLASSIFIED")
            if kind not in {"P","V","D","D_MIX","D_INIT","MIX","AR"}|COMMON:
                continue
            gpus={x["mapping"].get(int(d)) for d in records["device"][match]}
            if draft_uuids and kind in {"D","D_MIX","D_INIT"} and not gpus <= draft_uuids:
                continue
            intervals=merge([x["intervals"][match]])
            a,b=int(intervals[0,0]),int(intervals[-1,1])
            tokens=tuple(sorted(shape.get("tokens") or ()))
            value=dict(start=a,end=b,ns=int(span(intervals)),kind=kind,
                       batch=len(req),tokens=tokens,membership=tuple(req),
                       ranges=intervals.tolist(),gpus=sorted(str(d) for d in gpus))
            for name in req:
                idx=req.index(name)
                extra=(dict(position=launch["position"][idx],nv=launch["candidates"][idx],
                            prefill=launch["prefill"][idx]) if launch else {})
                by_req[name].append(value|extra)
    for values in by_req.values():
        values.sort(key=lambda x:(x["start"],x["end"]))
    return lo,hi,by_req


def get_protocol(trace):
    table=defaultdict(list)
    keyed=defaultdict(list)
    for key in trace.calls:
        p=actor_spans(trace,key)
        if p is None:
            continue
        for j,req in enumerate(p["tx"]["ids"]):
            keyed[p["target_gpu"],p["batch"],req].append((p,j))
            if not p["tx"]["prefill"][j]:
                table[req].extend(p["spans"])
                actor=trace.actors[key][0]
                if len(actor["lanes"])==1 and len(actor["encode"])==1:
                    lo,hi=actor["encode"][0]
                    table[req].append((lo,hi,"actor_single_message_result_encode",4))
    return table,keyed


def edge(left,right,aspects,proto):
    a,b=left["end"],right["start"]
    if b<a:
        return None
    observe=[]
    for x in aspects:
        if x["kind"] in COMMON:
            observe.extend((l,r,"common_gpu_"+x["kind"].lower(),9) for l,r in x["ranges"])
    # Higher priority gives same-request common work precedence. Remote-only
    # markers count only inside the post-completion interval, never before it.
    observe.extend((l,r,name,4) for l,r,name,_ in proto if name in EXTRA_HOST)
    observe.extend((l,r,name,3) for l,r,name,_ in proto if name==OBSERVED_WAIT)
    totals=partition(a,b,observe)
    common=sum(v for k,v in totals.items() if k.startswith("common_gpu_"))
    identifiable=sum(v for k,v in totals.items() if k in EXTRA_HOST)
    ceiling=b-a-common
    if not 0<=identifiable<=ceiling<=b-a:
        raise ValueError("The exposed accounting intervals do not close.")
    return dict(gap_ns=b-a,common_gpu_ns=common,identified_remote_ns=identifiable,
                noncommon_gap_ceiling_ns=ceiling,remaining_blocking_ns=totals.get(OBSERVED_WAIT,0),
                unresolved_ns=ceiling-identifiable,components_ns=totals)


def cycles(events,proto,expected):
    # Mixed marks keep the iteration order. They cannot establish a pure
    # post-V boundary. Check the full lifecycle before assigning round indices.
    v=[x for x in events if x["kind"] in {"V","MIX"}]
    if len(v)!=expected:
        return None
    d=[x for x in events if x["kind"] in {"D","D_MIX","D_INIT"}]
    found=[]
    for i,(left,right) in enumerate(zip(v,v[1:])):
        draft=[x for x in d if left["end"]<=x["start"]<right["start"]]
        if left["kind"]!="V" or right["kind"]!="V" or len(draft)!=1 or draft[0]["kind"]!="D":
            found.append(None)
            continue
        middle=draft[0]
        u=edge(left,middle,events,proto)
        z=edge(middle,right,events,proto)
        if not u or not z:
            found.append(None)
            continue
        shape=[(x["batch"],list(x["tokens"])) for x in (left,middle,right)]
        found.append(dict(round=i,v_to_d=u,d_to_v=z,shape=shape,
                          v_kernel_ns=left["ns"],d_kernel_ns=middle["ns"],
                          points_ns=[left["start"],left["end"],middle["start"],middle["end"],
                                     right["start"]],physical=[x["gpus"] for x in (left,middle,right)]))
    return found


def position_cycles(events,proto,k):
    # The scheduler marks a real committed context position before Verify.
    # Prefill or ordinary AR frames interrupt the sequence. The initial PD
    # boundary can introduce a proposal with no accepted Draft tokens.
    targets=[x for x in events if x["kind"] in {"P","V","MIX","AR"} and "position" in x]
    d=[x for x in events if x["kind"] in {"D","D_MIX","D_INIT"}]
    found={}
    for left,right in zip(targets,targets[1:]):
        if (left["kind"]!="V" or right["kind"]!="V" or left["prefill"] or right["prefill"]
                or min(left["nv"],right["nv"])<=0):
            continue
        progress=right["position"]-left["position"]
        if not 1<=progress<=k+1:
            continue
        draft=[x for x in d if left["end"]<=x["start"]<right["start"]]
        if len(draft)!=1 or draft[0]["kind"]!="D":
            continue
        middle=draft[0]
        u=edge(left,middle,events,proto)
        z=edge(middle,right,events,proto)
        if u is None or z is None:
            continue
        key=(left["position"],right["position"],left["nv"],right["nv"])
        if key in found:
            raise ValueError("A physical request has duplicate qualified positions.")
        shape=[(x["batch"],list(x["tokens"])) for x in (left,middle,right)]
        found[key]=dict(v_to_d=u,d_to_v=z,shape=shape,context_position=left["position"],
                        next_position=right["position"],committed_progress=progress,
                        v_kernel_ns=left["ns"],d_kernel_ns=middle["ns"],
                        points_ns=[left["start"],left["end"],middle["start"],middle["end"],
                                   right["start"]],physical=[x["gpus"] for x in (left,middle,right)])
    return found


def lifecycle(folder):
    stats=analyze(folder)
    data=read(stats["source"])
    trace=Trace.read(folder)
    lo,hi,marks=kernel_marks(folder,data,set(stats["draft_device_ids"]),trace)
    proto,keyed=get_protocol(trace)
    items={}
    errors=Counter()
    for i, row in enumerate(data["rows"]):
        if row["status"]!="OK" or not (lo<=round(row["scheduled"]*1e9) and
                                      round(row["done"]*1e9)<=hi):
            continue
        req=trace.alias(row.get("emitter_id"))
        spec=row.get("speculative_decoding") or {}
        if not req or not spec.get("num_spec_steps"):
            errors["Missing request link or round counter"]+=1
            continue
        overlay={}
        for name in (trace.alias(row.get("p_id")),req):
            keys=trace.requests.get(name,{}).get("batch_keys")
            if keys and name in marks:
                gpu,batch,_=keys[0]
                overlay[gpu,batch,name]=[(l,r,PHYSICAL_ROLE[x["kind"]])
                    for x in marks[name] for l,r in x["ranges"] if x["kind"] in PHYSICAL_ROLE]
        request,_=request_row(row,trace,keyed,overlay)
        blocking=np.asarray([(l,r) for l,r,n,_ in proto[req] if n==OBSERVED_WAIT],
                            dtype=np.int64).reshape(-1,2)
        request["observed_remote_blocking_ns"]=int(span(merge([blocking]))) if len(blocking) else 0
        items[i]=dict(profile=request,row=row,cycles=cycles(marks[req],proto[req],spec["num_spec_steps"]),
                      position=position_cycles(marks[req],proto[req],data["k"]))
        if items[i]["cycles"] is None:
            errors["Verify count does not match request counters"]+=1
    keep={k:stats[k] for k in ("source","layout","evidence","full_gate","device_ids",
                              "peer_copy_present","window_ns","host_trace_errors","errors")}
    keep["physical_exposure_counts"]=Counter(c["kind"] for c in stats["copies"])
    keep["request_join_failures"]=dict(errors)
    keep["request_coverage"]=len(items)
    keep["raw_copy_summary"]=stats["copies"]
    for name in ("closure_e2e","closure_ttft","unclassified_fraction"):
        keep[name]=summary([x["profile"][name] for x in items.values() if name in x["profile"]])
    return keep, data, items


def summary(values):
    if not values:
        return None
    return dict(zip(("p50","p95","p99"),
                    [float(q) for q in np.quantile(list(values),(.50,.95,.99))], strict=True))


def compare(local,remote,matching="same-round"):
    lp,a,rows1=lifecycle(local)
    rp,b,rows2=lifecycle(remote)
    same=exact(a,b)
    records=[]
    per_request=[]
    request_only=[]
    rejections=Counter()
    for i in sorted(set(rows1) & set(rows2)):
        v1,v2=rows1[i],rows2[i]
        r1,r2=v1["row"],v2["row"]
        if r1["output_ids"]!=r2["output_ids"]:
            rejections["Output differs"]+=1
            continue
        s1,s2=r1["speculative_decoding"],r2["speculative_decoding"]
        fields=("num_spec_steps","num_draft_tokens","num_accepted_draft_tokens",
                "per_step_accepted","per_step_drafted")
        full_same=all(s1.get(s)==s2.get(s) for s in fields)
        if matching=="same-round" and not full_same:
            rejections["Proposals or accepted prefix differs"]+=1
            continue
        if len(s1.get("per_step_accepted") or []) != s1["num_spec_steps"]:
            rejections["Per-round acceptance is unobserved"]+=1
            continue
        profile1,profile2=v1["profile"],v2["profile"]
        if not (profile1["matched"] and profile2["matched"]):
            rejections["Engine and client boundary do not close"]+=1
            continue
        c1,c2=v1["cycles"],v2["cycles"]
        if matching=="position":
            keys=set(v1["position"]) & set(v2["position"])
            if not keys:
                rejections["No matched committed positions"]+=1
            pairs=[(v1["position"][key],v2["position"][key]) for key in sorted(keys)]
        else:
            if not c1 or not c2 or len(c1)!=len(c2):
                rejections["No identical complete round index"]+=1
                continue
            pairs=zip(c1,c2,strict=True)
        local_gap, remote_gap, identifiable, ceiling, n=0,0,0,0,0
        full_remote=list(v2["position"].values())
        identifiable_all=sum(y["v_to_d"]["identified_remote_ns"]+y["d_to_v"]["identified_remote_ns"]
                             for y in full_remote)
        ceiling_all=sum(y["v_to_d"]["noncommon_gap_ceiling_ns"]+y["d_to_v"]["noncommon_gap_ceiling_ns"]
                        for y in full_remote)
        for x,y in pairs:
            if x is None or y is None:
                rejections["Mixed or missing GPU boundary"]+=1
                continue
            if x["shape"]!=y["shape"]:
                rejections["Batch shape differs"]+=1
                continue
            local_gap+=x["v_to_d"]["gap_ns"]+x["d_to_v"]["gap_ns"]
            remote_gap+=y["v_to_d"]["gap_ns"]+y["d_to_v"]["gap_ns"]
            identifiable+=y["v_to_d"]["identified_remote_ns"]+y["d_to_v"]["identified_remote_ns"]
            ceiling+=y["v_to_d"]["noncommon_gap_ceiling_ns"]+y["d_to_v"]["noncommon_gap_ceiling_ns"]
            n+=1
            records.append(dict(prompt=r1["prompt_sha256"],ordinal=i,local=x,remote=y,
                                whole_request_round_counts_match=full_same,
                                accepted=s1["per_step_accepted"][x["round"]]
                                  if matching=="same-round" else None))
        if not n and not full_remote:
            continue
        def e2e(row):
            return (row["done"]-row["scheduled"])*1000
        generation=(r2["token_times"][-1]-r2["token_times"][0])*1000
        kv=profile1.get("kv_exposed_ns")
        physical_in_pack=profile2.get("pack_kernel_overlap",{}).get("device_overlap_ns") or {}
        target_in_pack=sum(v for cat,v in physical_in_pack.items() if cat in (
                          "prefill_kernel","verify_kernel","target_mixed_kernel","ar_kernel","sampling_kernel"))
        denom=max(s1["num_spec_steps"],s2["num_spec_steps"])-1
        # A request can have qualified physical traces but no common batch
        # shape. Keep its descriptive resource boundaries out of the paired
        # edge estimate; zero matched cycles is not zero coordination.
        group=per_request if n else request_only
        group.append(dict(ordinal=i,prompt=r1["prompt_sha256"],document_hash=fingerprint(origin(r1)),
                                coverage=n/max(1,denom),matched_cycles=n,counter_cycles=denom,
                                local_gap_ms=local_gap/1e6 if n else None,
                                remote_gap_ms=remote_gap/1e6 if n else None,
                                identified_ms=identifiable/1e6 if n else None,
                                noncommon_gap_ceiling_ms=ceiling/1e6 if n else None,
                                pair_gap_difference_ms=(remote_gap-local_gap)/1e6 if n else None,
                                kv_exposed_ms=kv/1e6 if kv is not None else None,
                                kv_backend_ms=profile1.get("kv_backend_service_us",0)/1000
                                    if "kv_backend_service_us" in profile1 else None,
                                narrow_messages_ms=profile2["dv_remote_protocol_ns"]/1e6,
                                unresolved_blocking_ms=profile2["e2e"].get(OBSERVED_WAIT,0)/1e6,
                                observed_blocking_ms=profile2["observed_remote_blocking_ns"]/1e6,
                                verified_target_kernel_overlap_with_blocking_ms=target_in_pack/1e6,
                                remote_edge_coverage=len(full_remote)/max(1,s2["num_spec_steps"]-1),
                                remote_only_identified_ms=identifiable_all/1e6,
                                remote_only_noncommon_gap_ceiling_ms=ceiling_all/1e6,
                                remote_only_noncommon_gap_ceiling_generation_share=
                                    ceiling_all/max(1,generation*1e6),
                                remote_only_identified_generation_share=identifiable_all/max(1,generation*1e6),
                                initial_draft_feature_bytes=profile2.get("initial_draft_feature_bytes"),
                                identified_generation_share=identifiable/max(1,generation*1e6) if n else None,
                                remote_generation_ms=generation,remote_e2e_ms=e2e(r2),
                                local_e2e_ms=e2e(r1),output=len(r1["output_ids"])))
    gate=(same["passed"] and lp["evidence"]==rp["evidence"]=="QUALIFIED_PHYSICAL_PROFILE"
          and not lp["host_trace_errors"] and not rp["host_trace_errors"]
          and all(x[s] is not None and x[s]["p50"]<=.02 and x[s]["p95"]<=.05
                  for s in ("closure_e2e","closure_ttft") for x in (lp,rp)))
    eligible=("QUALIFIED_MATCHED_PHYSICAL_EDGES" if gate and records else "DIAGNOSTIC_PHYSICAL_EDGES")
    return dict(evidence=eligible, method=a["method"],k=a["k"],qps=a["qps"],workload=a["workload"],
                local=lp,remote=rp,full_token_gate=same,rejected=dict(rejections),
                request_only_evidence=("QUALIFIED_PROFILES_UNMATCHED_BATCH" if gate
                                       else "DIAGNOSTIC_UNMATCHED_BATCH"),
                request_only_stats={key:summary([r[key] for r in request_only if r[key] is not None])
                                    for key in ("output","kv_exposed_ms","kv_backend_ms",
                                                "narrow_messages_ms","remote_only_identified_ms",
                                                "observed_blocking_ms","remote_edge_coverage",
                                                "remote_only_identified_generation_share",
                                                "remote_only_noncommon_gap_ceiling_ms")},
                request_only=request_only,
                timing_scope="Only matched pure GPU edges. A partial sum is not a complete request.",
                matching=matching,
                pair_scope=("Same Verify and Draft batch shapes. Other request context can differ. "
                            "Position mode matches committed positions and proposal counts, not proposal IDs."),
                observed_request_stats={key:summary([r[key] for r in per_request if r[key] is not None]) for key in (
                    "local_gap_ms","remote_gap_ms","identified_ms","noncommon_gap_ceiling_ms",
                    "pair_gap_difference_ms","coverage","kv_exposed_ms","kv_backend_ms",
                    "narrow_messages_ms","unresolved_blocking_ms","observed_blocking_ms",
                    "verified_target_kernel_overlap_with_blocking_ms",
                    "identified_generation_share",
                    "remote_edge_coverage","remote_only_identified_ms",
                    "remote_only_noncommon_gap_ceiling_ms",
                    "remote_only_noncommon_gap_ceiling_generation_share",
                    "remote_only_identified_generation_share")},
                complete_matched_cycles=len(records), requests=per_request, edges=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local",type=Path,required=True)
    p.add_argument("--remote",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--matching",choices=("same-round","position"),default="same-round")
    a=p.parse_args()
    r=compare(a.local,a.remote,a.matching)
    write(a.out,r,compact=True)
    print(r["evidence"],"requests",len(r["requests"]),"cycles",r["complete_matched_cycles"],
          "excluded",r["rejected"],flush=True)


if __name__=="__main__":
    main()
