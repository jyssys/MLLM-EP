"""Measure Phase VIII cost scopes without treating host stalls as DMA."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..sd_pdv_phase4.physical import unpack_native
from ..sd_pdv_phase6.account import Trace, json_lines, request_row, to_ns
from ..sd_pdv_phase6.device import analyze, clocks
from ..sd_pdv_phase6.gates import exact
from ..sd_pdv_phase7.common import fingerprint, origin, read, write
from ..sd_pdv_phase7.communication_accounting import (
    COMMON, EXTRA_HOST, OBSERVED_WAIT, PHYSICAL_ROLE, get_protocol,
    kernel_marks, position_cycles,
)
from .intervals import duration, intersect, partition, subtract, union


EXTRA_GPU={
    "SD8_REMOTE_CONTROL_PACK","SD8_REMOTE_CONTROL_UNPACK","PACK_CONTROL_D2H",
    "PROPOSAL_H2D","PROPOSAL_D2H","FEATURE_PEER_COPY",
    "SD8_REMOTE_FEATURE_VIEW_WRITE","SD8_REMOTE_PEER_PACK",
}
VERIFY={"V"}
TARGET={"P","MIX","AR","SAMPLE","ACCEPT","D_FEATURE","ROLLBACK","KV","POSTPROCESS","SCHED_INPUT"}
DRAFT={"D","D_INIT","D_MIX"}


def ns_to_ms(n):
    return n/1e6 if n is not None else None


def ranges(marks,kinds):
    return union((x,y) for mark in marks if mark["kind"] in kinds for x,y in mark["ranges"])


def matched_shapes(a,b):
    return [(a[k],b[k]) for k in sorted(a.keys()&b.keys()) if a[k]["shape"]==b[k]["shape"]]


def edge_ranges(values):
    return union(interval for x in values for interval in
                 (x["points_ns"][1:3],x["points_ns"][3:5]))


def same_logical_request(r,s,ordinal):
    # The client salts request IDs with the server start. The bank identity
    # and scheduled ordinal must agree. The two engine aliases stay local.
    rid=r.get("id")
    if not rid or rid!=s.get("id") or r.get("prompt_sha256")!=s.get("prompt_sha256"):
        return False
    suffix=f"-{ordinal}-{rid}"
    return all(isinstance(x.get("requested_id"),str) and x["requested_id"].endswith(suffix)
               for x in (r,s))


def extra_activities(folder, lo,hi):
    """Only a recorded correlation with a named remote operation counts."""
    by_req=defaultdict(list)
    plan=read(folder/"plan.json")
    workers={f"gpu{s['gpu']}":s for s in plan["servers"]}
    inventory=Counter()
    for path in sorted(folder.glob("gpu*.csv")):
        tags,*_=clocks(path)
        if not any(m["label"] in EXTRA_GPU for m in tags["ranges"]):
            continue
        captured=unpack_native(path,tags,workers,lo/1e9,hi/1e9)
        records=captured["records"]
        markers=captured["markers"]
        wanted={key:row for key,row in captured["ranges"].items()
                if row["label"] in EXTRA_GPU}
        relevant=np.flatnonzero(np.isin(markers,list(wanted)))
        for key,indices in group_markers(markers,relevant):
            tag=wanted[key]
            roles=(b"K",b"M",b"X") if tag["label"].startswith("SD8_") else (b"M",b"X")
            active=indices[np.isin(records["kind"][indices],roles)]
            if not len(active):
                continue
            shape=tag.get("shape") or {}
            reqs=shape.get("req") or ()
            if not reqs:
                continue
            method=tag["label"]
            times=union(captured["intervals"][active].tolist())
            # Retain the distinct service type. A marked local copy must
            # not masquerade as a resolved NVLink peer-copy endpoint.
            gpu_k=union(captured["intervals"][active[records["kind"][active]==b"K"]].tolist())
            dma=union(captured["intervals"][active[records["kind"][active]!=b"K"]].tolist())
            entry=dict(label=method,ranges=times,kernels=gpu_k,copy=dma,
                       peer_records=int(np.count_nonzero(records["kind"][active]==b"X")),
                       payload_bytes=shape.get("payload_bytes"),
                       lane=shape.get("lane"),tick=shape.get("tick"))
            inventory[method]+=1
            for req in reqs:
                by_req[req].append(entry)
    return by_req,dict(inventory)


def group_markers(markers,indices):
    if not len(indices):
        return
    sorted_indices=indices[np.argsort(markers[indices],kind="stable")]
    keys,starts=np.unique(markers[sorted_indices],return_index=True)
    for k,a,b in zip(keys,starts,np.r_[starts[1:],len(sorted_indices)],strict=True):
        yield int(k),sorted_indices[a:b]


def linked_calls(trace,keyed,req):
    entries=trace.requests.get(req,{}).get("batch_keys",())
    calls=[]
    for gpu,b,_ in entries:
        for call,j in keyed.get((gpu,b,req),()):
            calls.append((call,j))
    return calls


def scheduled_candidate_steps(trace,req):
    """Read the scheduler's uncropped candidate-frame count."""
    count=0
    for gpu,b,j in trace.requests[req].get("batch_keys",()):
        desc=trace.batches[gpu,b]["batch"]
        if not desc["prefill"][j] and desc["candidates"][j]>0:
            count+=1
    return count


def host_regions(calls,sender_waits=None):
    initial=[]
    explicit=[]
    blocking=[]
    initial_block=[]
    actor_queue=[]
    sent_calls=0
    for call,j in calls:
        is_initial=bool(call["tx"]["prefill"][j])
        if is_initial:
            initial.append((call["values"][0],call["values"][-1]))
        else:
            sent_calls+=1
        for a,b,name,_ in call["spans"]:
            if name in EXTRA_HOST:
                explicit.append((a,b))
            if name==OBSERVED_WAIT:
                (initial_block if is_initial else blocking).append((a,b))
            if name=="draft_actor_queue":
                actor_queue.append((a,b))
        if sender_waits and call["k"] in sender_waits:
            # This OBSERVED wait can still cover normal device work.
            target=initial_block if is_initial else blocking
            target.extend(intersect(sender_waits[call["k"]],
                                    [(call["values"][0],call["values"][1])]))
    return dict(initial=union(initial),explicit=union(explicit),
                blocking=union(blocking),initial_block=union(initial_block),
                actor_queue=union(actor_queue),recurrent_calls=sent_calls)


def kv_terms(profile,trace,row,req):
    kv=profile.get("kv_exposed_ns")
    raw=profile.get("kv_backend_service_us")
    if kv is None:
        return None,None,None
    p_ready=(to_ns(row["p_ready"]) if row.get("p_ready") is not None else None)
    stages=[]
    export=profile.get("kv_export_ns")
    if p_ready is not None and export is not None and export<=p_ready:
        stages.append((export,p_ready))
    need,ready=profile.get("kv_need_ns"),profile.get("kv_ready_ns")
    if need is not None and ready is not None:
        stages.append((need,ready))
        targets=[trace.batches[gpu,b]["target_submit"]["t"]
                 for gpu,b,_ in trace.requests.get(req,{}).get("batch_keys",())
                 if "target_submit" in trace.batches[gpu,b]
                 and trace.batches[gpu,b]["target_submit"]["t"]>=ready]
        if targets:
            stages.append((ready,min(targets)))
    return kv,(raw/1000 if raw is not None else None),duration(union(stages)) if stages else None


def subtract_costs(edge_time,common_edge,initial,explicit,tagged,normal):
    # Use the Phase VII rule for the recurrent observation.
    l3=subtract(edge_time,common_edge)
    initial_bound=subtract(subtract(initial,normal),l3)
    taken=union(l3+initial_bound)
    gpu_bound=subtract(subtract(tagged,normal),taken)
    host_bound=subtract(subtract(explicit,normal),union(taken+gpu_bound))
    gross=union(taken+gpu_bound+host_bound)
    identified=subtract(union(explicit+tagged),normal)
    if duration(gross)!=sum(map(duration,(l3,initial_bound,gpu_bound,host_bound))):
        raise ValueError("Extended boundary counted an interval twice.")
    return l3,initial_bound,gpu_bound,host_bound,gross,identified


def read_arm(folder):
    meta=analyze(folder)
    cohort=read(meta["source"])
    trace=Trace.read(folder)
    lo,hi,marks=kernel_marks(folder,cohort,set(meta["draft_device_ids"]),trace)
    proto,keyed=get_protocol(trace)
    tagged,found=extra_activities(folder,lo,hi)
    sender_waits=defaultdict(list)
    phase8_receipt=folder.parent/"phase8_observer.json"
    if phase8_receipt.is_file() and "--peer-control" in read(phase8_receipt)["argv"]:
        for events in sorted(folder.glob("events-*.jsonl")):
            for m in json_lines(events):
                if m["e"]=="sd8_peer_sender_wait":
                    sender_waits[m["lane"],m["tick"]].append((m["t"],m["end"]))
    calls={item["k"]:item for values in keyed.values() for item,_ in values}
    scheduled=np.sort(np.asarray([to_ns(r["scheduled"]) for r in cohort["rows"]]))
    completed=np.sort(np.asarray([to_ns(r["done"]) for r in cohort["rows"] if r["status"]=="OK"]))
    sent=np.sort(np.asarray([v["values"][1] for v in calls.values()]))
    received=np.sort(np.asarray([v["values"][9] for v in calls.values()]))
    queued=np.sort(np.asarray([v["values"][2] for v in calls.values()]))
    dispatched=np.sort(np.asarray([v["values"][3] for v in calls.values()]))
    items={}
    rejected=Counter()
    # The same batch can appear under several request IDs. Keep one
    # description per physical interval when building the blocking context.
    other={}
    for values in marks.values():
        for m in values:
            if m["kind"] in VERIFY|TARGET and m["membership"]:
                k=(m["start"],m["end"],tuple(m["gpus"]),m["kind"])
                other[k]=m
    for ordinal,row in enumerate(cohort["rows"]):
        if row["status"]!="OK":
            rejected["incomplete"]+=1
            continue
        left,right=to_ns(row["scheduled"]),to_ns(row["done"])
        if not (lo<=left<=right<=hi):
            rejected["lifecycle_outside_window"]+=1
            continue
        req=trace.alias(row.get("emitter_id"))
        pref=trace.alias(row.get("p_id"))
        if not req or req not in marks or not row.get("token_times"):
            rejected["missing_request_or_physical_batch"]+=1
            continue
        own=marks[req]+(marks.get(pref,[]) if pref and pref!=req else [])
        profiles={}
        for name,obs in ((req,marks[req]),(pref,marks.get(pref,[]))):
            batches=trace.requests.get(name,{}).get("batch_keys")
            if not batches or not obs:
                continue
            gpu,b,_=batches[0]
            profiles[gpu,b,name]=[(a,b,PHYSICAL_ROLE[m["kind"]])
                        for m in obs if m["kind"] in PHYSICAL_ROLE for a,b in m["ranges"]]
        rr,_=request_row(row,trace,keyed,profiles)
        if not rr["matched"]:
            rejected["request_closure_link_failed"]+=1
            continue
        cycles=position_cycles(marks[req],proto[req],cohort["k"])
        transition=edge_ranges(cycles.values())
        per_call=linked_calls(trace,keyed,req)
        hr=host_regions(per_call,sender_waits)
        pending_at_start=int(np.searchsorted(scheduled,left,side="right")
                             -np.searchsorted(completed,left,side="right"))
        calls_at_send=np.asarray([v["values"][1] for v,_ in per_call])
        ready_at_entry=np.asarray([v["values"][2] for v,_ in per_call])
        outstanding=(np.searchsorted(sent,calls_at_send,side="right")
                     -np.searchsorted(received,calls_at_send,side="right"))
        queue_depth=(np.searchsorted(queued,ready_at_entry,side="right")
                     -np.searchsorted(dispatched,ready_at_entry,side="right"))
        extras=tagged.get(req,())
        normal=ranges(own,VERIFY|TARGET|DRAFT)
        comp_edge=ranges(marks[req],COMMON)
        tagged_all=union(r for x in extras for r in x["ranges"])
        gpu_ops=union(r for x in extras for r in x["kernels"])
        tagged_copy=union(r for x in extras for r in x["copy"])
        # The Phase VI actor encode interval is directly identified only
        # for one message. Keep the same rule as the Phase VII reducer.
        encode=union((a,b) for a,b,k,_ in proto[req]
                     if k=="actor_single_message_result_encode")
        explicit=union(hr["explicit"]+intersect(encode,transition))
        l3,init,gpu_ext,host_ext,l4,identified=subtract_costs(
            transition,comp_edge,hr["initial"],explicit,tagged_all,normal)
        legacy_ceiling=sum(y[e]["noncommon_gap_ceiling_ns"] for y in cycles.values()
                           for e in ("v_to_d","d_to_v"))
        if duration(l3)!=legacy_ceiling:
            rejected["legacy_edge_union_differs"]+=1
        direction={e:ns_to_ms(sum(y[e]["noncommon_gap_ceiling_ns"] for y in cycles.values()))
                   for e in ("v_to_d","d_to_v")} if cycles else {}
        known_gpu=ranges(own,VERIFY|TARGET)
        own_target_gpus={g for m in marks[req] if m["kind"] in VERIFY|TARGET for g in m["gpus"]}
        waiting=union(hr["blocking"]+hr["initial_block"])
        lo_wait,hi_wait=(waiting[0][0],waiting[-1][1]) if waiting else (0,0)
        other_active=union((a,b) for m in other.values()
            if own_target_gpus.intersection(m["gpus"])
            and req not in m["membership"] and pref not in m["membership"]
            and waiting and m["end"]>lo_wait and m["start"]<hi_wait
            for a,b in m["ranges"])
        classes=(("verification_gpu",ranges(own,VERIFY)),
                 ("mixed_target_gpu",ranges(own,{"MIX"})),
                 ("other_common_target_gpu",ranges(own,TARGET-{"MIX"})),
                 ("normal_draft_gpu",ranges(own,DRAFT)),
                 ("tagged_remote_operation",tagged_all),("other_request_target_activity",other_active))
        largest=max(((to_ns(a),to_ns(b)) for a,b in zip(row["token_times"],row["token_times"][1:])
                    if b>a),key=lambda x:x[1]-x[0],default=None)
        burn=intersect(hr["blocking"],[largest]) if largest else []
        first=to_ns(row["token_times"][0])
        kv,raw,ext=kv_terms(rr,trace,row,req)
        spec=row.get("speculative_decoding") or {}
        nr=spec.get("num_spec_steps")
        nd=spec.get("num_draft_tokens")
        na=spec.get("num_accepted_draft_tokens")
        planned_steps=scheduled_candidate_steps(trace,req)
        eligible_cycle_count=max(0,planned_steps-1)
        coverage=len(cycles)/eligible_cycle_count if eligible_cycle_count else None
        if len(cycles)>eligible_cycle_count:
            rejected["cycles_exceed_scheduled_candidate_pairs"]+=1
        end_init=next((x["start"] for x in marks[req] if x["kind"]=="V"),right)
        before_v=[(left,end_init)] if end_init>left else []
        common_draft=intersect(ranges(own,{"D_INIT","D_MIX"}),before_v)
        initial_window=hr["initial"]
        initial_block=hr["initial_block"]
        initial_protocol=intersect(explicit,initial_window)
        initial_staging={
            field:ns_to_ms(duration(intersect(initial_window,union(
                interval for x in extras if x["label"] in labels for interval in x["ranges"]))))
            for field,labels in (
                ("feature_view_write",{"SD8_REMOTE_FEATURE_VIEW_WRITE"}),
                ("peer_pack",{"SD8_REMOTE_PEER_PACK"}),
                ("feature_copy",{"FEATURE_PEER_COPY"}),
            )
            if initial_window and any(x["label"] in labels for x in extras)
        }
        stream=(first,to_ns(row["token_times"][-1]))
        ttft=(left,first)
        request=(left,right)
        sample=dict(ordinal=ordinal,document=fingerprint(origin(row)),
                    input_tokens=row["input_tokens"],output_tokens=len(row["output_ids"]),
                    rounds=nr,proposed_tokens=nd,accepted_tokens=na,
                    acceptance=(na/nd if nd and na is not None else None),
                    acceptance_prefix_histogram=spec.get("acceptance_histogram"),
                    physical_cycles=len(cycles),physical_coverage=coverage,
                    scheduled_candidate_verify_batches=planned_steps,
                    engine_verify_commits=rr["engine_verify_rounds"],
                    scheduled_candidate_pair_denominator=eligible_cycle_count,
                    ttft_ms=ns_to_ms(rr["ttft_ns"]),tpot_ms=rr["tpot_ms"],
                    e2e_ms=ns_to_ms(rr["e2e_ns"]),generation_ms=ns_to_ms(rr["generation_ns"]),
                    burst_gap_p95_ms=rr["p95_burst_ms"],
                    max_positive_burst_ms=ns_to_ms(largest[1]-largest[0]) if largest else None,
                    slo_pass=not rr["slo_failures"],slo_failures=rr["slo_failures"],
                    closure_e2e=rr["closure_e2e"],closure_ttft=rr["closure_ttft"],
                    unattributed_fraction=rr["unclassified_fraction"],
                    kv_raw_service_ms=raw,kv_exposed_ms=ns_to_ms(kv),kv_extended_ms=ns_to_ms(ext),
                    kv_payload_bytes=rr.get("kv_bytes"),
                    kv_exposed_before_first_ms=ns_to_ms(rr["exposed_kv_before_first_ns"]) if kv is not None else None,
                    kv_exposed_in_generation_ms=(
                        ns_to_ms(rr["generation"].get("initial_kv_dependency",0)) if kv is not None else None),
                    dv_narrow_messages_ms=ns_to_ms(rr["dv_remote_protocol_ns"]) if per_call else None,
                    dv_identified_coordination_ms=ns_to_ms(sum(
                        y[e]["identified_remote_ns"] for y in cycles.values() for e in ("v_to_d","d_to_v")))
                                    if cycles and per_call else None,
                    dv_noncompute_boundary_ms=ns_to_ms(duration(l3)) if cycles else None,
                    dv_v_to_d_noncompute_boundary_ms=direction.get("v_to_d"),
                    dv_d_to_v_noncompute_boundary_ms=direction.get("d_to_v"),
                    noncompute_boundary_in_generation_ms=ns_to_ms(duration(intersect(l3,[stream]))) if cycles else None,
                    noncompute_boundary_in_e2e_ms=ns_to_ms(duration(intersect(l3,[request]))) if cycles else None,
                    remote_only_noncommon_gap_ceiling_ms=ns_to_ms(legacy_ceiling) if cycles else None,
                    dv_initial_remote_preparation_ms=ns_to_ms(duration(init)) if initial_window else None,
                    observed_initial_before_first_ms=(
                        ns_to_ms(duration(intersect(initial_window,[(left,first)]))) if initial_window else None),
                    observed_initial_after_first_ms=(
                        ns_to_ms(duration(intersect(initial_window,[(first,right)]))) if initial_window else None),
                    noncompute_initial_before_first_ms=(
                        ns_to_ms(duration(intersect(init,[(left,first)]))) if initial_window else None),
                    noncompute_initial_after_first_ms=(
                        ns_to_ms(duration(intersect(init,[(first,right)]))) if initial_window else None),
                    dv_initial_observed_call_ms=ns_to_ms(duration(initial_window)) if initial_window else None,
                    dv_initial_protocol_ms=ns_to_ms(duration(subtract(initial_protocol,normal))) if initial_window else None,
                    dv_initial_gpu_common_ms=ns_to_ms(duration(intersect(initial_window,normal))) if initial_window else None,
                    dv_initial_local_preparation_ms=ns_to_ms(duration(common_draft)) if common_draft and not per_call else None,
                    normal_initial_draft_gpu_ms=ns_to_ms(duration(common_draft)) if common_draft else None,
                    dv_additional_remote_gpu_work_ms=ns_to_ms(duration(gpu_ext)) if extras else None,
                    remote_tagged_kernel_service_ms=ns_to_ms(duration(gpu_ops)) if gpu_ops else None,
                    remote_tagged_dma_service_ms=ns_to_ms(duration(tagged_copy)) if tagged_copy else None,
                    initial_tagged_staging_ms=initial_staging,
                    tagged_peer_copy_records=sum(v["peer_records"] for v in extras) if extras else None,
                    peer_sender_event_wait_ms=ns_to_ms(rr.get("remote_sender_event_wait_ns")),
                    dv_additional_external_coordination_ms=ns_to_ms(duration(host_ext)) if per_call else None,
                    dv_extended_remote_boundary_ms=ns_to_ms(duration(l4)) if initial_window or cycles and per_call else None,
                    extended_observed_components_ms=(
                        dict(recurrent=ns_to_ms(duration(l3)),initial=ns_to_ms(duration(init)),
                             new_gpu_region=ns_to_ms(duration(gpu_ext)),
                             external_coordination=ns_to_ms(duration(host_ext)))
                        if initial_window or cycles and per_call else None),
                    dv_identified_net_separation_overhead_ms=ns_to_ms(duration(identified)) if per_call else None,
                    identified_outside_recurrent_ms=ns_to_ms(duration(subtract(identified,l3))) if per_call else None,
                    identified_inside_initial_ms=ns_to_ms(duration(intersect(identified,initial_window)))
                                                if initial_window else None,
                    identified_in_ttft_ms=ns_to_ms(duration(intersect(identified,[ttft]))) if per_call else None,
                    identified_in_generation_ms=ns_to_ms(duration(intersect(identified,[stream]))) if per_call else None,
                    identified_in_e2e_ms=ns_to_ms(duration(intersect(identified,[request]))) if per_call else None,
                    extended_boundary_in_e2e_ms=ns_to_ms(duration(intersect(l4,[request]))) if per_call else None,
                    dv_unresolved_boundary_ms=ns_to_ms(duration(subtract(l4,identified))) if per_call else None,
                    initial_feature_bytes=rr.get("initial_draft_feature_bytes"),
                    recurrent_feature_bytes=rr.get("recurrent_v_to_d_feature_bytes"),
                    recurrent_proposal_bytes=rr.get("recurrent_d_to_v_proposal_bytes"),
                    observed_actor_queue_ms=ns_to_ms(duration(hr["actor_queue"])) if per_call else None,
                    admitted_outstanding_at_arrival=pending_at_start,
                    observed_remote_outstanding_at_send_mean=float(np.mean(outstanding)) if per_call else None,
                    observed_actor_queue_depth_at_entry_mean=float(np.mean(queue_depth)) if per_call else None,
                    initial_actor_calls=len(per_call)-hr["recurrent_calls"],
                    recurrent_actor_calls=hr["recurrent_calls"],
                    verify_gpu_ms=ns_to_ms(duration(ranges(own,VERIFY))),
                    other_target_gpu_ms=ns_to_ms(duration(ranges(own,TARGET))),
                    target_gpu_ms=ns_to_ms(duration(known_gpu)),
                    draft_gpu_ms=ns_to_ms(duration(ranges(own,DRAFT))),
                    ttft_components_ms={k:ns_to_ms(v) for k,v in rr["ttft"].items()},
                    e2e_components_ms={k:ns_to_ms(v) for k,v in rr["e2e"].items()},
                    generation_components_ms={k:ns_to_ms(v) for k,v in rr["generation"].items()},
                    recurrent_blocking_ms=ns_to_ms(duration(hr["blocking"])),
                    initial_blocking_ms=ns_to_ms(duration(initial_block)),
                    blocking_components_ms={k:ns_to_ms(v) for k,v in partition(hr["blocking"],classes).items()},
                    initial_blocking_components_ms={k:ns_to_ms(v) for k,v in partition(initial_block,classes).items()},
                    max_burst_blocking_components_ms={k:ns_to_ms(v) for k,v in partition(burn,classes).items()},
                    same_request_ids_linked=bool(req),arrival_since_clip_ms=ns_to_ms(left-lo))
        items[ordinal]=(sample,cycles)
    max_closure={}
    for key in ("closure_e2e","closure_ttft"):
        values=[q[key] for q,_ in items.values()]
        max_closure[key]=(np.quantile(values,[.5,.95]).tolist() if values else None)
    gate=(meta["evidence"]=="QUALIFIED_PHYSICAL_PROFILE"
          and not meta["host_trace_errors"] and not meta["errors"]
          and not rejected["legacy_edge_union_differs"]
          and not rejected["cycles_exceed_scheduled_candidate_pairs"]
          and all(x and x[0]<=.02 and x[1]<=.05 for x in max_closure.values()))
    details={k:meta.get(k) for k in ("source","layout","device_ids","target_device_ids",
                "draft_device_ids","evidence","full_gate",
                "peer_copy_present","window_ns","host_trace_errors","errors","window_completed","devices")}
    details["cohort_contract"]={k:cohort.get(k) for k in ("split","arrival","arrival_seed","warm_output_cap",
                                                          "capture_includes_warmup","source")}
    return cohort,items,dict(details,phase8_gate=gate,closure=max_closure,
                            tagged_inventory=found,eligible_lifecycles=len(items),rejected=dict(rejected))


def compare(local,remote):
    a,aa,ma=read_arm(local)
    b,bb,mb=read_arm(remote)
    equality=exact(a,b)
    same_fields=("method","k","workload","qps")
    if any(a.get(key)!=b.get(key) for key in same_fields):
        raise ValueError("Profile contracts differ.")
    if set(ma["device_ids"])!=set(mb["device_ids"]):
        raise ValueError("Physical GPU budgets differ.")
    arrival_match=False
    if len(a["rows"])==len(b["rows"]) and a["rows"]:
        x=a["rows"][0]["scheduled"]
        y=b["rows"][0]["scheduled"]
        arrival_match=all(abs((r["scheduled"]-x)-(s["scheduled"]-y))<=2e-6
                          for r,s in zip(a["rows"],b["rows"],strict=True))
    equivalent=ma["phase8_gate"] and mb["phase8_gate"] and equality["passed"] and arrival_match
    rows=[]
    matched_edges=[]
    removed=Counter()
    for i in sorted(aa.keys()&bb.keys()):
        u,x=aa[i]
        v,y=bb[i]
        r,s=a["rows"][i],b["rows"][i]
        if not same_logical_request(r,s,i):
            removed["request_or_prompt_identity_differs"]+=1
            continue
        outputs_equal=r["output_ids"]==s["output_ids"]
        compatible=matched_shapes(x,y) if outputs_equal else []
        if not outputs_equal:
            removed["full_output_differs"]+=1
        local_same=sum(e1[t]["noncommon_gap_ceiling_ns"] for e1,_ in compatible
                       for t in ("v_to_d","d_to_v"))
        remote_same=sum(e2[t]["noncommon_gap_ceiling_ns"] for _,e2 in compatible
                        for t in ("v_to_d","d_to_v"))
        evidence=("QUALIFIED_MATCHED_PHYSICAL_EDGES" if compatible
                  else "QUALIFIED_PROFILES_UNMATCHED_BATCH") if equivalent else "DIAGNOSTIC"
        for xedge,yedge in compatible:
            for side,edge in (("local",xedge),("remote",yedge)):
                matched_edges.append(dict(ordinal=i,role=side,evidence=evidence,
                    document=u["document"],context_position=edge["context_position"],
                    committed_progress=edge["committed_progress"],shape=edge["shape"],
                    v_kernel_ms=ns_to_ms(edge["v_kernel_ns"]),d_kernel_ms=ns_to_ms(edge["d_kernel_ns"]),
                    v_to_d_gap_ms=ns_to_ms(edge["v_to_d"]["gap_ns"]),
                    d_to_v_gap_ms=ns_to_ms(edge["d_to_v"]["gap_ns"]),
                    v_to_d_noncompute_ms=ns_to_ms(edge["v_to_d"]["noncommon_gap_ceiling_ns"]),
                    d_to_v_noncompute_ms=ns_to_ms(edge["d_to_v"]["noncommon_gap_ceiling_ns"]),
                    physical_uuids=edge["physical"]))
        dg=v["generation_ms"]-u["generation_ms"]
        de=v["e2e_ms"]-u["e2e_ms"]
        gross=v["dv_noncompute_boundary_ms"]
        net=ns_to_ms(remote_same-local_same) if compatible else None
        ext=v["dv_identified_net_separation_overhead_ms"]
        kv=u["kv_exposed_ms"]
        rows.append(dict(ordinal=i,document=u["document"],evidence=evidence,
            outputs_equal=outputs_equal,same_shape_cycles=len(compatible),
            local_physical_cycles=u["physical_cycles"],remote_physical_cycles=v["physical_cycles"],
            dv_local_noncompute_boundary_ms=u["dv_noncompute_boundary_ms"],
            dv_remote_noncompute_boundary_ms=gross,dv_paired_transition_difference_ms=net,
            kv_raw_service_ms=u["kv_raw_service_ms"],kv_exposed_ms=kv,kv_extended_ms=u["kv_extended_ms"],
            kv_payload_bytes=u["kv_payload_bytes"],
            local_unattributed_fraction=u["unattributed_fraction"],
            remote_unattributed_fraction=v["unattributed_fraction"],
            dv_matched_local_ms=ns_to_ms(local_same) if compatible else None,
            dv_matched_remote_ms=ns_to_ms(remote_same) if compatible else None,
            matched_local_verify_gpu_per_cycle_ms=ns_to_ms(sum(a["v_kernel_ns"] for a,_ in compatible)/len(compatible))
                                     if compatible else None,
            matched_remote_verify_gpu_per_cycle_ms=ns_to_ms(sum(b["v_kernel_ns"] for _,b in compatible)/len(compatible))
                                      if compatible else None,
            delta_ttft_ms=v["ttft_ms"]-u["ttft_ms"],delta_e2e_ms=de,delta_generation_ms=dg,delta_tpot_ms=(
                v["tpot_ms"]-u["tpot_ms"] if u["tpot_ms"] is not None and v["tpot_ms"] is not None else None),
            gross_boundary_to_positive_generation_delta=gross/dg if gross is not None and dg>0 else None,
            matched_transition_to_positive_generation_delta=net/dg if net is not None and dg>0 else None,
            identified_to_positive_generation_delta=ext/dg if ext is not None and dg>0 else None,
            identified_minus_exposed_kv_ms=ext-kv if ext is not None and kv is not None else None,
            local=u,remote=v))
    return dict(scope="PHASE8_PHYSICAL_ACCOUNTING",**{field:a.get(field) for field in same_fields},
                local=ma,remote=mb,full_token_gate=equality,qualified=bool(equivalent),
                matched_schedule_within_2us=arrival_match,
                capacity_scope="serving eligibility and sustainable load scored separately",
                rejected_pairs=dict(removed),pairs=rows,matched_edges=matched_edges)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("local","remote","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    results=compare(a.local,a.remote)
    write(a.out,results)
    print(results["workload"],results["qps"],"qualification",results["qualified"],
          "pairs",len(results["pairs"]),"same-shape pairs",sum(x["same_shape_cycles"]>0 for x in results["pairs"]),
          "arm coverage",results["local"]["eligible_lifecycles"],results["remote"]["eligible_lifecycles"],flush=True)


if __name__=="__main__":
    main()
