"""Join request, scheduler, NIXL and actor observations by ID."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import compare_gate, greedy
from ..sd_pdv_motivation_discovery.serve import bench
from ..sd_pdv_phase3.reporting import reasons
from ..sd_pdv_phase4.region import arrival_key, prompt_key


NANOSECONDS = 10**9
MS = 10**6


def to_ns(x):
    return round(x * NANOSECONDS)


def read(path):
    return json.loads(path.read_bytes())


def json_lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def partition_segments(left, right, spans):
    """Use only one attribution at any instant. Keep gaps and tied overlaps."""
    if right <= left:
        return []
    marks = defaultdict(list)
    marks[left]
    marks[right]
    for a,b,key,priority in spans:
        a,b=max(a,left),min(b,right)
        if a < b:
            marks[a].append(((priority,key),1))
            marks[b].append(((priority,key),-1))
    active, parts = Counter(), []
    start = left
    for t, updates in sorted(marks.items()):
        if t>start:
            if active:
                priority=max(k for k,_ in active)
                keys=[k for (level,k) in active if level==priority]
                name=keys[0] if len(keys)==1 else "overlap_unresolved"
            else:
                name="unattributed"
            if parts and parts[-1][2]==name:
                parts[-1]=(parts[-1][0],t,name)
            else:
                parts.append((start,t,name))
        for key,change in updates:
            active[key]+=change
            if not active[key]:
                del active[key]
        start=t
    return parts


def select_partition(left,right,segments,ends):
    if right<=left:
        return {}
    total=Counter()
    at=bisect_right(ends,left)
    while at<len(segments):
        a,b,name=segments[at]
        if a>=right:
            break
        total[name]+=min(b,right)-max(a,left)
        at+=1
    missing=right-left-sum(total.values())
    if missing:
        total["unattributed"]+=missing
    return dict(total)


def partition(left,right,spans):
    segments=partition_segments(left,right,spans)
    return select_partition(left,right,segments,[r for _,r,_ in segments])


@dataclass
class Trace:
    requests: dict = field(default_factory=lambda:defaultdict(lambda:defaultdict(list)))
    batches: dict = field(default_factory=lambda:defaultdict(dict))
    tx: dict = field(default_factory=dict)
    rx: dict = field(default_factory=dict)
    calls: dict = field(default_factory=dict)
    injected: dict = field(default_factory=dict)
    actors: dict = field(default_factory=dict)
    packed: dict = field(default_factory=dict)
    clocks: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    def put(self, table, key, item):
        if key in table:
            self.errors.append(f"duplicate trace key {key!r}")
        table[key]=item

    def add(self, path):
        last=0
        gpu=None
        for e in json_lines(path):
            if e["i"]!=last+1:
                self.errors.append(f"missing sequence numbers in {path.name}")
            last=e["i"]
            kind=e["e"]
            if kind=="clock":
                self.clocks.append(e)
                gpu=e["gpu"]
            elif kind=="commit":
                for i,req in enumerate(e["ids"]):
                    self.requests[req][kind].append(dict(t=e["t"],gpu=gpu,
                        n=e["committed"][i],candidates=e["candidates"][i],
                        finished=e["finished"][i],kv_export=e["kv_export"][i]))
            elif "req" in e:
                self.requests[e["req"]][kind].append(e | {"gpu":gpu})
            elif kind in ("tx","rx","remote_call","injected","pack"):
                self.put({"tx":self.tx,"rx":self.rx,"remote_call":self.calls,
                          "injected":self.injected,"pack":self.packed}[kind],
                         (e["lane"],e["tick"]),e | {"gpu":gpu})
            elif kind=="actor":
                for j,(lane,tick) in enumerate(zip(e["lanes"],e["ticks"],strict=True)):
                    self.put(self.actors,(lane,tick),(e,j,gpu))
            elif "b" in e:
                self.put(self.batches[gpu,e["b"]],kind,e)
                if kind=="batch":
                    for j,req in enumerate(e["ids"]):
                        self.requests[req]["batch_keys"].append((gpu,e["b"],j))

    @classmethod
    def read(cls, folder):
        trace=cls()
        files=sorted(folder.glob("events-*.jsonl"))
        actor=folder.parent/(folder.name+".actor_events.jsonl")
        if actor.is_file():
            files.append(actor)
        for f in files:
            trace.add(f)
        return trace

    def alias(self, value):
        # The pinned OpenAI server appends a native request suffix to its
        # HTTP completion ID. The full prefix, not sequence position, joins it.
        if not value:
            return None
        if value in self.requests:
            return value
        hit=[req for req in self.requests if req.startswith(value+"-")]
        if len(hit)>1:
            raise ValueError(f"Ambiguous engine request alias {value!r}")
        return hit[0] if hit else None


def actor_spans(trace, key):
    if not (key in trace.calls and key in trace.tx and key in trace.rx and key in trace.actors):
        return None
    call,tx,rx=trace.calls[key],trace.tx[key],trace.rx[key]
    a,j,gpu=trace.actors[key]
    if tx["ids"]!=a["ids"][j] or not a.get("encode") or "submit" not in a:
        return None
    values=[call["t"],tx["t"],a["ready"][j],a["t"],a["submit"],a["submitted"],
            a["encode"][0][0],a["encode"][-1][1],a["end"],rx["t"],call["end"]]
    if any(right<left for left,right in zip(values,values[1:])):
        return None
    proto=[
        (values[0],values[1],"target_pack_or_feature_wait",2),
        (values[1],values[2],"v_to_d_control_protocol",4),
        (values[2],values[3],"draft_actor_queue",4),
        (values[3],values[4],"actor_input_staging",3),
        (values[4],values[7],"draft_execute_or_materialize",3),
        (values[7],values[8],"actor_after_output_ready",2),
        (values[8],values[9],"d_to_v_reply_protocol",4),
        (values[9],values[10],"target_reply_decode_submit",3),
    ]
    pack=trace.packed.get(key)
    if pack is not None:
        sequence=[values[0],pack["t"],pack["copy_enter"],pack["copy_return"],
                  pack["serialize_end"],pack["end"],values[1]]
        if any(b<a for a,b in zip(sequence,sequence[1:])):
            return None
        proto.extend([
            (pack["t"],pack["copy_enter"],"target_control_prepare_host",3),
            (pack["copy_enter"],pack["copy_return"],"target_blocking_cpu_copy_or_prior_gpu",3),
            (pack["copy_return"],pack["end"],"target_control_serialize_host",3),
        ])
    if key in trace.injected:
        extra=trace.injected[key]
        proto.append((extra["t"],extra["end"],"injected_delay",5))
    return dict(k=key,spans=proto,values=values,target_gpu=call["gpu"],draft_gpu=gpu,tx=tx,rx=rx,
                draft_host_submit_ns=values[5]-values[4],
                result_materialize_ns=values[7]-values[6],batch=call["b"],
                sender_event_wait_ns=call.get("sender_event_wait_ns"))


def one(items,event):
    selection=items.get(event,())
    return selection[0] if len(selection)==1 else None


def ordered(spans,left,right,key,priority=1):
    if left is not None and right is not None and right >= left:
        spans.append((left,right,key,priority))


def pack_execution_overlap(pack_spans, device_spans):
    total=0
    overlap=defaultdict(int)
    for a,b,_,_ in pack_spans:
        gauge=partition(a,b,device_spans)
        total+=b-a
        for name,n in gauge.items():
            overlap[name]+=n
    return dict(blocking_host_interval_ns=total,device_overlap_ns=dict(overlap))


def ns_value(item):
    return item["t"] if item is not None else None


def request_row(row, trace, protocol, physical=None):
    main=trace.alias(row.get("emitter_id"))
    pref=trace.alias(row.get("p_id"))
    emitted=trace.requests.get(main,{})
    p_events=trace.requests.get(pref,{}) if pref else emitted
    valid=row["status"]=="OK" and bool(row["token_times"])
    result=dict(id=row["id"],request=row["requested_id"],engine_id=main,prefill_id=pref,valid=valid,
                matched=False,input_tokens=row["input_tokens"],output_tokens=len(row["output_ids"]),
                prompt_sha256=row["prompt_sha256"],output_sha256=sha256(
                    json.dumps(row["output_ids"],separators=(",",":")).encode()).hexdigest())
    if not valid:
        return result, []
    left=to_ns(row["scheduled"])
    first,last=to_ns(row["token_times"][0]),to_ns(row["token_times"][-1])
    end=to_ns(row["done"])
    spans,remote=[],[]
    ordered(spans,left,to_ns(row["sent"]),"client_dispatch")
    p_admit=ns_value(one(p_events,"admit"))
    v_admit=ns_value(one(emitted,"admit"))
    ordered(spans,to_ns(row.get("p_send",row["emitter_send"])),p_admit,"http_admission")
    if pref:
        p_ready=to_ns(row["p_ready"])
        ordered(spans,p_ready,to_ns(row["emitter_send"]),"route_generation")
        ordered(spans,to_ns(row["emitter_send"]),v_admit,"http_admission")
        exports=[x["t"] for x in p_events.get("commit",()) if x.get("kv_export")]
        if len(exports)==1:
            ordered(spans,exports[0],p_ready,"kv_descriptor_delivery")
            result["kv_export_ns"]=exports[0]
    candidate_batches=[]
    verify_submissions=[]
    for req,events in ((pref,p_events),(main,emitted)) if pref else ((main,emitted),):
        targets=[]
        for gpu,b,j in events.get("batch_keys",()):
            batch=trace.batches[gpu,b]
            desc=batch["batch"]
            p=desc["prefill"][j]
            for event in ("target_submit","sample_submit","sample_inner","sample_postprocess",
                          "draft_submit","draft_rollback","context_kv","context_anchor",
                          "placed_draft_host","placed_pack_and_copy_submit"):
                if event in batch:
                    e=batch[event]
                    category=event
                    if event=="target_submit":
                        category="prefill_submit_host" if p else "verify_or_ar_submit_host"
                        targets.append(e["t"])
                        if not p and desc["candidates"][j] and req==main:
                            verify_submissions.append(e["t"])
                    elif event=="draft_submit" and p:
                        category="local_draft_init_submit_host"
                    ordered(spans,e["t"],e["end"],category,
                            0 if event=="sample_submit" else 1 if event=="target_submit" else
                            3 if event=="placed_pack_and_copy_submit" else 2)
            candidate_batches.append((gpu,b,req))
        if targets:
            ready=ns_value(one(events,"kv_scheduler_ready"))
            start=ns_value(one(events,"admit"))
            if ready is None and not events.get("kv_need"):
                ordered(spans,start,min(targets),"initial_ready_to_dispatch")
            elif ready is not None:
                ordered(spans,ready,min(targets),"after_kv_ready_wait")

    kv_start,kv_ready=one(emitted,"kv_need"),one(emitted,"kv_scheduler_ready")
    result.update(kv_need_ns=ns_value(kv_start),kv_ready_ns=ns_value(kv_ready))
    if kv_start and kv_ready and kv_ready["t"]>=kv_start["t"]:
        ordered(spans,kv_start["t"],kv_ready["t"],"initial_kv_dependency",5)
        result["kv_exposed_ns"]=kv_ready["t"]-kv_start["t"]
    if len(emitted.get("kv_raw",()))==1:
        raw=emitted["kv_raw"][0]
        result.update(kv_backend_service_us=raw["duration_us"],kv_backend_post_us=raw["post_us"],
                      kv_bytes=raw["bytes"],kv_descriptor_count=raw["descs"])
    elif emitted.get("kv_raw"):
        result["kv_bytes"]=sum(e["bytes"] for e in emitted["kv_raw"])
        result["kv_handle_count"]=len(emitted["kv_raw"])
    post=one(emitted,"kv_post")
    poll=one(emitted,"kv_device_poll_ready")
    result.update(kv_post_ns=ns_value(post),kv_poll_ns=ns_value(poll))
    if post and poll and post["t"]<=poll["t"]:
        result["kv_post_to_poll_ns"]=poll["t"]-post["t"]

    verify_submissions.sort()
    submit_gaps=[]
    for gpu,b,req in candidate_batches:
        for item,j in protocol.get((gpu,b,req),()):
            # The initial draft handoff can have a larger payload and is not
            # counted in steady-state D/V. Keep its steps under an init label.
            initial=bool(item["tx"]["prefill"][j])
            for l,r,kind,level in item["spans"]:
                name="initial_"+kind if initial else kind
                ordered(spans,l,r,name,level)
            remote.append((item,initial,j))
            ended=item["values"][-1]
            pos=bisect_left(verify_submissions,ended)
            if not initial and pos<len(verify_submissions):
                submit_gaps.append(verify_submissions[pos]-ended)
                ordered(spans,ended,verify_submissions[pos],"proposal_return_to_verify_submit",1)
        for l,r,stage in (physical or {}).get((gpu,b,req),()):
            ordered(spans,l,r,stage,6)

    pack_spans=[(l,r,name,priority) for item,initial,_ in remote if not initial
                for l,r,name,priority in item["spans"] if name=="target_blocking_cpu_copy_or_prior_gpu"]
    if pack_spans and physical:
        device_spans=[s for s in spans if s[3]==6 and s[2] in
                      {"prefill_kernel","verify_kernel","target_mixed_kernel","ar_kernel","sampling_kernel"}]
        result["pack_kernel_overlap"]=pack_execution_overlap(pack_spans,device_spans)

    commits=sorted((e for e in emitted.get("commit",()) if e["n"]),key=lambda x:x["t"])
    if commits:
        ordered(spans,commits[0]["t"],first,"first_token_delivery",1)
        ordered(spans,commits[-1]["t"],last,"last_token_delivery",1)
        result["engine_first_commit_ns"]=commits[0]["t"]
        result["engine_last_commit_ns"]=commits[-1]["t"]
    ordered(spans,last,end,"finish_delivery",2)
    timeline=partition_segments(left,end,spans)
    cutoffs=[r for _,r,_ in timeline]
    e2e=select_partition(left,end,timeline,cutoffs)
    ttft=select_partition(left,first,timeline,cutoffs)
    generation=select_partition(first,last,timeline,cutoffs)
    vk=[item for item,init,_ in remote if not init]
    known_event_wait=[x["sender_event_wait_ns"] for x in vk if x["sender_event_wait_ns"] is not None]
    if len(known_event_wait)==len(vk) and vk:
        result["remote_sender_event_wait_ns"]=sum(known_event_wait)
    payload=[]
    for item,initial,j in remote:
        tokens=sum(item["tx"]["tokens"])
        feature=item["tx"]["feature_bytes"]
        participants=len(item["tx"]["ids"])
        reply=item["rx"]["reply_bytes"]
        if tokens and feature % tokens==0 and reply % participants==0:
            payload.append((initial,feature//tokens*item["tx"]["tokens"][j],reply//participants))
    if remote and len(payload)==len(remote):
        result.update(
            recurrent_v_to_d_feature_bytes=sum(a for init,a,b in payload if not init),
            recurrent_d_to_v_proposal_bytes=sum(b for init,a,b in payload if not init),
            initial_draft_feature_bytes=sum(a for init,a,b in payload if init),
            initial_draft_proposal_bytes=sum(b for init,a,b in payload if init))
    unresolved=sum(e2e.get(k,0) for k in ("unattributed","overlap_unresolved"))
    strict_names=("v_to_d_control_protocol","d_to_v_reply_protocol")
    stage_names=("actor_input_staging","target_reply_decode_submit")
    metrics=bench.request_metrics(row)
    detailed=row.get("speculative_decoding")
    if detailed:
        result["acceptance_receipt"]={k:detailed.get(k) for k in (
            "num_spec_steps","num_draft_tokens","num_accepted_draft_tokens",
            "draft_acceptance_rate","mean_acceptance_length","acceptance_histogram")}
    gaps=[(b-a,a,b) for a,b in zip(row["token_times"],row["token_times"][1:]) if b>a]
    burst_partition={}
    if gaps:
        _,a,b=max(gaps)
        burst_partition=select_partition(to_ns(a),to_ns(b),timeline,cutoffs)
    result.update(matched=bool(main and v_admit and commits and
                   sum(x["n"] for x in commits)==len(row["output_ids"]) and
                   v_admit>=to_ns(row["emitter_send"]) and commits[0]["t"]<=first),
                  ttft_ns=first-left,e2e_ns=end-left,generation_ns=last-first,
                  first_visible_ns=first,last_visible_ns=last,last_complete_ns=end,
                  arrival_ns=left,actual_send_ns=to_ns(row["sent"]),
                  exposed_kv_before_first_ns=ttft.get("initial_kv_dependency",0),
                  exposed_kv_after_first_ns=e2e.get("initial_kv_dependency",0)-
                               ttft.get("initial_kv_dependency",0),
                  tpot_ms=metrics["tpot_ms"],
                  p95_burst_ms=bench.percentile(metrics["positive_delivery_gaps_ms"],.95),
                  slo_failures=sorted(reasons(row)),largest_burst_ns=burst_partition,
                  rounds=len(vk),engine_verify_rounds=sum(x["candidates"]>0 for x in commits),
                  committed_from_verify=sum(x["n"] for x in commits if x["candidates"]>0),
                  matched_engine_tokens=sum(x["n"] for x in commits),
                  remote_observed_calls=len(remote),actor_first_ready_ns=min(
                      (item["values"][2] for item,_,_ in remote),default=None),
                  matched_proposal_return_to_verify_submit=len(submit_gaps),
                  p95_proposal_return_to_verify_submit_ns=bench.percentile(submit_gaps,.95),
                  v_to_d_exposed_ns=e2e.get(strict_names[0],0),
                  d_to_v_exposed_ns=e2e.get(strict_names[1],0),
                  dv_remote_protocol_ns=sum(e2e.get(k,0) for k in strict_names),
                  dv_stream_protocol_ns=sum(generation.get(k,0) for k in strict_names),
                  dv_staging_unresolved_ns=sum(e2e.get(k,0) for k in stage_names),
                  e2e=e2e,ttft=ttft,generation=generation,
                  unclassified_fraction=unresolved/max(1,end-left),
                  closure_e2e=abs(sum(e2e.values())/MS-metrics["e2e_ms"])/max(1.,metrics["e2e_ms"]),
                  closure_ttft=abs(sum(ttft.values())/MS-metrics["ttft_ms"])/max(1.,metrics["ttft_ms"]))
    rounds=[]
    for a,b in zip(commits,commits[1:]):
        interval=select_partition(a["t"],b["t"],timeline,cutoffs)
        rounds.append(dict(req=row["requested_id"],start_ns=a["t"],end_ns=b["t"],
                           candidate_tokens=b["candidates"],committed=b["n"],components_ns=interval))
    return result,rounds


def qualified_cohort(folder, part):
    active=read(part)
    match=[part.with_name(part.name.removesuffix("_1.json")+f"_{i}.json") for i in (0,2)]
    before,after=map(read,match)
    if any(not c.get("summary") for c in (before,active,after)):
        return active,dict(passed=False,reason="incomplete cohort")
    prompt_match=len({prompt_key(x) for x in (before,active,after)})==1
    arrival_match=len({arrival_key(x) for x in (before,active,after)})==1
    finished=all(x["summary"]["offered"]==x["summary"]["completed"] for x in (before,active,after))
    try:
        result=compare_gate(before,active,after)
    except (ValueError,TypeError) as exc:
        return active,dict(passed=False,reason=str(exc))
    result.update(prompt_match=prompt_match,arrival_match=arrival_match,complete=finished)
    if prompt_match:
        result["active_before_exact"]=greedy(active,before)["exact"]
        result["active_after_exact"]=greedy(active,after)["exact"]
        result["clean_exact"]=greedy(before,after)["exact"]
    result["passed"] &= prompt_match and arrival_match and finished
    if not active.get("host_observer"):
        marks=sorted(folder.glob("gpu*.ranges.json"))
        result["physical_no_record_loss"]=(bool(marks) and
             all(read(f).get("status")==0 for f in marks))
        result["passed"] &= result["physical_no_record_loss"]
    return active,result


def examine(folder, include_rounds=False):
    trace=Trace.read(folder)
    by_batch=defaultdict(list)
    rejected=0
    for key in set(trace.calls)|set(trace.tx)|set(trace.rx)|set(trace.actors):
        item=actor_spans(trace,key)
        if item is None:
            rejected+=1
            continue
        for j,req in enumerate(item["tx"]["ids"]):
            by_batch[item["target_gpu"],item["batch"],req].append((item,j))
    results,rounds=[],[]
    for part in sorted(folder.glob("0*_1.json")):
        active,gate=qualified_cohort(folder,part)
        rows, rds=[],[]
        for row in active["rows"]:
            result, timeline=request_row(row,trace,by_batch)
            rows.append(result)
            if include_rounds:
                rds.extend(timeline)
        seen=sum(x["matched"] for x in rows)
        interval_errors=[x["closure_e2e"] for x in rows if x.get("matched")]
        ttft_errors=[x["closure_ttft"] for x in rows if x.get("matched")]
        gate.update(clock_ok=not trace.errors and all(c["clock"]=="CLOCK_MONOTONIC" for c in trace.clocks),
                    stream_matched=seen,offered=len(rows),ambiguous_actor_rounds=rejected,
                    kv_matched=sum("kv_exposed_ns" in x for x in rows),
                    kv_backend_matched=sum("kv_backend_service_us" in x for x in rows),
                    e2e_closure_p50=bench.percentile(interval_errors,.5),
                    e2e_closure_p95=bench.percentile(interval_errors,.95),
                    ttft_closure_p50=bench.percentile(ttft_errors,.5),
                    ttft_closure_p95=bench.percentile(ttft_errors,.95),
                    residual_fraction_p95=bench.percentile(
                        [x["unclassified_fraction"] for x in rows if x.get("matched")],.95))
        gate["valid_request_accounting"]=bool(gate["passed"] and gate["clock_ok"] and
                   active.get("host_observer") and seen==len(rows) and seen and not rejected
                   and max(gate["e2e_closure_p50"],gate["ttft_closure_p50"])<=.02
                   and max(gate["e2e_closure_p95"],gate["ttft_closure_p95"])<=.05)
        results.append(dict(source=str(part),method=active["method"],k=active["k"],
                            layout=active["layout"],workload=active["workload"],qps=active["qps"],
                            prompt_order_sha256=prompt_key(active),arrival_sha256=arrival_key(active),
                            gate=gate,rows=rows))
        rounds.extend(rds)
    return results,rounds,trace.errors


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--rounds",action="store_true")
    a=p.parse_args()
    data,rounds,errors=examine(a.arm,a.rounds)
    with a.out.open("x") as stream:
        json.dump(dict(cohorts=data,errors=errors,
                       **({"rounds":rounds} if a.rounds else {})),stream,separators=(",", ":"))
    for c in data:
        print(c["layout"],c["workload"],c["qps"],c["gate"])


if __name__=="__main__":
    main()
