"""Join request, packed-frame and CUPTI records without treating a gap as DMA."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from bisect import bisect_right
from math import ceil
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..sd_pdv_motivation_discovery.serve import bench
from ..sd_pdv_phase2.activity import merge as device_merge, span as device_span
from ..sd_pdv_phase4.physical import unpack_native
from ..sd_pdv_phase6.account import Trace, json_lines, qualified_cohort, request_row, to_ns
from ..sd_pdv_phase6.device import clocks
from ..sd_pdv_phase7.common import fingerprint, origin, read, write
from ..sd_pdv_phase7 import communication_accounting as physical
from ..sd_pdv_phase7.communication_accounting import COMMON, PHYSICAL_ROLE, kernel_marks, position_cycles
from ..sd_pdv_phase8.accounting import TARGET, DRAFT, ranges, scheduled_candidate_steps, group_markers
from ..sd_pdv_phase8.intervals import duration, intersect, partition, subtract, union
from .nixl_dma import audit as audit_nixl_peer
from .nsight_peer import reduce as inspect_peer


FIELDS = ("target_kv", "draft_kv", "kv_unsplit", "initial_features", "repeated_features",
          "proposals", "embedding_requests", "embedding_vectors", "control")
DIRECTIONS = ("initial_kv", "initial_p_to_d", "v_to_d", "d_to_v", "additional_embedding",
              "other_exclusive", "unclassified")
COSTS = ("data_movement", "packing", "startup", "host_coordination", "synchronization",
         "receiver_readiness", "remote_computation", "unclassified")
TAGS = {"UM_PACK", "UM_VD_COPY", "UM_DV_COPY", "UM_EMBED_LOOKUP", "UM_EMBED_STAGE"}
NORMAL = TARGET | DRAFT | COMMON | {"V"}


def slo_met(row,ttft,tpot,e2e,burst,*,streaming):
    ft,pt,gap=(2000,10,100) if streaming else (5000,33,150)
    return bool(row["status"]=="OK" and row.get("sse_done") and row.get("finish_reason") in ("stop","length")
                and ttft is not None and ttft<=ft and tpot is not None and tpot<=pt
                and e2e<=5000+33*row["expected_output_tokens"] and burst is not None and burst<=gap)


def packed_frame(frame, j):
    """Assign tensor rows exactly; split shared control and alignment by membership."""
    n = len(frame["ids"])
    tokens = sum(frame["tokens"])
    state = Counter()
    state["packed_total"] = frame["packed_bytes"] / n
    state["proposals"] = frame["proposal_bytes"] / n
    other = frame["packed_bytes"] - sum(v["bytes"] for v in frame["fields"].values())
    if other < 0:
        raise ValueError("The actual frame is shorter than its fields")
    for name, field in frame["fields"].items():
        size, shape = field["bytes"], field["shape"]
        if name.startswith("aux") or name == "final":
            channel = "initial_features" if frame["prefill"][j] else "repeated_features"
            if not shape or shape[0] < tokens or size % shape[0]:
                raise ValueError(f"Unknown feature row layout: {name} {shape}")
            pitch = size // shape[0]
            state[channel] += pitch * frame["tokens"][j]
            other += pitch * (shape[0] - tokens)
        elif name == "embedding_bonus":
            if shape[0] != n or size % n:
                raise ValueError("The embedding frame is not one row per member")
            state["embedding_vectors"] += size // n
        else:
            other += size
    state["control"] = other / n
    return state


def packets(folder):
    path = folder / "unified_packets.jsonl"
    if not path.is_file():
        return {}, {}
    table = defaultdict(list)
    frames = {}
    for f in json_lines(path):
        if f["step"] in frames:
            raise ValueError("A packed frame was logged twice")
        frames[f["step"]] = f
        for j, name in enumerate(f["ids"]):
            table[name].append((f, j))
    return table, frames


def activities(files, workers, lo, hi):
    """Only record peer activity with an identified source and destination."""
    per_request = defaultdict(list)
    inventory = Counter()
    faults = []
    per_device = defaultdict(list)
    for path in files:
        bundle = unpack_native(path, clocks(path)[0], workers, lo/1e9, hi/1e9)
        if bundle["invalid"] or bundle["faults"]:
            faults.append(path.name)
        rows = bundle["records"]
        kinds = rows["kind"]
        markers = bundle["markers"]
        for device,uuid in bundle["mapping"].items():
            select=(rows["device"]==device)&(kinds==b"K")
            if select.any():
                per_device[uuid].append(bundle["intervals"][select])
        inventory.update({f"raw_{k.decode()}":int(n) for k,n in
                          zip(*np.unique(kinds, return_counts=True),strict=True)})
        tags = {k:v for k,v in bundle["ranges"].items() if v["label"] in TAGS}
        inventory.update(f"marked_{v['label']}" for v in tags.values())
        valid = np.flatnonzero(np.isin(markers,list(tags)))
        for key, idx in group_markers(markers,valid):
            marker = tags[key]
            payload = marker.get("shape") or {}
            label = marker["label"]
            local = idx[np.isin(kinds[idx],[b"K",b"M"])]
            worker=workers[path.stem]
            expected=(worker.get("uuid"),worker.get("draft_uuid"))
            if label=="UM_DV_COPY":
                expected=expected[::-1]
            peers = [int(i) for i in idx if kinds[i] == b"X"
                     and bundle["mapping"].get(int(rows[i]["graph"]) >> 16)
                     and bundle["mapping"].get(int(rows[i]["graph"]) & 65535)
                     and (bundle["mapping"].get(int(rows[i]["graph"]) >> 16),
                          bundle["mapping"].get(int(rows[i]["graph"]) & 65535))==expected]
            if label in {"UM_VD_COPY", "UM_DV_COPY"}:
                local = []
            if label == "UM_EMBED_LOOKUP":
                local = idx[kinds[idx] == b"K"]
            one = dict(label=label,step=payload.get("step"),size=payload.get("payload_bytes"),
                       local=union(bundle["intervals"][local].tolist()),
                       peer=union(bundle["intervals"][peers].tolist()),
                       peer_count=len(peers),
                       peer_bytes=int(rows["extra"][peers].sum()) if peers else 0,
                       wait_enqueues=int(np.count_nonzero((kinds[idx]==b"S")&(rows["extra"][idx]==2))))
            inventory["linked_"+label] += len(local)+len(peers)
            for req in payload.get("req",()):
                per_request[req].append(one)
    fractions={uuid:float(device_span(device_merge(parts))/(hi-lo)) for uuid,parts in per_device.items()}
    return per_request, dict(inventory), faults, fractions


def exact_scope(parts, keys):
    return {k:parts.get("unresolved" if k=="unclassified" else k) for k in keys}


def cut(block, entries):
    return subtract(union(entries),block)


def before_next_target(trace, req, ready):
    starts = [trace.batches[g,b]["target_submit"]["t"]
              for g,b,_ in trace.requests[req]["batch_keys"]
              if "target_submit" in trace.batches[g,b]]
    if ready is None:
        return []
    ends = [x for x in starts if x>=ready]
    return [(ready,min(ends))] if ends else []


def kv_split(folder, method):
    profiles = list(folder.glob("sd13-role-*.profile1.json"))
    if not profiles:
        profiles = [p for p in folder.glob("sd13-role-*.json") if ".profile" not in p.name]
    tensors = [x for path in profiles for x in read(path).get("backing_tensors",())]
    layouts = {(int(x["block_stride"]),tuple(x["layers"])) for x in tensors}
    if len(layouts)!=1:
        return None
    stride,layers = next(iter(layouts))
    expected = {"dflash":5,"eagle3":1}.get(method)
    if stride and expected and tuple(layers)==tuple(
            f"model.layers.{i}.self_attn.attn" for i in range(36+expected)):
        return stride,36,expected
    return None


def kv_observation(folder, row, trace, req, rr, normal, layout, dma=None):
    export,need,ready = (rr.get(k) for k in ("kv_export_ns","kv_need_ns","kv_ready_ns"))
    receives = list(trace.requests[req].get("kv_raw",()))
    if None in (export,need,ready) or not receives or row.get("p_ready") is None:
        return None
    previous = [(export,to_ns(row["p_ready"])),(need,ready)] + before_next_target(trace,req,ready)
    legacy = union(previous)
    boundary = subtract(legacy,normal)
    sender = union([(export,to_ns(row["p_ready"]))])
    poll = rr.get("kv_poll_ns")
    readiness = union(before_next_target(trace,req,ready)+([(poll,ready)] if poll else []))
    post_api = union((e["t"],e["end"]) for e in trace.requests[req].get("kv_post",()))
    total = sum(x["bytes"] for x in receives)
    full=bool(dma and dma["prompt_sha256"]==row["prompt_sha256"] and dma["device_copy_bytes"]==total)
    peer=[]
    if full:
        anchor=dma["copy_anchor_host_ns"]
        peer=[(a+anchor,b+anchor) for a,b in dma["relative_copy_ranges_ns"]]
    # READ service is distinct from the observed peer-copy union. Assign copies first
    # so a concurrent host call is not counted as a second contribution.
    directions = exact_scope(partition(boundary,[("initial_kv",boundary)]),DIRECTIONS)
    costs = exact_scope(partition(boundary,[("data_movement",peer),("host_coordination",post_api),
                                           ("receiver_readiness",readiness)]),COSTS)
    data = dict.fromkeys(FIELDS,0.)
    data["kv_unsplit"] = total
    data["target_kv"] = data["draft_kv"] = None
    if layout:
        stride,nt,nd = layout
        if total % (stride*(nt+nd))==0:
            data.update(target_kv=total//(nt+nd)*nt,draft_kv=total//(nt+nd)*nd,kv_unsplit=0.)
    data["control"] = None
    counts = dict(initial_handoff=1, p_to_d=0, v_to_d=0, d_to_v=0, embedding_requests=0,
                  coalesced_embedding_fields=0, logical=1, nixl_read=len(receives),
                  peer_submits=0, transport_share=len(receives),physical_experienced=dma["copy_count"] if full else None,
                  physical_share=dma["copy_count"] if full else None,blocking=None,
                  descriptors=sum(x["descs"] for x in receives))
    return dict(bytes=data, counts=counts, expanded_ns=duration(boundary), direction=directions,
                cost=costs, previous_expanded_ns=duration(legacy), exposed_kv_ns=ready-need,
                kv_service_ns=sum(round(1000*x["duration_us"]) for x in receives),
                kv_post_ns=sum(round(1000*x["post_us"]) for x in receives),
                kv_descriptor_span_ns=duration(intersect(boundary,sender)),
                physical_copy_ns=duration(intersect(boundary,peer)) if full else None,
                physical_copy_bytes=total if full else None,physical_complete=full,
                physical_copy_service_ns=duration(peer) if full else None,
                physical_copy_share_bytes=total if full else None,
                pure_cycles=None, linked_cycles=None, observed_dependencies=None,
                boundary_ranges=boundary, copy_ranges=peer, coord_ranges=post_api,
                readiness_ranges=readiness, lookup_ranges=[], zoom=None)


def match_device_edges(marks):
    """Match adjacent target submissions; include mixed frames separately from Phase VIII."""
    targets = [m for m in marks if m["kind"] in {"P","MIX","V","AR"} and "position" in m]
    drafts = [m for m in marks if m["kind"] in DRAFT]
    starts = [m["start"] for m in drafts]
    edges = defaultdict(list)
    linked = []
    for j,left in enumerate(targets):
        right = targets[j+1] if j+1<len(targets) else None
        i = bisect_right(starts,left["end"]-1)
        if i>=len(drafts):
            continue
        middle = drafts[i]
        if right is not None and middle["start"]>=right["start"]:
            continue
        phase = "initial_p_to_d" if left.get("prefill") else "v_to_d"
        edges[phase].append((left["end"],middle["start"]))
        if right is not None and middle["end"]<=right["start"]:
            edges["d_to_v"].append((middle["end"],right["start"]))
            linked.append((left,middle,right))
    return {k:union(v) for k,v in edges.items()},linked


def pv_observation(row, trace, req, marks, normal, frames, acts, k, packet_waits):
    if not frames:
        return None
    data = dict.fromkeys(FIELDS,0.)
    counts = Counter(dict(initial_handoff=0, p_to_d=0, v_to_d=0, d_to_v=0, embedding_requests=0,
                          coalesced_embedding_fields=0, logical=0, nixl_read=0, peer_submits=0,
                          transport_share=0.,pv_to_d_submit_share=0.,d_to_pv_submit_share=0.))
    sender = []
    for f,j in frames:
        for name,size in packed_frame(f,j).items():
            data[name] = data.get(name,0)+size
        init = bool(f["prefill"][j])
        counts["p_to_d" if init else "v_to_d"] += 1
        counts["d_to_v"] += int(f["proposal_bytes"]>0)
        counts["transport_share"] += (1+int(f["proposal_bytes"]>0))/len(f["ids"])
        counts["pv_to_d_submit_share"] += 1/len(f["ids"])
        counts["d_to_pv_submit_share"] += int(f["proposal_bytes"]>0)/len(f["ids"])
        counts["coalesced_embedding_fields"] += int("embedding_bonus" in f["fields"])
        sender.append((f["copy_enter_ns"],f["copy_return_ns"]))
    observed = len(frames)+counts["d_to_v"]
    counts = dict(counts) | dict(logical=observed,peer_submits=observed,blocking=None,descriptors=None)
    # A host submit interval is observable. It is not a proved startup, synchronization or DMA.
    edges,linked = match_device_edges(marks)
    active_pairs=max(1,counts["d_to_v"]-1)
    if len(linked)<ceil(.95*active_pairs):
        return None
    pure = position_cycles(marks,[],k)
    init = edges.get("initial_p_to_d",[])
    v_d,d_v = (edges.get(name,[]) for name in ("v_to_d","d_to_v"))
    stage = union(a for x in acts if x["label"]=="UM_EMBED_STAGE" for a in x["local"])
    pack = union([a for x in acts if x["label"]=="UM_PACK" for a in x["local"]]+stage)
    lookup = union(a for x in acts if x["label"]=="UM_EMBED_LOOKUP" for a in x["local"])
    peer = union(a for x in acts for a in x["peer"])
    explicit = union(pack+lookup+peer)
    request_lifetime = [(to_ns(row["scheduled"]),to_ns(row["done"]))]
    boundary = intersect(cut(normal,init+v_d+d_v+explicit),request_lifetime)
    initial_prefix = union((x[0]["end"],x[1]["start"]) for x in linked if x[0].get("prefill"))
    direction = exact_scope(partition(boundary,[("additional_embedding",union(lookup+stage)),
        ("initial_p_to_d",union(init+initial_prefix)),("v_to_d",v_d),("d_to_v",d_v),
        ("other_exclusive",explicit)]),DIRECTIONS)
    costs = exact_scope(partition(boundary,[("data_movement",peer),("packing",pack),
        ("remote_computation",lookup),("host_coordination",union(sender))]),COSTS)
    copies = [x for x in acts if x["peer_count"]]
    cover = {(x["step"],x["label"]) for x in copies}
    full = all((f["step"],"UM_VD_COPY") in cover and
               (not f["proposal_bytes"] or (f["step"],"UM_DV_COPY") in cover) for f,_ in frames)
    counts["physical_experienced"] = sum(x["peer_count"] for x in copies) if full else None
    wait_keys=[f"{f['step']}:{label}" for f,_ in frames for label in ("UM_VD_COPY","UM_DV_COPY")
               if label=="UM_VD_COPY" or f["proposal_bytes"]]
    counts["cuda_stream_wait_submissions"]=(sum(packet_waits[k] for k in wait_keys)
        if full and all(k in packet_waits for k in wait_keys) else None)
    frame_size = {f["step"]:len(f["ids"]) for f,_ in frames}
    counts["physical_share"] = (sum(x["peer_count"]/frame_size[x["step"]] for x in copies
                                if x["step"] in frame_size) if full else None)
    data["participating_full_packed_bytes"] = sum(f["packed_bytes"] for f,_ in frames)
    data["participating_full_proposal_bytes"] = sum(f["proposal_bytes"] for f,_ in frames)
    legacy = union(a for pair in pure.values() for a in
                   (pair["points_ns"][1:3],pair["points_ns"][3:5]))
    if not copies:
        costs["data_movement"]=None
    zoom = None
    if pure:
        sample = next(iter(pure.values()))
        zoom = sample["points_ns"]
    return dict(bytes=data, counts=dict(counts), expanded_ns=duration(boundary),
                direction=direction,cost=costs,previous_recurrent_ns=duration(
                    subtract(legacy,ranges(marks,COMMON))),
                pure_cycles=len(pure),linked_cycles=len(linked),physical_complete=full,
                linked_frame_fraction=len(linked)/active_pairs,
                physical_copy_ns=duration(intersect(boundary,peer)) if full else None,
                physical_copy_service_ns=duration(peer) if full else None,
                physical_copy_bytes=sum(x["peer_bytes"] for x in copies) if full else None,
                physical_copy_share_bytes=(sum(x["peer_bytes"]/frame_size[x["step"]] for x in copies
                                               if x["step"] in frame_size) if full else None),
                exposed_kv_ns=None,kv_service_ns=None,
                boundary_ranges=boundary,copy_ranges=peer,coord_ranges=union(sender),
                readiness_ranges=[],lookup_ranges=lookup,zoom=zoom,
                annotated_copy_events=[(x["label"],x["peer_bytes"],x["peer_count"],a,b)
                                       for x in copies for a,b in x["peer"]])


def timeline(row, marks, workers, observation):
    by_uuid = {s["uuid"]:s["gpu"] for s in workers.values()}
    by_uuid.update({s["draft_uuid"]:s["draft_physical_gpu"] for s in workers.values()
                    if s.get("draft_uuid")})
    zero = to_ns(row["scheduled"])
    events = []
    for m in marks:
        if m["kind"] in {"P","MIX","V","D","D_MIX","D_INIT","D_FEATURE","KV"}:
            for a,b in m["ranges"]:
                for gpu in m["gpus"]:
                    if gpu in by_uuid:
                        events.append((by_uuid[gpu],m["kind"],a-zero,b-zero))
    for field,label in (("boundary_ranges","BOUNDARY"),("copy_ranges","PEER_COPY"),
                        ("coord_ranges","HOST_SPAN"),("readiness_ranges","READINESS"),
                        ("lookup_ranges","EMBED_LOOKUP")):
        events.extend((None,label,a-zero,b-zero) for a,b in observation[field])
    return dict(zero_ns=zero,events=events,zoom_ns=[x-zero for x in observation["zoom"]]
                if observation.get("zoom") else None,done_ns=to_ns(row["done"])-zero,
                copy_annotations=[(k,n,c,a-zero,b-zero)
                                  for k,n,c,a,b in observation.get("annotated_copy_events",())])


def analyze(folder, arm):
    cell, = folder.glob("0*_1.json")
    cohort, gate = qualified_cohort(folder,cell)
    if "window" not in cohort:
        if not cohort.get("host_observer") or not (folder/"nsight_normalization.json").is_file():
            raise ValueError("The run has no physical capture window")
        cohort=cohort|dict(window=[min(x["scheduled"] for x in cohort["rows"]),
                                  max(x["done"] for x in cohort["rows"])])
    files = sorted(folder.glob("gpu*.csv"))
    plan = read(folder/"plan.json")
    workers = {f"gpu{s['gpu']}":s for s in plan["servers"]}
    trace = Trace.read(folder)
    draft_uuids = {s["draft_uuid"] for s in workers.values() if s.get("draft_uuid")}
    if arm=="a" and len(workers)==2:
        draft_uuids.add(plan["servers"][1]["uuid"])
    def compute_owner(path,tags,layout,lo,hi):
        # A host scope can submit to both GPUs. Keep its actual compute owner,
        # rather than classifying all kernels or discarding a whole graph.
        x = unpack_native(path,tags,layout,lo,hi)
        worker = workers[path.stem]
        if "draft_uuid" in worker:
            relevant={label:np.array([m for m,v in x["ranges"].items()
                                      if v["label"] in labels],dtype=np.int64)
                      for label,labels in (("target",{"TARGET","SAMPLE","ACCEPT","ROLLBACK","POSTPROCESS","SCHED_INPUT"}),
                                           ("draft",DRAFT|{"D_FEATURE"}))}
            misplaced=np.zeros(len(x["records"]),dtype=bool)
            for role,uid in (("target",worker["uuid"]),("draft",worker["draft_uuid"])):
                devices=[d for d,val in x["mapping"].items() if val==uid]
                misplaced |= (~np.isin(x["records"]["device"],devices) &
                               np.isin(x["markers"],relevant[role]))
            x["markers"][misplaced]=0
        return x

    with patch.object(physical,"unpack_native",compute_owner):
        lo,hi,marks = kernel_marks(folder,cohort,draft_uuids,trace)
    packet_table, frame_table = packets(folder)
    sql=folder.parent.parent/f"{folder.parent.name}.peer.sqlite"
    packet_waits=(inspect_peer(sql.resolve())["packet_wait_submissions"]
                  if sql.is_file() and arm!="a" else {})
    dma={}
    dma_summary=None
    if arm=="a" and sql.is_file():
        native=audit_nixl_peer(sql,folder)
        if native["trace_valid"]:
            dma={r["ordinal"]:r for r in native.pop("rows")}
        dma_summary={k:v for k,v in native.items() if k!="rows"}
    tagged, activity_inventory, faults, fractions = activities(files,workers,lo,hi)
    rejected = Counter()
    samples, timelines = {}, {}
    layout = kv_split(folder,cohort["method"]) if arm=="a" else None
    for ordinal,row in enumerate(cohort["rows"]):
        if row["status"]!="OK" or not row["token_times"] or not (
                lo<=to_ns(row["scheduled"])<to_ns(row["done"])<=hi):
            rejected["incomplete_or_outside_window"] += 1
            continue
        req = trace.alias(row.get("emitter_id"))
        pref = trace.alias(row.get("p_id"))
        if not req or req not in marks:
            rejected["no_GPU_request_marks"] += 1
            continue
        combined = sorted(marks[req]+(marks.get(pref,[]) if pref and req!=pref else []),
                          key=lambda m:m["start"])
        profiles = {}
        for name in {req,pref}-{None}:
            batch = trace.requests[name].get("batch_keys",())
            if marks.get(name) and batch:
                g,b,_ = batch[0]
                profiles[g,b,name]=[(a,b,PHYSICAL_ROLE[m["kind"]]) for m in marks[name]
                                  if m["kind"] in PHYSICAL_ROLE for a,b in m["ranges"]]
        rr,_ = request_row(row,trace,{},profiles)
        if not rr["matched"]:
            rejected["engine_request_join_failed"] += 1
            continue
        normal = ranges(combined,NORMAL)
        measured = (kv_observation(folder,row,trace,req,rr,normal,layout,dma.get(ordinal))
                    if arm=="a" else pv_observation(row,trace,req,marks[req],normal,
                           packet_table.get(req,()),tagged.get(req,()),cohort["k"],packet_waits))
        if measured is None:
            rejected["missing_boundary_anchors"] += 1
            continue
        dig = sha256(",".join(map(str,row["output_ids"])).encode()).hexdigest()
        spec = row.get("speculative_decoding") or {}
        rounds = spec.get("num_spec_steps")
        p = spec.get("num_draft_tokens")
        a = spec.get("num_accepted_draft_tokens")
        if len(timelines)<12:
            if arm=="a":
                local_rounds=position_cycles(marks[req],[],cohort["k"])
                if local_rounds:
                    measured["zoom"]=next(iter(local_rounds.values()))["points_ns"]
            timelines[str(ordinal)]=timeline(row,combined,workers,measured)
        for key in ("boundary_ranges","copy_ranges","coord_ranges","readiness_ranges","lookup_ranges",
                    "zoom","annotated_copy_events"):
            measured.pop(key,None)
        s = dict(ordinal=ordinal,request=row["id"],prompt_sha256=row["prompt_sha256"],
                 document=fingerprint(origin(row)),output_sha256=dig,finish_reason=row.get("finish_reason"),
                 input_tokens=row["input_tokens"],output_tokens=len(row["output_ids"]),
                 scheduled_offset_ns=to_ns(row["scheduled"]-cohort["zero"]),
                 qps=cohort["qps"],method=cohort["method"],k=cohort["k"],
                 round_count=rounds,proposed_tokens=p,accepted_tokens=a,
                 acceptance=a/p if p and a is not None else None,
                 candidate_batches=scheduled_candidate_steps(trace,req),
                 engine_rounds=rr["engine_verify_rounds"],matched=True,
                 ttft_ms=rr["ttft_ns"]/1e6,tpot_ms=rr["tpot_ms"],e2e_ms=rr["e2e_ns"]/1e6,
                 burst_gap_p95_ms=rr["p95_burst_ms"],closure=max(rr["closure_e2e"],rr["closure_ttft"]))
        for name in ("streaming","conventional"):
            s[name+"_met"] = slo_met(row,s["ttft_ms"],s["tpot_ms"],s["e2e_ms"],s["burst_gap_p95_ms"],
                                      streaming=name=="streaming")
        samples[str(ordinal)] = s | measured
    close = [s["closure"] for s in samples.values()]
    gate.update(trace_valid=not trace.errors and not faults and bool(trace.clocks) and
                all(x["clock"]=="CLOCK_MONOTONIC" for x in trace.clocks),
                closure_median=float(np.median(close)) if close else None,
                closure_p95=float(np.quantile(close,.95)) if close else None,
                n=len(samples),rejected=dict(rejected))
    gate["passed"] = bool(gate["passed"] and gate["trace_valid"] and close
                          and gate["closure_median"]<=.02 and gate["closure_p95"]<=.05)
    return dict(arm=arm,raw=str(folder),case=cohort["workload"],pair=sorted(
        {s["gpu"] for s in workers.values()}|{s["draft_physical_gpu"] for s in workers.values()
                                             if "draft_physical_gpu" in s}),
        bank_sha256=cohort.get("manifest_sha256"),split=cohort["split"],qps=cohort["qps"],
        method=cohort["method"],k=cohort["k"],summary=cohort["summary"],
        observer_gate=gate,samples=samples, activity_inventory=activity_inventory,
        clock_window_ns=[lo,hi], packet_count=len(frame_table),kv_layout=layout,timelines=timelines,
        kernel_active_fraction_by_uuid=fractions,nixl_copy_audit=dma_summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("arm",choices="abc")
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    write(args.out,analyze(args.folder,args.arm),compact=True)


if __name__=="__main__":
    main()
