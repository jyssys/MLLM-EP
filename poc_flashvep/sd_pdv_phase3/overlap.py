"""Measure actual cross-request Draft/Verify kernel overlap on distinct UUIDs."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..sd_pdv_motivation_discovery.analyze import read
from ..sd_pdv_phase2.activity import intersects, merge, span, timeline_segments, unpack
from ..sd_pdv_phase2.review import measured_window, write_json


TARGET_STAGES={"P","V","MIX","AR"}
DRAFT_STAGES={"D","D_MIX","D_INIT","D_FEATURE"}


def physical_stage(label, device, target, draft):
    if device == target and label in DRAFT_STAGES:
        return "D_STAGING"
    if device == draft and label in TARGET_STAGES:
        return "CROSS_DEVICE_UNCLASSIFIED"
    return label


def stage_intervals(data, expected_uuid, label, source):
    local = next((idx for idx, uuid in data["mapping"].items()
                  if uuid == expected_uuid), None)
    if local is None or label not in data["names"]:
        return []
    rows = data["records"]
    keep = np.flatnonzero((rows["kind"] == b"K") & (rows["device"] == local)
                          & (data["labels"] == data["names"].index(label)))
    indices = keep[np.argsort(data["markers"][keep])]
    out = []
    for group in np.split(indices, 1+np.flatnonzero(np.diff(data["markers"][indices]))):
        if not len(group):
            continue
        marker = int(data["markers"][group[0]])
        shape = data["ranges"][marker].get("shape") or {}
        req = frozenset(shape.get("req", []))
        out.extend((int(l), int(r), req, marker, source)
                   for l, r in merge([data["intervals"][group]]))
    return out


def distinct_pairs(drafts, verifies):
    """Yield intersections with nonempty, disjoint request sets."""
    active = defaultdict(list)
    for stage, row in sorted(
        [("D", x) for x in drafts] + [("V", x) for x in verifies],
        key=lambda pair: pair[1][0],
    ):
        left, right, request_ids, _, _ = row
        other = "V" if stage == "D" else "D"
        active[other] = [x for x in active[other] if x[1] > left]
        if request_ids:
            for candidate in active[other]:
                if candidate[2] and not (request_ids & candidate[2]):
                    yield (left, min(right, candidate[1]),
                           row if stage == "D" else candidate,
                           candidate if stage == "D" else row)
        active[stage] = [x for x in active[stage] if x[1] > left]
        active[stage].append(row)


def compact_native_excerpt(cross):
    segments=cross["short_actual_timeline"]
    width=16_000_000
    stages={"P","D","V"}
    unique=[]
    for start in range(0,350_000_000-width+1,4_000_000):
        chosen=[s for s in segments if s["end_ns"]>start and s["start_ns"]<start+width]
        work={s["stage"] for s in chosen}&stages
        unique.append((len(work),len({s["gpu"] for s in chosen}),len(chosen),start,chosen))
    _,_,_,start,chosen=max(unique,key=lambda row:row[:3])
    return dict(offset_from_window_ns=cross["excerpt_offset_ns"]+start,
                duration_ns=width,
                segments=[s | dict(start_ns=max(s["start_ns"],start)-start,
                                   end_ns=min(s["end_ns"],start+width)-start) for s in chosen])


def measure(path):
    out = measured_window(path)
    profile = read(sorted(path.glob("0*_*.json"))[1])
    files = sorted(path.glob("gpu*.csv"))
    tags = [read(f.with_suffix(".ranges.json")) for f in files]
    left, right = profile["window"]
    left = max(left, max(tag["clock_start"][1]/1e9 for tag in tags))
    right = min(right, min(tag["clock_end"][1]/1e9 for tag in tags))
    workers = read(path/"plan.json")["servers"]
    unique = {(s["uuid"], s["draft_uuid"]) for s in workers if "draft_uuid" in s}
    if len(unique) != 1:
        cross=out.get("cross_device") or {}
        if cross.get("short_actual_timeline") and all(w["role"] in ("p","d") for w in workers):
            out["actual_excerpt"]=compact_native_excerpt(cross)
        return out
    target, draft = unique.pop()
    if target == draft:
        raise ValueError("The trace plan did not separate the Target and Draft devices")
    # A host range can enclose preparation on the other GPU. Preserve this
    # time, but do not infer a second Target forward or remote Draft work.
    for device in (target,draft):
        counts=out["devices"][device]["active_ns"]
        stages=out["stage_exclusive_ns"]
        for label,amount in list(counts.items()):
            revised=physical_stage(label,device,target,draft)
            if revised!=label and amount:
                counts[label]=0
                counts[revised]=counts.get(revised,0)+amount
                stages[label]-=amount
                stages[revised]=stages.get(revised,0)+amount
    for role in ("P","D","V"):
        out["physical_shares"][role] = out["stage_exclusive_ns"].get(role,0)/out["exclusive_gpu_ns"]
    drafts, verifies, traces = [], [], []
    for f in files:
        data = unpack(f, left, right)
        traces.append((f.stem, data))
        drafts.extend(stage_intervals(data, draft, "D", f.stem))
        verifies.extend(stage_intervals(data, target, "V", f.stem))
    intersections, pairs, example = [], set(), None
    for l, r, d, v in distinct_pairs(drafts, verifies):
        intersections.append((l, r))
        pairs.add((d[3], d[4], v[3], v[4]))
        if example is None or r-l > example["end_ns"]-example["start_ns"]:
            example = dict(start_ns=l, end_ns=r, draft_requests=sorted(d[2]),
                           verify_requests=sorted(v[2]), draft_range=d[3], verify_range=v[3],
                           draft_source=d[4], verify_source=v[4])
    d_active, v_active, overlap = [
        span(merge([np.asarray([(x[0], x[1]) for x in rows], dtype="i8").reshape(-1, 2)]))
        for rows in (drafts, verifies, intersections)
    ]
    out["distinct_request_overlap"] = dict(
        target_uuid=target, draft_uuid=draft, window_ns=round((right-left)*1e9),
        draft_ns=d_active, verify_ns=v_active, overlap_ns=overlap,
        overlap_window_fraction=overlap/((right-left)*1e9),
        overlap_draft_fraction=overlap/d_active if d_active else None,
        overlap_verify_fraction=overlap/v_active if v_active else None,
        overlapping_range_pairs=len(pairs), example=example,
        boundary="Attributed pure-D and pure-V kernels on different UUIDs, with disjoint request IDs.",
    )
    if example:
        center = (example["start_ns"]+example["end_ns"])//2
        lo, hi = max(round(left*1e9), center-4_000_000), min(round(right*1e9), center+4_000_000)
        out["actual_excerpt"] = dict(offset_from_window_ns=lo-round(left*1e9),
                                     duration_ns=hi-lo, segments=[
            seg | {"stage":physical_stage(seg["stage"],seg["gpu"],target,draft)}
            for stem, data in traces for seg in timeline_segments(data, stem, lo, hi)
        ])
    physical_target_p, draft_union = [], []
    peer_records, kernels, batch_rows, target_forwards = [], [], defaultdict(list), set()
    assigned = {target: [], draft: []}
    for source, data in traces:
        rows = data["records"]
        intervals = data["intervals"]
        peer_records.append(intervals[rows["kind"] == b"X"])
        kernels.append(intervals[rows["kind"] == b"K"])
        for local, physical in data["mapping"].items():
            device_kernels = (rows["kind"] == b"K") & (rows["device"] == local)
            if physical in assigned:
                stage_names = ("P","V","AR","MIX") if physical == target else ("D","D_INIT","D_MIX","D_FEATURE")
                subset = [data["names"].index(k) for k in stage_names if k in data["names"]]
                assigned[physical].append(intervals[device_kernels & np.isin(data["labels"],subset)])
            if physical == draft:
                draft_union.append(intervals[device_kernels])
            expected = "D" if physical == draft else "V"
            if physical == target and "P" in data["names"]:
                physical_target_p.append(intervals[device_kernels &
                                                     (data["labels"] == data["names"].index("P"))])
            if physical == target:
                for ident in np.unique(data["markers"][device_kernels]):
                    row = data["ranges"].get(int(ident),{})
                    if row.get("label")=="TARGET" and row.get("shape"):
                        target_forwards.add((source,int(ident)))
            if physical not in (target,draft) or expected not in data["names"]:
                continue
            for marker in np.unique(data["markers"][device_kernels &
                                                   (data["labels"] == data["names"].index(expected))]):
                tag = data["ranges"][int(marker)]
                shape = tag.get("shape") or {}
                if shape.get("req"):
                    batch_rows[expected].append(dict(
                        reqs=len(shape["req"]), tokens=sum(shape["tokens"]),
                        proposals=shape["proposals"],
                        host_dispatch_ms=(tag["end_ns"]-tag["start_ns"])/1e6))
    assigned_target,assigned_draft = (merge(assigned[device]) for device in (target,draft))
    assigned_union = span(merge([assigned_target,assigned_draft]))
    out["physical_diagnostics"] = dict(
        pure_target_prefill_ns=span(merge(physical_target_p)),
        pure_prefill_with_no_drafter_kernel_ns=span(merge(physical_target_p))-
        intersects(merge(physical_target_p), merge(draft_union)),
        both_devices_no_recorded_kernel_fraction=1-span(merge(kernels))/((right-left)*1e9),
        attributed_target_forwards=len(target_forwards),
        window_emissions_per_attributed_target_forward=(
            out["committed_in_same_time_window"]/len(target_forwards) if target_forwards else None),
        peer_copy_union_ns=None if out["kernel_only"] else span(merge(peer_records)),
        observed_assigned_device_compute_union_ns=assigned_union,
        observed_assigned_device_overlap_ns=intersects(assigned_target,assigned_draft),
        peer_copy_exposed_outside_assigned_compute_ns=(
            None if out["kernel_only"] else
            span(merge([assigned_target,assigned_draft,*peer_records]))-assigned_union),
        batch_observations={
            stage:{key:{"mean":float(np.mean([x[key] for x in rows])),
                        "p95":float(np.quantile([x[key] for x in rows],.95))}
                   for key in rows[0]} | {"attributed_batches":len(rows)}
            for stage,rows in batch_rows.items()
        },
        note=("Kernel idle during P does not establish a causal prefill stall. Host dispatch spans "
              "include launch work, not kernel duration. Emissions and forwards share a wall-clock "
              "window; boundary work can span the window. Compute/copy unions describe captured "
              "device activity and exclude ready queue and host gaps."),
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    captures, errors = [], []
    for path in sorted(a.runs.glob("*/*")):
        if not path.is_dir() or not list(path.glob("gpu*.csv")):
            continue
        try:
            result = measure(path)
            from ..sd_pdv_phase2.review import for_release
            captures.append(for_release(result))
        except (ValueError, OSError, KeyError) as e:
            errors.append(dict(path=str(path), error=str(e)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, {"captures": captures, "processing_failures": errors})


if __name__ == "__main__":
    main()
