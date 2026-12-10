"""Bound ideal D/V overlap for fixed traced GPU work, not online throughput."""

import argparse
import csv
import json
from pathlib import Path


def bound(row):
    ns = row["stage_exclusive_ns"]
    p, d, v = (ns.get(role, 0) / 1e9 for role in ("P", "D", "V"))
    # Preserve mixed categories. A Target mixed forward stays on Target.
    # Mixed Draft init/proposal and feature kernels stay on Draft.
    t = p + v + sum(ns.get(k, 0) / 1e9 for k in ("MIX", "AR"))
    draft = d + sum(ns.get(k, 0) / 1e9 for k in ("D_INIT", "D_MIX", "D_FEATURE"))
    if not min(draft, t):
        return None
    serial = t + draft
    ideal = max(t, draft)
    strict = (row.get("distinct_request_overlap") or {}).get("overlap_ns")
    observed = (row.get("cross_device") or {}).get("kernel_wall_overlap_ns", {}).get("DV")
    physical = row.get("physical_diagnostics", {})
    assigned_union = physical.get("observed_assigned_device_compute_union_ns")
    exposed_copy = physical.get("peer_copy_exposed_outside_assigned_compute_ns")
    return dict(
        source=row["source"], status=row["evidence"], method=row["method"], k=row["k"],
        workload=row["workload"], layout=row["layout"], qps=row["qps"],
        window_s=row["measured_seconds"], P_gpu_s=p, D_gpu_s=d, V_gpu_s=v,
        target_assigned_gpu_s=t, draft_assigned_gpu_s=draft,
        excluded_GPU_s=row["exclusive_gpu_ns"]/1e9-serial,
        identical_work_serial_s=serial, ideal_perfect_overlap_s=ideal,
        max_saved_s=min(t, draft), max_saved_fraction=min(t, draft)/serial,
        ideal_div_serial_service_rate=serial/ideal,
        ideal_div_two_balanced_replicas=serial/(2*ideal),
        measured_pure_DV_overlap_s=None if observed is None else observed / 1e9,
        measured_distinct_request_DV_overlap_s=None if strict is None else strict / 1e9,
        captured_assigned_compute_union_s=None if assigned_union is None else assigned_union / 1e9,
        captured_exposed_peer_s=None if exposed_copy is None else exposed_copy / 1e9,
        captured_compute_and_peer_union_s=(
            None if assigned_union is None or exposed_copy is None
            else (assigned_union+exposed_copy)/1e9),
        peer_bytes_per_window_emitted_token=row.get("peer_bytes_per_window_emitted_token"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = [out for source in a.profiles for row in json.loads(source.read_text())["captures"]
            if (out := bound(row)) is not None]
    if not rows:
        raise ValueError("No attributed Target and Draft work")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
