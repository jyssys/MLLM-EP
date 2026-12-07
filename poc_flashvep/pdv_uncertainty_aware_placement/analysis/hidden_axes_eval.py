"""Compare stage release in the declared Native D-only and V-only capacity controls."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..signals import snapshot
from .hidden_demand import event_work


CUTS = (32, 64, 128, 240)


def by_role(record):
    limits = {row["role"]: row for row in record["engine_limits"]}
    if set(limits) != {"p", "d", "v"}:
        raise ValueError("The control must have one independently measured P, D, and V role.")
    return limits


def windows(raw, deadline):
    rows = raw["rows"]
    previous = dict(cut_s=0, released_d=0, released_v=0, completed_group_d_tokens=0)
    result = []
    for n in CUTS:
        cut = rows[n]["scheduled"]
        observed = snapshot(rows[:n], zero=raw["zero"], cut=cut, deadline=deadline)
        visible = Counter()
        for row in rows[:n]:
            visible.update(event_work(row, cut))
        new = dict(arrival_prefix=n, cut_s=observed["cut_s"], user_pending=observed["outstanding"],
            d_pending_rpcs=observed["d_outstanding"], v_pending_rpcs=observed["v_outstanding"],
            v_pending_candidates=observed["v_active_candidates"], prepared_v_candidates=visible["v_prepared"],
            prepared_unsent_v_candidates=visible["v_ready_unsent"], released_d=visible["d"],
            released_v=visible["v"], completed_group_d_tokens=visible["d_token_done"],
            valid_settled=observed["valid_settled"], matured=observed["matured"],
            on_time_matured=observed["on_time_matured"])
        span = new["cut_s"] - previous["cut_s"]
        for key in ("released_d", "released_v", "completed_group_d_tokens"):
            new[key+"_per_s_since_previous_cut"] = (new[key]-previous[key])/span
        result.append(new)
        previous = new
    return result


def compare(root, receipt, index):
    design = json.loads(receipt.read_text())
    data = json.loads(index.read_text())
    if sha(Path(design["template"])) != design["template_sha256"]:
        raise ValueError("The declared suite changed.")
    declared = design["worker_controls"]
    measured = {r["case"]: r for r in data["runs"]}
    if len(measured) != len(data["runs"]) or not measured.keys() <= declared.keys():
        raise ValueError("Additional or repeated controls in the measurement index.")
    results = []
    limits = {}
    for case, record in measured.items():
        identity = (record["gpus"], record["count"], record["seed"], record["qps"],
                    record["width"], record["verify_every"], record["rounds"], record["fanout"])
        s = design["search"]
        expected = (design["physical_gpus"], design["measured_count"], s["arrival_seed"], s["qps"],
                    s["width"], s["interval"], s["rounds"], s["fanout"])
        if identity != expected or record["layout"] != design["base_layout"].split(","):
            raise ValueError(f"{case}: not the declared Native capacity control.")
        b = by_role(record)
        if [b[role]["max_num_seqs"] for role in ("d","v")] != declared[case]:
            raise ValueError(f"{case}: the actual Native sequence settings do not match.")
        limits[case] = {
            k: {n: v for n, v in row.items() if n != "max_num_seqs" or k == "p"}
            for k, row in b.items()
        }
        raw_path = root/record["path"]
        if not raw_path.resolve().is_relative_to(root.resolve()) or sha(raw_path) != record["sha256"]:
            raise ValueError(f"{case}: the raw Native trace is unavailable or changed.")
        with gzip.open(raw_path, "rt") as fp:
            raw = json.load(fp)
        ready = record["warm"]
        result = dict(case=case, raw_sha256=record["sha256"], trace_key=record["trace_key"],
            engine_limits=b, warm_qualified=ready["qualified"], jit_qualified=ready["shape_jit_qualified"],
            jit=ready["jit_in_measurement"], offered=record["count"], verified=record["verified"],
            correct=record["correct"], deadlines=record["service_deadlines"],
            final_p95_ms=record["final_ms"]["p95"],
            d_native_sequence_queue_ms=record["native"].get("d",{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms"),
            v_native_sequence_queue_ms=record["native"].get("v",{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms"),
            realized_work_per_offered=record["per_offered_work"],
            prefixes=windows(raw,design["deadline_s"]))
        results.append(result)
    if results and (len({x["trace_key"] for x in results}) != 1 or
                    any(b != next(iter(limits.values())) for b in limits.values())):
        raise ValueError("An input identity or a non-intervention Native limit changed.")
    for key in ("versions","generator_rev","verifier_rev"):
        if results and any(r[key] != next(iter(measured.values()))[key] for r in measured.values()):
            raise ValueError(f"Unexpected different {key}.")
    return dict(scope="MEASURED_NATIVE_DEVELOPMENT_WITH_AS_OF_PREFIX_RECONSTRUCTION",
                arms=results, missing=sorted(declared.keys()-measured.keys()),
                read_errors=data["errors"], design_sha256=sha(receipt), index_sha256=sha(index),
                boundary="This test changes only one scheduler limit per arm. It does not assert equal "
                "realized trajectories, stable capacity, device utilization, or selector performance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root","receipt","index","out"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args()
    data = compare(args.root,args.receipt,args.index)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out/"hidden_axes_demand.json",data)
    rows = [dict(case=arm["case"],qualified_warm_and_jit=arm["warm_qualified"] and arm["jit_qualified"],
                 source=arm["raw_sha256"],**x) for arm in data["arms"] for x in arm["prefixes"]]
    if rows:
        with (args.out/"hidden_axes_demand.csv").open("x", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
