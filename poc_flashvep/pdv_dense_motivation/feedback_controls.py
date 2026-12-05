"""Reduce the controlled delay experiment without pooling live and fixed work."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


DOSES_MS = {0., 125., 245.}


def queue(row, role):
    return row["native"].get(role, {}).get("wall_histograms", {}).get("queue", {}).get("mean_ms")


def results(rows):
    families = defaultdict(dict)
    for row in rows:
        if not row["experiment"].startswith("feedback_release_control_m1"):
            continue
        dose = row.get("feedback_release_control_ms")
        key = (row["experiment"], row["scope"], row["trace_key"])
        if dose not in DOSES_MS or dose in families[key]:
            raise ValueError(f"Unrecognized or repeated feedback dose in {key}: {dose}")
        families[key][dose] = row
    out = []
    for (name, scope, key), arms in families.items():
        fixed = scope == "FIXED_REPLAY"
        matched = set(arms) == DOSES_MS and len({r["startup_epoch"] for r in arms.values()}) == 1
        exact = (matched and fixed and bool(arms[0.]["fixed_work"])
                 and all(r["fixed_work"] == arms[0.]["fixed_work"] for r in arms.values())
                 and all(r["source_trace_sha256"] == arms[0.]["source_trace_sha256"] for r in arms.values())
                 and all(r["complete"] == r["count"] for r in arms.values()))
        metrics = []
        for dose, row in sorted(arms.items()):
            metrics.append(dict(path=row["path"],sha256=row["sha256"],dose_ms=dose,
                                elapsed_release_p50_ms=row["feedback_release_actual_ms"]["p50"],
                                offered=row["count"],completed=row["complete"],verified=row["verified"],
                                correct=None if fixed else row["correct"],qps=row["qps"],
                                jit_warnings=len(row["warm"].get("jit_in_measurement",[])),
                                generation_tokens=row["workload"]["generation_tokens"],
                                verifier_scorings=row["workload"]["v_candidate_scorings"],
                                verifier_input_tokens=row["workload"]["v_input_tokens"],
                                d_queue_mean_ms=queue(row,"d"),v_queue_mean_ms=queue(row,"v"),
                                d_tokens_per_iteration=row["native"].get("d",{}).get("mean_tokens_per_iteration"),
                                tbt_p99_ms=row["tbt_ms"]["p99"],final_p95_ms=row["final_ms"]["p95"]))
        out.append(dict(experiment=name,scope=scope,trace_key=key,same_start_matched_doses=matched,
                        exact_fixed_work=exact,metrics=metrics,
                        evidence="FIXED_REPLAY" if exact else "DIAGNOSTIC"))
    return dict(experiments=out,limitation="Post-score delay does not consume a V execution slot. "
                "Native queues report mean wall time per engine sequence. "
                "Fixed candidate shapes do not imply identical batches or numerical outputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.runs.read_text())["runs"]
    with args.out.open("x") as stream:
        json.dump(results(rows), stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
