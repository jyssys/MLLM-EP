"""Freeze service-router parameters from independent measured calibration."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from .analyze import load


def profile(stages, sampled, method, by_stratum=False):
    decode = defaultdict(list)
    misses = defaultdict(list)
    per_group = defaultdict(lambda: defaultdict(list))
    for row in stages["decode"]:
        if f"-{method}-k" in row["epoch"] and row["completed"] == row["n"] and row["tps"] > 0:
            decode[row["n"]].append(row["tps"])
            misses[row["n"]].append((row["n"] - row["decode_pass"]) / row["n"])
            if by_stratum and (group := row["case"].rsplit("-b", 1)[0]) in {"low", "high"}:
                per_group[group][row["n"]].append(row["tps"])
    if not decode or 1 not in decode:
        raise ValueError("Use measured singleton and batched decode calibration")
    prefill = [row["input_tokens_per_s"] for row in stages["prefill"]
               if row["method"] == method and row["n"] == row["completed"]]
    if not prefill:
        raise ValueError("Use independent P-only measurements for this decoder")
    sources = [r for r in sampled["observations"] if r["method"] == method and r["evidence"] == "TRACE_ANALYSIS"
               and r["case"].startswith("fixed512") and r["observed"]["gpus"] == 1]
    rows, seconds = 0, 0
    for capture in sources:
        for worker in capture["workers"].values():
            for phase in ("B", "C", "D"):
                part = worker["states"][phase]
                rows += part.get("bound_rows", 0)
                seconds += part["bound_seconds"]
    if not seconds:
        raise ValueError("A guarded independent phase-aware calibration is needed for mixed prefill demand")
    valid = [r["output_tokens"]["p50"] for r in sampled["online"] if r["natural"] and r["n"] == r["completed"]
             and r["method"] == method and r["gpus"] == 1 and not r["name"].endswith("_observer")]
    if not valid:
        raise ValueError("Freeze the natural output prior before the routing replay")
    result = {"method": method, "target_capacity_tokens": 19181 * 16, "pure_prefill_tps": median(prefill),
              "mixed_prefill_tps": rows / seconds, "decode_tps": {n: median(tps) for n, tps in sorted(decode.items())},
              "decode_miss_rate": {n: median(values) for n, values in sorted(misses.items())},
              "natural_output_estimate": round(median(valid)),
              "prefill_calibration_cohorts": [(r["epoch"], r["case"]) for r in sources]}
    if by_stratum:
        if set(per_group) != {"low", "high"} or any(1 not in rates for rates in per_group.values()):
            raise ValueError("Independent measurements must cover both prior-calibrated domains")
        result["decode_tps_by_stratum"] = {group: {n: median(tps) for n, tps in sorted(rates.items())}
                                           for group, rates in per_group.items()}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stages", type=Path, required=True)
    cli.add_argument("--phase", type=Path, required=True)
    cli.add_argument("--method", required=True)
    cli.add_argument("--by-stratum", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = profile(load(args.stages), load(args.phase), args.method, args.by_stratum)
    result.update(stage_receipt=str(args.stages), phase_receipt=str(args.phase))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
