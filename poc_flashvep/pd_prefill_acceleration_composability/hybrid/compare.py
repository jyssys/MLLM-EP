"""Compare matched Track A HTTP runs and audit actual NIXL transfer counters."""

import argparse
import json
import re
from pathlib import Path


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def accum(snapshots, key, role="d"):
    total = None
    for snap in snapshots:
        if snap["role"] != role:
            continue
        for line in snap.get("lines", []):
            metric = re.match(r"^([^ {]+)(?:\{.*\})?\s+([^ ]+)$", line)
            if metric and metric.group(1) == key:
                total = (total or 0) + float(metric.group(2))
    return total


def connector_deltas(result):
    after, before = result["metrics_after"], result["metrics_before"]
    names = {line.split("{")[0].split()[0] for snap in after if snap["role"] == "d"
             for line in snap.get("lines", []) if "nixl" in line}
    names = {name for name in names if name.endswith(("_sum", "_count", "_total"))}
    return {name: accum(after, name) - (accum(before, name) or 0) for name in sorted(names)}


def compare(agg, pd, agg_repeat=None):
    if agg["manifest_sha256"] != pd["manifest_sha256"]:
        raise ValueError("The input manifests are not identical")
    left = {row["id"]: row for row in agg["rows"]}
    right = {row["id"]: row for row in pd["rows"]}
    if set(left) != set(right) or not left:
        raise ValueError("The completed run manifests differ or the screen did not start")
    rows = dict()
    for key, a in left.items():
        d = right[key]
        if a["prompt_sha256"] != d["prompt_sha256"]:
            raise ValueError(f"Unmatched prompt {key}")
        rows[key] = dict(
            agg_status=a["status"], pd_status=d["status"], first_divergence=first_difference(a["output_ids"], d["output_ids"]),
            agg_output_count=len(a["output_ids"]), pd_output_count=len(d["output_ids"]), handoff=d.get("handoff"))
    exact = sum(row["agg_status"] == row["pd_status"] == "OK" and
                row["first_divergence"] is None for row in rows.values())
    repeat = None
    if agg_repeat:
        if agg_repeat["manifest_sha256"] != agg["manifest_sha256"]:
            raise ValueError("The Agg repeat used a different manifest")
        repeat = sum(row["status"] == left[row["id"]]["status"] == "OK" and
                     row["output_ids"] == left[row["id"]]["output_ids"] for row in agg_repeat["rows"])
    return dict(evidence="MEASURED_ONLINE_SCREEN_SINGLE_START", n=len(rows), exact_greedy_requests=exact,
                agg_repeat_exact_requests=repeat, agg_summary=agg["summary"], pd_summary=pd["summary"],
                pd_nixl_delta=connector_deltas(pd), per_request=rows,
                caveat="HTTP phases include host scheduling; connector counters are aggregated over the cohort. "
                       "No teacher-forced or state-tensor compare is implied. This is not an alpha ablation.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agg", type=Path, required=True)
    parser.add_argument("--pd", type=Path, required=True)
    parser.add_argument("--agg-repeat", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.agg.read_text()), json.loads(args.pd.read_text()),
                     json.loads(args.agg_repeat.read_text()) if args.agg_repeat else None)
    with args.output.open("x") as fout:
        json.dump(result, fout, indent=2, allow_nan=False)
        fout.write("\n")


if __name__ == "__main__":
    main()
