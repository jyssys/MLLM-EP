"""Stratify observed generator delivery gaps, not Native GPU batch occupancy."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .probe import load, write
from .summarize import ready_for


def gap_buckets(data):
    starts, ends, branches = defaultdict(list), defaultdict(list), []
    for row in data["rows"]:
        if row["status"] != "OK":
            continue
        worker = {g["id"]: tuple(g["d_gpu"]) for g in row["generations"]}
        for b in row["branches"]:
            times = b["times"]
            if not times or times[-1] <= times[0]:
                continue
            gpu = worker[b["group"]]
            base = row["scheduled"] * 1000
            starts[gpu].append(base + times[0])
            ends[gpu].append(base + times[-1])
            branches.append((gpu, base, times))
    for edges in (starts, ends):
        for values in edges.values():
            values.sort()
    buckets = defaultdict(list)
    for gpu, base, times in branches:
        for a, b in zip(times, times[1:]):
            if b <= a:
                continue
            # At the first token of the gap, count branches in [first, last).
            active = bisect_right(starts[gpu], base + a) - bisect_right(ends[gpu], base + a)
            if active < 1:
                raise ValueError("A positive gap must have a live branch at its start.")
            upper = next((n for n in (1, 4, 8, 16) if active <= n), 2**20)
            buckets[upper].append(b - a)
    return buckets


def describe(gaps):
    if not gaps:
        return dict(n=0)
    q = np.quantile(gaps, [.50, .95, .99])
    return dict(n=len(gaps), p50_ms=float(q[0]), p95_ms=float(q[1]), p99_ms=float(q[2]),
                gt_34=int(np.count_nonzero(np.asarray(gaps) > 34)), max_ms=max(gaps))


def mix_p99(values, sizes):
    a = np.concatenate([values[k] for k in sizes])
    weights = np.concatenate([np.full(len(values[k]), sizes[k] / len(values[k])) for k in sizes])
    order = np.argsort(a)
    return float(a[order[np.searchsorted(np.cumsum(weights[order]), sum(sizes.values()) * .99)]])


def summarize(root):
    groups = defaultdict(dict)
    for family, pattern in (("screen", "llama_deploy4_*"), ("matched_kv", "llama_matchedkv4_*")):
        for path in sorted(root.glob(f"{pattern}/*/beam*.json.gz")):
            data = load(path)
            ready = json.loads(ready_for(path, data["settings"]["ready"]).read_text())
            layout = ready["layout"].count("v")
            key = family, path.name, tuple(ready["requested_gpus"]), data["settings"]["arrival_seed"]
            if layout in groups[key]:
                raise ValueError(f"Duplicate arm for {key}.")
            groups[key][layout] = (data, path, gap_buckets(data))
    pairs = []
    for (family, arm, gpu, seed), grouping in sorted(groups.items()):
        if set(grouping) != {1, 2}:
            continue
        base, cand = grouping[1], grouping[2]
        if (base[0]["offsets_s"] != cand[0]["offsets_s"] or
                [r["id"] for r in base[0]["rows"]] != [r["id"] for r in cand[0]["rows"]]):
            raise ValueError(f"The paired gap analysis requires the same offered requests: {arm}, {seed}.")
        common = {k: len(base[2][k]) for k in sorted(base[2].keys() & cand[2].keys())}
        result = dict(family=family, arm=arm, gpus=gpu, seed=seed, arms=[])
        for raw, path, buckets in (base, cand):
            flat = [v for bucket in buckets.values() for v in bucket]
            result["arms"].append(dict(path=str(path.relative_to(root)), completed=raw["summary"]["completed"],
                                      offered=raw["summary"]["offered"], total=describe(flat),
                                      by_upper_bound={k: describe(g) for k, g in sorted(buckets.items())},
                                      common_support_gap_mass=sum(len(buckets[k]) for k in common)/len(flat) if flat else 0,
                                      p99_at_baseline_mix_ms=mix_p99(buckets, common) if common else None))
        pairs.append(result)
    return dict(evidence="DIAGNOSTIC_CLIENT_DELIVERY", pairs=pairs, arm_order=["G3/V1", "G2/V2"],
                bin_upper_bounds=dict(one=1, two_to_four=4, five_to_eight=8,
                                      nine_to_sixteen=16, over_sixteen=2**20),
                limitation="Completed requests. The gap's first delivery defines its stratum. A branch between its "
                           "first and last delivered token is not necessarily runnable. The standardized p99 uses "
                           "shared support and baseline stratum weights, and is not a counterfactual GPU latency.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    write(a.out, summarize(a.root))


if __name__ == "__main__":
    main()
