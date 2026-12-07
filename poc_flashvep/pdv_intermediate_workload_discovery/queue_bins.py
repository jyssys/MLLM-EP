"""Summarize sampled Native queue histograms inside offered-load windows."""

from collections import defaultdict
from statistics import mean

from ..pdv_capacity_aware_placement.measure import gauge_windows


S = "vllm:request_queue_time_seconds_sum"
N = "vllm:request_queue_time_seconds_count"


def by_window(raw, boundaries):
    samples = [s for s in gauge_windows(raw) if {S, N} <= set(s.get("metrics", {}))]
    results = {}
    for j, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
        workers = defaultdict(list)
        for x in samples:
            if lo <= x["offset_s"] <= hi:
                workers[x["role"], x["worker"]].append(x)
        roles = defaultdict(list)
        for (role, worker), values in workers.items():
            ordered = sorted(values, key=lambda s: s["offset_s"])
            if len(ordered) < 2:
                continue
            first, last = ordered[0], ordered[-1]
            n = last["metrics"][N] - first["metrics"][N]
            seconds = last["metrics"][S] - first["metrics"][S]
            if n > 0 and seconds >= 0:
                roles[role].append((n, seconds, first["offset_s"], last["offset_s"]))
        for role, parts in roles.items():
            count = sum(p[0] for p in parts)
            results[j, role] = dict(native_sequence_completions=count, workers=len(parts),
                sampled_start_s=mean(p[2] for p in parts), sampled_end_s=mean(p[3] for p in parts),
                native_queue_mean_ms=1000*sum(p[1] for p in parts)/count)
    return results
