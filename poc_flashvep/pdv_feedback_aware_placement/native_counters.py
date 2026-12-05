"""Expose stage counters without interpreting overlapped request histograms as GPU work."""
import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
import re


def p95_bounds(buckets):
    if not buckets or not (n:=buckets.get(float("inf"),0)):
        return None
    floor=0.
    for cut,count in sorted(buckets.items()):
        if count>=.95*n:
            return [floor*1000,cut*1000 if isfinite(cut) else None]
        floor=cut
    return None


def summarize(row):
    stages=defaultdict(lambda:defaultdict(float))
    hist=defaultdict(lambda:defaultdict(lambda:defaultdict(float)))
    for lane in row["native_counter_delta"].values():
        out=stages[lane["role"]]
        for metric,value in lane["counters"].items():
            base=metric.split("{")[0]
            if base.endswith("_bucket"):
                limit=re.search(r'le="([^"]+)"',metric)
                if limit and base.startswith("vllm:request_"):
                    hist[lane["role"]][base.removesuffix("_bucket")][float(limit.group(1))]+=value
            else:
                out[base]+=value
    receipt={}
    for role,totals in stages.items():
        values={}
        for key in ("queue","prefill","decode","inference"):
            base="vllm:request_"+key+"_time_seconds"
            n=totals.get(base+"_count",0)
            t=totals.get(base+"_sum",0)
            values[key]=dict(native_sequence_count=n,sum_s=t,mean_ms=1e3*t/n if n else None,
                             p95_bucket_bounds_ms=p95_bounds(hist[role].get(base)))
        base="vllm:iteration_tokens_total"
        count=totals.get(base+"_count",0)
        toks=totals.get(base+"_sum",0)
        receipt[role]=dict(wall_histograms=values,iteration_count=count,iteration_token_sum=toks,
                           mean_tokens_per_iteration=toks/count if count else None,
                           native_prefix_queries=totals.get("vllm:prefix_cache_queries_total"),
                           native_prefix_hits=totals.get("vllm:prefix_cache_hits_total"),
                           native_preemptions=totals.get("vllm:num_preemptions_total"),
                           received_nixl_bytes=totals.get("vllm:nixl_bytes_transferred_sum"))
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=json.loads(a.runs.read_text())
    with a.out.open("x") as f:
        json.dump(dict(evidence="NATIVE_ENGINE_WALL_COUNTERS",
                       limitation="Native sequence-time histograms overlap. Bounds are bucket edges, not point "
                                  "estimates. Iteration tokens are not sequence batch size.",
                       runs={r["path"]:summarize(r) for r in rows}), f, indent=2, allow_nan=False)


if __name__=="__main__":
    main()
