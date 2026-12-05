"""Summarize the public SPEX run and Native transport adaptation separately."""
import argparse
import gzip
import json
from pathlib import Path

from .spex_native import percentile


def summarize(root):
    upstream={}
    for name in ("sync","spec"):
        p=root/"spex_followup"/name/"openloop_trace.json"
        if not p.exists():
            continue
        data=json.loads(p.read_text())
        rows=data["rows"]
        counts=[r for r in rows if r["status"]=="OK"]
        good=sum(r.get("correct",False) for r in counts)
        measured={r["i"] for r in rows}
        calls=[r for r in data["api_calls"] if r["query_id"] in measured]
        upstream[name]=dict(path=str(p.relative_to(root)), offered=len(rows),completed=len(counts),
                            correct=good,controls=data["controls"],duration_s=data["duration"],
                            correct_per_second=good/data["duration"],
                            final_p95_s=percentile([r["done"]-r["scheduled"] for r in counts],.95),
                            measured_expansions=len(calls),
                            speculative_measured_expansions=sum(r["source"]=="spec" for r in calls),
                            upstream_budget_record=data["budget"])
    native={}
    for p in sorted(root.glob("spex_native_*/*.json.gz")):
        with gzip.open(p,"rt") as f:
            data=json.load(f)
        p_times=[(c["p_ready"]-c["p_submit"])*1e3 for r in data["rows"] for c in r["calls"]
                 if "p_ready" in c]
        def metric_sum(samples,name,role=None):
            return sum(float(line.rsplit(" ",1)[-1]) for s in samples if role is None or s["role"]==role
                       for line in s["lines"]
                       if line.split("{")[0]==name)
        before,after=data.get("metrics_before",[]),data.get("metrics_after",[])
        valid=bool(before and after and not any("error" in snap for snap in before+after))
        counters={k:metric_sum(after,k)-metric_sum(before,k) for k in ("vllm:nixl_bytes_transferred_sum",
                    "vllm:nixl_xfer_time_seconds_sum","vllm:nixl_xfer_time_seconds_count")} if valid else None
        d_prefix={k:metric_sum(after,k,"d")-metric_sum(before,k,"d")
                  for k in ("vllm:prefix_cache_queries_total","vllm:prefix_cache_hits_total")
                  } if valid and any(r["role"]=="d" for r in before) else None
        native[str(p.relative_to(root))]=dict(controls={
                                               **{k:data[k] for k in ("qps","seed","speculative","layout","warm")},
                                               "warm_count":data.get("warm_count",1),
                                               "append_max_active":data.get("append_max_active",0)},
                                           metrics=data["metrics"],p_rpc_count=len(p_times),
                                           p_rpc_p95_ms=percentile(p_times,.95),native_nixl_counters=counters,
                                           native_d_prefix_tokens=d_prefix)
    return dict(upstream_sglang_nonstreaming=upstream,native_transport_adaptation=native,
                limitation="Runtime and cohort differ across groups. Only within-group comparisons are causal screens.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.out.open("x") as f:
        json.dump(summarize(a.root),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
