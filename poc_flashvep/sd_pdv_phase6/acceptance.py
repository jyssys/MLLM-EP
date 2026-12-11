"""Describe observed acceptance without treating it as an online input."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from ..sd_pdv_motivation_discovery.serve import bench
from .account import read
from .evidence import csv_out


BINS=(0.,.1,.2,.4,1.)


def bin_index(value):
    return next((i for i,(low,high) in enumerate(zip(BINS,BINS[1:]))
                 if low<=value<high or i==len(BINS)-2 and value==high),None)


def rows(source):
    data=read(source)
    for r in data["rows"]:
        stats=r.get("speculative_decoding")
        if not stats or r["status"]!="OK":
            continue
        proposed,accepted,committed=(stats["num_draft_tokens"],stats["num_accepted_draft_tokens"],
                                     len(r["output_ids"]))
        if not (proposed and committed):
            continue
        bucket=bin_index(accepted/proposed)
        if bucket is None:
            continue
        t=bench.request_metrics(r)
        yield dict(source=str(source),method=data["method"],layout=data["layout"],k=data["k"],
                   qps=data["qps"],workload=data["workload"],natural=r.get("natural",False),
                   prompt_sha256=r["prompt_sha256"],domain=r.get("domain"),request_id=r["id"],
                   input_tokens=r["input_tokens"],committed=committed,proposals=proposed,
                   accepted=accepted,rounds=stats["num_spec_steps"],realized_acceptance=accepted/proposed,
                   bucket=bucket,accepted_histogram=stats.get("acceptance_histogram",[]),
                   ttft=t["ttft_ms"],tpot=t["tpot_ms"],e2e=t["e2e_ms"])


def summarize(data):
    buckets=defaultdict(list)
    for r in data:
        # Keep each trace, method and actual fixed length separate. For
        # Natural EOS use length bands, not an assertion of exact matches.
        key=(r["source"],r["input_tokens"] if not r["natural"] else r["input_tokens"]//2048,
             r["committed"] if not r["natural"] else r["committed"]//128,r["bucket"])
        buckets[key].append(r)
    for (_,in_len,out_len,bucket),values in sorted(buckets.items()):
        h=Counter()
        for r in values:
            h.update({i:n for i,n in enumerate(r["accepted_histogram"]) if n})
        emitted=sum(r["committed"] for r in values)
        p=values[0]
        distinct=len({r["prompt_sha256"] for r in values})
        yield {k:p[k] for k in ("source","method","layout","k","qps","workload","natural")} | dict(
            description="Post-hoc observed acceptance; not a causal comparison or a scheduling signal.",
            length_scope="2K input and 128-token output bands" if p["natural"] else "exact I/O lengths",
            input_length_or_bin=in_len,output_length_or_bin=out_len,
            acceptance_lower=BINS[bucket],acceptance_upper=BINS[bucket+1],
            requests=len(values),unique_prompts=distinct,sparse=distinct<5,committed_tokens=emitted,
            verify_rounds_per_committed=sum(r["rounds"] for r in values)/emitted,
            proposals_per_committed=sum(r["proposals"] for r in values)/emitted,
            p95_tpot_ms=bench.percentile([r["tpot"] for r in values if r["tpot"] is not None],.95),
            p95_e2e_ms=bench.percentile([r["e2e"] for r in values],.95),
            accepted_histogram=json.dumps(dict(sorted(h.items())),separators=(",",":")))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt",type=Path,required=True,action="append")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    data=[r for source in a.receipt for r in rows(source)]
    csv_out(a.out/"acceptance_requests.csv",
            [r | {"accepted_histogram":json.dumps(r["accepted_histogram"])} for r in data])
    csv_out(a.out/"acceptance_length_bands.csv",list(summarize(data)))


if __name__=="__main__":
    main()
