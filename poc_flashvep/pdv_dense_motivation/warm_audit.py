"""Check native JIT logs without using absence of a warning as proof of readiness."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import json
from pathlib import Path

from .collect import jit_records


def audit(trace):
    with gzip.open(trace,"rt") as f:
        data=json.load(f)
    clock=data["clock_pair"]
    offset=clock["epoch"]-clock["monotonic"]
    start=data["zero"]+offset
    end=max(r["done"] for r in data["rows"])+offset
    logs,all_events=jit_records(trace.parent/"server",datetime.fromtimestamp(start).year)
    prior=Counter(e["log"] for e in all_events if e["epoch"]+1<=start)
    window=[e for e in all_events if e["epoch"]+1>start and e["epoch"]<=end]
    by_gpu=defaultdict(list)
    for e in window:
        gpu=e["log"].split("_")[0]
        # Keep all files on a colocated GPU; a verifier log is not a
        # replacement for the generation log from the same GPU.
        by_gpu[gpu].append(e)
    count=possible=0
    for row in data["rows"]:
        if row["status"]!="OK":
            continue
        gpus={e["id"]:e["d_gpu"][0] for e in row["generations"]}
        for b in row["branches"]:
            gpu=f"gpu{gpus[b['group']]}"
            for left,right in zip(b["times"],b["times"][1:]):
                if right-left<=1000.:
                    continue
                count+=1
                lo=offset+row["scheduled"]+left/1000
                hi=offset+row["scheduled"]+right/1000
                possible+=any(lo<e["epoch"]+1 and e["epoch"]<=hi for e in by_gpu[gpu])
    return dict(offered=len(data["rows"]),completed=data["summary"]["completed"],
                decode_pass=data["summary"]["decode_pass"],warm_count=data["settings"]["warm"],
                log_files_examined=logs,jit_before_measurement=dict(prior),jit_during_measurement=window,
                long_gap_count=count,long_gaps_with_possible_warning=possible)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--experiment",action="append",required=True)
    a=p.parse_args()
    records={}
    for key in a.experiment:
        for experiment in sorted(a.root.glob(key)):
            for trace in sorted(experiment.glob("*/*.json.gz")):
                if not (trace.parent/"case.json").exists() or trace.name.startswith("fixed_"):
                    continue
                try:
                    data=audit(trace)
                except KeyError as error:
                    records[str(trace.relative_to(a.root))]=dict(analysis="NOT_SUPPORTED",missing=str(error))
                    continue
                records[str(trace.relative_to(a.root))]=data
    with a.out.open("x") as f:
        json.dump(dict(scope="DIAGNOSTIC_JIT_LOG_AND_CLIENT_GAP_ASSOCIATION",
                       limitation="Native log timestamps are only precise to one second. An overlap does not establish "
                                  "causality. No warning does not establish that every graph shape was warmed.",
                       runs=records),f,indent=2)


if __name__=="__main__":
    main()
