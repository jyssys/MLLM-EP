"""Correlate native verbose JIT warnings and long recorded delivery gaps."""
import argparse
from collections import Counter
from datetime import datetime
import gzip
import json
from pathlib import Path
import re

from .probe import load


JIT=re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d) \[jit_monitor\.py:\d+\] (.+?) during inference: ([^(]+)")


def summarize(raw_path):
    trace=load(raw_path)
    clock=trace["clock_pair"]
    delta=clock["epoch"]-clock["monotonic"]
    zero=trace["zero"]+delta
    stop=max(r["done"] for r in trace["rows"])+delta
    year=datetime.fromtimestamp(zero).year
    events={}
    server=raw_path.parent/"server"
    logs=list(server.glob("gpu*.log")) or list(server.glob("gpu*.log.gz"))
    for log in logs:
        lane=log.name.removesuffix(".gz").removesuffix(".log").split("_")
        if len(lane)!=2:
            continue
        gpu=int(lane[0].removeprefix("gpu"))
        found=[]
        source=gzip.open(log,"rt",errors="replace") if log.suffix==".gz" else log.open(errors="replace")
        with source as f:
            for line in f:
                m=JIT.search(line)
                if not m:
                    continue
                ts,kind,kernel=m.groups()
                t=datetime.strptime(f"{year}-{ts}","%Y-%m-%d %H:%M:%S").timestamp()
                found.append(dict(second=t-zero,kind=kind,kernel=kernel.strip().rstrip("."),role=lane[1]))
        events[gpu]=found
    gaps=[]
    for row in trace["rows"]:
        if row["status"]!="OK":
            continue
        device={e["id"]:e["d_gpu"][0] for e in row["generations"]}
        start=row["scheduled"]+delta-zero
        for b in row["branches"]:
            for a,z in zip(b["times"],b["times"][1:]):
                if z-a<=1000.:
                    continue
                gpu=device[b["group"]]
                lo,hi=start+a/1000,start+z/1000
                matches=[e for e in events.get(gpu,[]) if lo<e["second"]+1 and e["second"]<=hi]
                gaps.append(dict(gpu=gpu,start_s=lo,end_s=hi,duration_ms=z-a,id=row["id"],
                                 possible_overlapping_warnings=matches))
    return dict(offered=trace["summary"]["offered"],completed=trace["summary"]["completed"],
                decode_pass=trace["summary"]["decode_pass"],warm_count=trace["settings"]["warm"],
                jit_before_measurement={g:dict(Counter(x["kernel"] for x in es if x["second"]+1<=0))
                                        for g,es in events.items()},
                jit_during_measurement={g:[x for x in es if x["second"]+1>0 and x["second"]<=stop-zero]
                                        for g,es in events.items()},
                long_gap_count=len(gaps),long_gaps_with_possible_warning=sum(bool(g["possible_overlapping_warnings"])
                                                                            for g in gaps),
                gaps=gaps)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    files=sorted(a.root.glob("prof_jit_*/*/beam_q25.json.gz"))
    result={str(x.relative_to(a.root)):summarize(x) for x in files}
    with a.out.open("x") as f:
        json.dump(dict(evidence="DIAGNOSTIC",runs=result,
                       limitation="Engine log precision is one second. Compilation endings and overlaps "
                       "do not prove the cause, and verbose observer cost was not qualified."),
                  f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
