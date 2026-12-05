"""Compare observable Native inter-token histogram bounds and client-delivery gaps."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .probe import load


def analyze(run,raw):
    native=Counter()
    for lane in run["native_counter_delta"].values():
        if lane["role"] not in ("agg","d"):
            continue
        for name,count in lane["counters"].items():
            if name.startswith("vllm:inter_token_latency_seconds_bucket"):
                key=re.search(r'le="([^"]+)"',name)
                if key:
                    native[float(key.group(1))]+=count
    cuts=(25,34,50,75,100,500,1000)
    client=Counter()
    for row in raw["rows"]:
        if row["status"]!="OK":
            continue
        for branch in row["branches"]:
            t=branch["times"]
            for a,b in zip(t,t[1:]):
                if b>a:
                    client["positive"]+=1
                    for cut in cuts:
                        client[cut]+=b-a>cut
    if native:
        total=native[float("inf")]
        bounds={}
        for cut in cuts:
            floor=max(k for k in native if k<=cut/1000)
            ceiling=min(k for k in native if k>=cut/1000)
            bounds[cut]=[total-native[ceiling],total-native[floor]]
    else:
        total=bounds=None
    return dict(offered=run["offered"],completed=run["completed"],client_gaps=dict(client),
                native_total_recorded_gaps=total,native_gt_ms_count_bounds=bounds)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    runs=json.loads(a.runs.read_text())
    selected=[r for r in runs if r["path"].startswith(("held3_","followup3_","scale_warm"))
              and r["search"]=="beam" and r["completed"]]
    data={r["path"]:analyze(r,load(a.root/r["path"])) for r in selected}
    with a.out.open("x") as f:
        json.dump(dict(runs=data,limitation="Histogram bounds, not joined token events. "
                       "Engine counts are not GPU kernel timings; client delivery can group tokens."),
                  f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
