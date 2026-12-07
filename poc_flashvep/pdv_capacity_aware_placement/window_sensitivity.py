"""Audit whether the finite capacity label depends on the chosen arrival window."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from .measure import clean_verified
from .optimizer import save, sha


WINDOWS = tuple((a,b) for a in (.15,.20,.25) for b in (.85,.90,.95))
STANDARD = (.20,.90)


def windows(raw, *, expect_v):
    rows = raw["rows"]
    start = raw["zero"]
    arrivals = sorted(r["scheduled"] for r in rows)
    settled = sorted(r["done"] for r in rows)
    valid = sorted(r["done"] for r in rows if clean_verified(r,expect_v))
    horizon = arrivals[-1]-start
    valid_fraction = len(valid)/len(rows)
    result = []
    for lo,hi in WINDOWS:
        width = (.7 if (lo,hi)==STANDARD else hi-lo)/3
        edges = [start+(lo+i*width)*horizon for i in range(4)]
        offered,done,pending = ([bisect_left(x,t) for t in edges] for x in (arrivals,valid,settled))
        backlog = [a-b for a,b in zip(offered,pending,strict=True)]
        n = [b-a for a,b in zip(offered,offered[1:])]
        d = [b-a for a,b in zip(done,done[1:])]
        growth = [(b-a)/max(1,k) for a,b,k in zip(backlog,backlog[1:],n)]
        coverage = sum(d)/sum(n) if sum(n) else None
        enough = (width*horizon>=20 and (len(rows)>=512 or horizon>=300) and min(n)>=8)
        if not enough:
            label = "INSUFFICIENT_WINDOW"
        elif sum(g>.10 for g in growth)>=2 and coverage<.90:
            label = "UNSTABLE_OBSERVED"
        elif valid_fraction<.98:
            label = "FAILURE_LIMITED"
        elif coverage>=.95 and max(growth)<=.15 and growth[-1]<=.10:
            label = "STABLE_OBSERVED"
        else:
            label = "CAPACITY_UNCERTAIN"
        result.append(dict(interior_start_fraction=lo,interior_end_fraction=hi,
            standard=(lo,hi)==STANDARD,label=label,window_s=width*horizon,
            arrival_count=n,valid_completion_count=d,backlog_at_boundaries=backlog,
            backlog_growth_fraction=growth,completion_coverage=coverage,
            horizon_s=horizon,valid_fraction=valid_fraction))
    return result


def checked(root,row):
    path = (root/row["path"]).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or sha(path)!=row["sha256"]:
        raise ValueError("Window sensitivity requires the exact indexed Native trace.")
    with gzip.open(path,"rt") as f:
        raw = json.load(f)
    table = windows(raw,expect_v=row["expect_v"])
    standard = next(x for x in table if x["standard"])
    label = standard["label"] if standard["label"]!="INSUFFICIENT_WINDOW" else "CAPACITY_UNCERTAIN"
    counts = Counter(x["label"] for x in table)
    if label!=row["sustained"]["label"]:
        raise ValueError(f"Registered capacity label does not reproduce: {path} ({label}).")
    return dict(source=row["path"],sha256=row["sha256"],case=row["case"],pair=row["pair"],
        experiment=row["experiment"],trace=row["trace_key"],qps=row["qps"],realized_qps=row["realized_qps"],
        offered=row["count"],budget=row["budget"],warm_qualified=row["warm"]["qualified"],
        registered_label=label,window_labels=dict(counts),windows=table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--runs",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    found = {}
    for file in a.runs:
        for row in json.loads(file.read_text())["runs"]:
            if row["count"]>=512:
                found[row["path"]]=row
    results = [checked(a.root,row) for _,row in sorted(found.items())]
    if not results:
        p.error("Provide indexed runs with at least 512 offered requests.")
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/"window_sensitivity.json",dict(scope="DIAGNOSTIC_OBSERVATION_WINDOW_SENSITIVITY",
        boundary="Three adjacent, overlapping-across-variant interior windows; variants are not independent "
                 "server starts. The registered label is unchanged.",runs=results))
    summary = [{k:v for k,v in r.items() if k not in {"windows","window_labels"}} |
               {k:r["window_labels"].get(k,0) for k in
                ("STABLE_OBSERVED","UNSTABLE_OBSERVED","CAPACITY_UNCERTAIN","FAILURE_LIMITED","INSUFFICIENT_WINDOW")}
               for r in results]
    with (a.out/"window_sensitivity.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__=="__main__":
    main()
