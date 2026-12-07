"""Summarize observed Native scoring arrivals without using them as future features."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, pvariance

from .budget import write_table
from .evaluate import pct
from .optimizer import save, sha


def stats(events,lo,hi,width,shift):
    start=lo+shift*width
    bins=int((hi-start)/width)
    if bins<10:
        return None
    begin=bisect_left(events,(start,-1))
    end=bisect_left(events,(start+bins*width,-1))
    calls=Counter()
    scores=Counter()
    for t,n in events[begin:end]:
        k=int((t-start)/width)
        calls[k]+=1
        scores[k]+=n
    cv=[calls[k] for k in range(bins)]
    sv=[scores[k] for k in range(bins)]
    avg=mean(sv)
    return dict(width_s=width,half_window_shift=shift,bins=bins,seconds=bins*width,
        submitted_groups=sum(cv),submitted_candidates=sum(sv),
        mean_candidates_per_s=avg/width,median_candidates_per_window=pct(sv,.50),
        p95_candidates_per_window=pct(sv,.95),max_candidates_per_window=max(sv),
        p95_to_mean_candidate_rate=pct(sv,.95)/avg if avg else None,
        fano_candidates=pvariance(sv)/avg if avg else None,
        empty_candidate_windows=sum(x==0 for x in sv),
        p95_groups_per_window=pct(cv,.95),max_groups_per_window=max(cv))


def summarize(root,r):
    file=(root/r["path"]).resolve(strict=True)
    if not file.is_relative_to(root.resolve()) or sha(file)!=r["sha256"]:
        raise ValueError("The recorded arrival source changed.")
    with gzip.open(file,"rt") as f:
        raw=json.load(f)
    if raw["settings"]["verifier"]!="prm":
        raise ValueError("This diagnostic is specific to logical scoring PRM submissions.")
    span=max(row["scheduled"] for row in raw["rows"])-raw["zero"]
    lo,hi=raw["zero"]+.2*span,raw["zero"]+.9*span
    lanes=defaultdict(list)
    for row in raw["rows"]:
        for verify in row["verifications"]:
            if "v_submit" in verify and "verifier_index" in verify and "num_inputs" in verify:
                lanes[verify["verifier_index"]].append((verify["v_submit"],verify["num_inputs"]))
    if not lanes:
        raise ValueError("Scoring submission timestamps or matching Worker IDs are absent.")
    common=dict(source=r["path"],sha256=r["sha256"],scope=r["experiment"],case=r["case"],
        pair=r["pair"],trace=r["trace_key"],budget=r["budget"],offered=r["count"],
        offered_qps=r["qps"],realized_qps=r["realized_qps"],algorithm=r["algorithm"],
        width=r["width"],verify_every=r["verify_every"],observed_window_s=hi-lo)
    for tag,data in [("all",sorted(x for seq in lanes.values() for x in seq)),
                     *((str(k),sorted(v)) for k,v in sorted(lanes.items()))]:
        for bin_s in (.05,.25,.5,1.):
            for shift in (0.,.5):
                a=stats(data,lo,hi,bin_s,shift)
                if a is not None:
                    yield dict(common,verifier_worker=tag,**a)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--runs",type=Path,action="append",required=True)
    p.add_argument("--case",action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows={}
    for file in a.runs:
        for r in json.loads(file.read_text())["runs"]:
            if not a.case or r["case"] in a.case:
                rows[r["path"]]=r
    table=[x for r in rows.values() for x in summarize(a.root,r)]
    if not table:
        p.error("No qualifying Native scoring arrival windows.")
    a.out.mkdir(parents=True,exist_ok=False)
    write_table(a.out/"scoring_arrival_windows.csv",table)
    save(a.out/"scoring_arrival_windows.json",dict(scope="MEASURED_HOST_TRACE / DIAGNOSTIC",
        boundary="Logical scoring submissions with Native worker IDs. Bins are within the declared arrival "
                 "interval (20–90%). Binning variants are dependent. These endogenous arrivals depend on "
                 "earlier generator and verifier progress. They are not GPU timings or future estimator inputs.",
        rows=table))


if __name__=="__main__":
    main()
