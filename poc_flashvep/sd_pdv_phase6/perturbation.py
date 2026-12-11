"""Measure an injected delay without calling it a natural communication cost."""

import argparse
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import greedy
from ..sd_pdv_phase4.region import arrival_key, prompt_key
from .account import MS, examine, read
from .compare import cluster_interval, dist
from .evidence import csv_out, dump


def analyze(arm):
    observer=read(arm.parent/"phase6_observer.json")
    data,_,errors=examine(arm)
    summaries,rows=[],[]
    for group in data:
        path=Path(group["source"])
        current=read(path)
        before,after=(read(path.with_name(path.name.removesuffix("_1.json")+f"_{i}.json")) for i in (0,2))
        matched=all(len({key(d) for d in (before,current,after)})==1 for key in (prompt_key,arrival_key))
        tokens=all(greedy(d,current)["exact"]==current["summary"]["offered"] for d in (before,after))
        base=dict(evidence="CAUSAL_SENSITIVITY_DIAGNOSTIC",source=str(path),
                  nominal_delay_us=observer["delay_us"],workload=group["workload"],k=group["k"],
                  qps=group["qps"],layout=group["layout"],matched=matched,tokens_equal=tokens,
                  gate=group["gate"],trace_errors=errors)
        detail=[]
        for a,b,p,s in zip(before["rows"],after["rows"],current["rows"],group["rows"],strict=True):
            if not (s["matched"] and matched and all(x["status"]=="OK" for x in (a,b,p))):
                continue
            ap,bp,pp=[(x["done"]-x["scheduled"])*1000 for x in (a,b,p)]
            delay=(s["e2e"].get("injected_delay",0)+s["e2e"].get("initial_injected_delay",0))/MS
            detail.append(dict(source=str(path),workload=group["workload"],nominal_delay_us=observer["delay_us"],
                               id=s["id"],prompt_sha256=s["prompt_sha256"],observed_injection_ms=delay,
                               clean_spread_ms=abs(ap-bp),paired_e2e_delta_ms=pp-(ap+bp)/2))
        estimates=[d["paired_e2e_delta_ms"] for d in detail]
        summaries.append(base | dict(
            offered=current["summary"]["offered"],matched_pairs=len(detail),
            observed_injection_ms=dist(d["observed_injection_ms"] for d in detail),
            paired_e2e_delta_ms=dist(estimates),clean_spread_ms=dist(d["clean_spread_ms"] for d in detail),
            paired_e2e_median_ci95=cluster_interval(estimates,[d["prompt_sha256"] for d in detail])))
        rows.extend(detail)
    return summaries,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",type=Path,required=True,action="append")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    summary,rows=[],[]
    for arm in a.arm:
        x,y=analyze(arm)
        summary.extend(x)
        rows.extend(y)
    a.out.mkdir(parents=True)
    dump(a.out/"summary.json",summary)
    csv_out(a.out/"matched.csv",rows)


if __name__=="__main__":
    main()
