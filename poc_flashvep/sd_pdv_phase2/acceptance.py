"""Describe acceptance-linked work amplification without a future input to the scheduler."""

from collections import defaultdict
import argparse
from pathlib import Path
from statistics import mean, median

from ..sd_pdv_motivation_discovery.analyze import read
from .review import write_csv


def summarize(path,grouping):
    data=read(path)
    groups=defaultdict(list)
    for row in data["rows"]:
        stats=row.get("speculative_decoding") or {}
        p=stats.get("num_draft_tokens",0)
        out=len(row["output_ids"])
        if row["status"]!="OK" or not p or not out:
            groups["unobserved"].append(None)
            continue
        accepted=stats["num_accepted_draft_tokens"]/p
        region=("low_<10%" if accepted<.10 else "high_>=25%" if accepted>=.25 else "mid")
        key=row.get("domain","unclassified") if grouping=="domain" else region
        groups[key].append(dict(proposed=p/out,verify=stats["num_spec_steps"]/out,
                                acceptance=accepted,committed=out,domain=row.get("domain"),
                                input_tokens=row["input_tokens"]))
    for group,values in groups.items():
        real=[x for x in values if x]
        yield dict(source=str(path),method=data["method"],layout=data["layout"],k=data["k"],
                   qps=data["qps"],workload=data["workload"],split=data.get("split"),grouping=grouping,
                   group=group,requests=len(values),reported=len(real),
                   mean_proposed_per_committed=mean(x["proposed"] for x in real) if real else None,
                   mean_verify_rounds_per_committed=mean(x["verify"] for x in real) if real else None,
                   median_acceptance=median(x["acceptance"] for x in real) if real else None,
                   median_committed=median(x["committed"] for x in real) if real else None,
                   median_input=median(x["input_tokens"] for x in real) if real else None,
                   analysis="POST_HOC" if grouping=="observed" else "PRE_EXISTING_LABEL")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("files",nargs="+",type=Path)
    a=p.parse_args()
    write_csv(a.out,[row for file in a.files for grouping in ("domain","observed")
                     for row in summarize(file,grouping)])


if __name__=="__main__":
    main()
