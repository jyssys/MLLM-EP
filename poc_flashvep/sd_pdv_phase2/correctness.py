"""Compare full output IDs from the corresponding AR and SD prompt cohorts."""

import argparse
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import counters, greedy, read
from .review import write_csv


def load(root, arm):
    return {d["workload"]:(p,d) for p in sorted((root/arm).glob("0*_0.json"))
            if (d:=read(p)).get("summary")}


def pairs(root, ar_name, sd_name, native_name=None):
    for arm in ("agg","pd","pv_d","pd_v"):
        control="pd" if arm in ("pd","pd_v") else "agg"
        baseline=load(root/ar_name,control) or load(root/ar_name,"agg")
        native=load(root/(native_name or sd_name),control)
        for name,(p,data) in load(root/sd_name,arm).items():
            for kind,group in (("AR",baseline),("Native_SD",native)):
                if name not in group:
                    continue
                f,ref=group[name]
                if f==p or data["manifest_sha256"]!=ref["manifest_sha256"]:
                    continue
                x=greedy(data,ref)
                demand=counters(data)
                nwork=counters(ref) if ref.get("method")!="ar" else {}
                yield dict(run=sd_name,method=data["method"],layout=arm,workload=name,
                           baseline=kind,baseline_layout=ref["layout"],offered=data["summary"]["offered"],
                           paired=x["paired"],exact=x["exact"],rounds=demand["rounds"],
                           accepted=demand["accepted"],baseline_rounds=nwork.get("rounds"),
                           baseline_accepted=nwork.get("accepted"),test=str(p),reference=str(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    runs=[("AR_check16_retry","ind_correctness16",None),
          ("AR_check16_retry","eagle_stage16","eagle_check16"),
          ("AR_check16_retry","dflash_check16",None),
          ("ar_long_check32","eagle_long_online32",None)]
    write_csv(a.out,[row for selection in runs for row in pairs(a.runs,*selection)])


if __name__=="__main__":
    main()
