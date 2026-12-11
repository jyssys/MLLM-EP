"""Audit full-token outputs, including the observed cohort."""

import argparse
import json
from pathlib import Path

from ..sd_pdv_phase5.exactness import exact
from .account import read


def exact_arms(reference, candidate, part=1, workloads=()):
    refs = {}
    for file in sorted(reference.glob("0*_0.json")):
        r=read(file)
        if r.get("summary"):
            key=r["workload"],r["qps"]
            if workloads and key[0] not in workloads:
                continue
            if key in refs:
                raise ValueError(f"Duplicate reference workload slot: {key!r}")
            refs[key]=(file,r)
    table=[]
    for file in sorted(candidate.glob(f"0*_{part}.json")):
        row=read(file)
        key=row["workload"],row["qps"]
        if workloads and key[0] not in workloads:
            continue
        base=dict(candidate=str(file),layout=row.get("layout"),method=row.get("method"),
                  k=row.get("k"),workload=key[0],qps=key[1],part=part)
        if key not in refs:
            table.append(base | dict(passed=False,status="REFERENCE_MISSING"))
            continue
        f,r=refs[key]
        try:
            result=exact(r,row)
        except ValueError as exc:
            result=dict(status="CONTRACT_MISMATCH",passed=False,reason=str(exc))
        table.append(base | dict(reference=str(f)) | result)
    if len(table)!=len(refs):
        table.append(dict(status="MISSING_CANDIDATE_RESULT",passed=False,
                          expected=len(refs),observed=len(table)))
    return table


def cancellations(candidate, part):
    results=[]
    for file in sorted(candidate.glob(f"0*_{part}.json")):
        row=read(file)
        cancelled=row["expected_cancellation"]
        summary=dict(source=str(file),layout=row["layout"],part=part,
                     emitted_before_close=cancelled["emitted_before_close"],
                     closed=cancelled["closed"],siblings_complete=cancelled["siblings_complete"],
                     sibling_count=len(row["rows"])-1,
                     refill_count=len(cancelled["refill"]["output_ids"]),
                     refill_status=cancelled["refill"]["status"])
        summary["passed"]=bool(summary["closed"] and summary["emitted_before_close"]>=6 and
                               summary["siblings_complete"] and summary["refill_status"]=="OK")
        results.append(summary)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--reference",type=Path)
    p.add_argument("--part",type=int,default=1,choices=(0,1,2))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gate",action="store_true")
    p.add_argument("--cancel",action="store_true")
    p.add_argument("--workload",action="append",default=[],
                   help="Limit the named reference and candidate workload scope.")
    a=p.parse_args()
    if not a.reference and not a.cancel:
        p.error("Supply a matched Target AR reference.")
    results=(cancellations(a.candidate,a.part) if a.cancel else
             exact_arms(a.reference,a.candidate,a.part,a.workload))
    with a.out.open("x") as stream:
        json.dump(results,stream,indent=2)
    for row in results:
        print(row.get("layout"),row.get("workload"),row.get("exact"),row.get("offered"),
              row["passed"],row.get("status",row.get("refill_status")))
    if a.gate and not (results and all(row["passed"] for row in results)):
        raise SystemExit(1)


if __name__=="__main__":
    main()
