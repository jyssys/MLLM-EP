"""Describe matched serving gaps without assigning them to communication."""

import argparse
from collections import Counter
from pathlib import Path
import re

from ..pd_prefill_acceleration_composability import benchmark as bench
from ..sd_pdv_phase3.reporting import reasons
from ..sd_pdv_phase7.common import fingerprint, origin, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from .accounting import same_logical_request
from .summary import document_ci, stats


def request(data):
    work=bench.request_metrics(data)
    series=data["token_times"]
    failed=sorted(reasons(data))
    if data["status"]!="OK":
        return dict(completed=False,slo_failures=failed)
    return dict(completed=True,slo_failures=failed,
                ttft_ms=work["ttft_ms"],tpot_ms=work["tpot_ms"],e2e_ms=work["e2e_ms"],
                generation_ms=(series[-1]-series[0])*1e3 if len(series)>1 else None,
                burst_p95_ms=bench.percentile(work["positive_delivery_gaps_ms"],.95),
                largest_burst_ms=max(work["positive_delivery_gaps_ms"],default=None),
                output_tokens=len(data["output_ids"]))


def join(a,b):
    if any(a[key]!=b[key] for key in ("method","k","qps","workload")):
        raise ValueError("Serving configurations do not match.")
    first_a=a["rows"][0]["scheduled"]
    first_b=b["rows"][0]["scheduled"]
    rows=[]
    for i,(x,y) in enumerate(zip(a["rows"],b["rows"],strict=True)):
        xa,ya=x["scheduled"]-first_a,y["scheduled"]-first_b
        if abs(xa-ya)>2e-6 or not same_logical_request(x,y,i):
            raise ValueError(f"Serving cohorts differ at scheduled ordinal {i}.")
        left,right=request(x),request(y)
        row=dict(ordinal=i,seconds_since_first_arrival=xa,document=fingerprint(origin(x)),
                 full_outputs_equal=bool(left["completed"] and right["completed"]
                                         and x["output_ids"]==y["output_ids"]),
                 remote_failures=right["slo_failures"],local_failures=left["slo_failures"],
                 both_complete=left["completed"] and right["completed"])
        for field in ("ttft_ms","tpot_ms","e2e_ms","generation_ms","burst_p95_ms",
                      "largest_burst_ms","output_tokens"):
            l,r=left.get(field),right.get(field)
            row["local_"+field]=l
            row["remote_"+field]=r
            row["delta_"+field]=(r-l if l is not None and r is not None else None)
        rows.append(row)
    return rows


def summarize(rows):
    output=[]
    for label,part in (
            ("ALL",rows),
            ("FULL_OUTPUT_EQUAL",[x for x in rows if x["full_outputs_equal"]]),
            ("LOCAL_SLO_ONLY",[x for x in rows if not x["local_failures"] and x["remote_failures"]])):
        failures=Counter(reason for r in part for reason in r["remote_failures"])
        values=dict(scope=label,requests=len(part),unique_documents=len({r["document"] for r in part}),
                    both_complete=sum(r["both_complete"] for r in part),remote_failures=dict(failures))
        for m in ("ttft","tpot","e2e","generation","burst_p95","largest_burst"):
            key="delta_"+m+"_ms"
            values[key]=stats([r[key] for r in part if r[key] is not None])
            values[key+"_mean_ci95"]=document_ci(part,lambda r:r[key])
        output.append(values)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("native","remote","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--label",default="")
    a=p.parse_args()
    if a.label and not re.fullmatch(r"[a-z0-9_]+",a.label):
        p.error("Use a lower-case file label.")
    prefix=a.label+"_" if a.label else ""
    data=join(read(a.native),read(a.remote))
    a.out.mkdir(parents=True)
    write(a.out/(prefix+"paired_online_gap.json"),dict(evidence="ORDINARY_ONLINE_SERVING_NO_CAUSAL_ATTRIBUTION",
             local=str(a.native),remote=str(a.remote),summaries=summarize(data)))
    csv_write(a.out/(prefix+"paired_online_requests.csv"),data)
    print("Matched ordinary serving requests",len(data),flush=True)


if __name__=="__main__":
    main()
