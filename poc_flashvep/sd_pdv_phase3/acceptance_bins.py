"""Describe observed acceptance and work without using it to place requests."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from ..sd_pdv_phase2.review import read,write_csv
from ..pd_prefill_acceleration_composability.benchmark import request_metrics


def bins(path):
    run=read(path)
    groups=defaultdict(list)
    for r in run.get("rows",()):
        detail=r.get("speculative_decoding") or {}
        proposed=detail.get("num_draft_tokens") or 0
        count=len(r.get("output_ids",()))
        if r.get("status")!="OK" or not proposed or not count:
            continue
        accepted=detail["num_accepted_draft_tokens"]
        ratio=accepted/proposed
        region="low [0,.35)" if ratio<.35 else "mid [.35,.65)" if ratio<.65 else "high [.65,1]"
        lat=request_metrics(r)
        groups[region].append(dict(acceptance=ratio,input_tokens=r["input_tokens"],
                                  output_tokens=count,proposals_per_committed=proposed/count,
                                  verify_rounds_per_committed=detail["num_spec_steps"]/count,
                                  e2e_ms=lat["e2e_ms"],tpot_ms=lat["tpot_ms"]))
    for name, rows in sorted(groups.items()):
        yield dict(source=str(path),method=run["method"],layout=run["layout"],k=run["k"],
                   qps=run["qps"],workload=run["workload"],region=name,n=len(rows),
                   **{field+"_p50":median([r[field] for r in rows if r[field] is not None])
                      for field in rows[0] if any(r[field] is not None for r in rows)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("receipts",type=Path,nargs="+")
    a=p.parse_args()
    a.out.parent.mkdir(exist_ok=True,parents=True)
    write_csv(a.out,[row for path in a.receipts for row in bins(path)])


if __name__=="__main__":
    main()
