"""Read actual scheduled shapes from the CUPTI range receipts."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

from ..sd_pdv_phase2.review import read,write_csv


def inspect(path):
    plan=read(path/"plan.json")
    sample=defaultdict(list)
    for file in path.glob("gpu*.ranges.json"):
        payload=read(file)
        for row in payload["ranges"]:
            base=row.get("shape") or {}
            if not base.get("req"):
                continue
            role=base["stage"] if row["label"]=="TARGET" else row["label"]
            if role not in ("P","V","D","MIX","D_MIX","D_INIT"):
                continue
            sample[role].append((len(base["req"]),sum(base["tokens"]),base["proposals"]))
    for role,rows in sorted(sample.items()):
        n,t,p=zip(*rows)
        yield dict(source=str(path),layout=plan["layout"],method=plan["method"],k=plan["k"],
                   stage=role,batches=len(rows),mean_reqs=mean(n),median_reqs=median(n),
                   mean_target_scheduled_tokens=mean(t),mean_verify_proposals=mean(p),
                   boundary="Host shape receipts; Draft rows refer to the source Target shape.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("captures",type=Path,nargs="+")
    a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write_csv(a.out,[r for path in a.captures for r in inspect(path)])


if __name__=="__main__":
    main()
