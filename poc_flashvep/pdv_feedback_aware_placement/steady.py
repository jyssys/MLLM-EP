"""Report interior arrival-window load and backlog without calling cohort goodput capacity."""
import argparse
import gzip
import json
from pathlib import Path


def windows(data,seconds,guard=30.):
    rows=data["rows"]
    first=data["zero"]
    final_offer=max(r["scheduled"] for r in rows)
    beginning=first+guard
    samples=[]
    while beginning+seconds <= final_offer:
        end=beginning+seconds
        started=[r for r in rows if beginning<=r["scheduled"]<end]
        done=[r for r in rows if beginning<=r["done"]<end]
        before=sum(r["scheduled"]<beginning<=r["done"] for r in rows)
        after=sum(r["scheduled"]<end<=r["done"] for r in rows)
        samples.append(dict(at_s=beginning-first,window_s=seconds,offered=len(started),settled=len(done),
                            completed=sum(r["status"]=="OK" for r in done),backlog_before=before,backlog_after=after))
        beginning=end
    return dict(interior=samples,last_scheduled_s=final_offer-first,
                cohort_wall_s=max(r["done"] for r in rows)-first,
                capacity_claim=False, limitation="Interior windows are not independent server starts or a capacity proof.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=60.)
    a=p.parse_args()
    result={}
    paths=sorted(a.root.glob("followup3_*/*/*.json.gz"))+sorted(a.root.glob("scale*/*/*.json.gz"))
    paths+=sorted(a.root.glob("floor3_*/*/*.json.gz"))
    for path in paths:
        with gzip.open(path,"rt") as f:
            data=json.load(f)
        result[str(path.relative_to(a.root))]=windows(data,a.seconds)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
