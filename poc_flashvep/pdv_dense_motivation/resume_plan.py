"""Keep finished artifacts frozen and restart only unfinished native arms."""

import argparse
import json
from pathlib import Path


def missing(suite, root):
    current={c["name"]:c for c in json.loads((root/"progress.json").read_text())["cases"]}
    resume=[]
    for case in suite:
        completed={x["name"] for x in current.get(case["name"],{}).get("clients",[]) if x["status"]==0}
        arms=[job for job in case["arms"] if job["name"] not in completed]
        if arms:
            resume.append(dict(case,arms=arms))
    return resume


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite",type=Path,required=True)
    p.add_argument("--original-run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    left=missing(json.loads(a.suite.read_text()),a.original_run)
    with a.out.open("x") as f:
        json.dump(left,f,indent=2)
    print(f"{sum(len(x['arms']) for x in left)} unfinished arms across {len(left)} native case(s).")


if __name__=="__main__":
    main()
