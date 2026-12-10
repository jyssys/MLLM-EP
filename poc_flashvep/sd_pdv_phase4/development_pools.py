"""Join previous Phase I splits for Phase IV development only."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase-i",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for base in sorted(a.phase_i.glob("*.screen.json")):
        name=base.name.split(".")[0]
        sources=[base,a.phase_i/f"{name}.holdout.json"]
        seen=set()
        rows=[]
        for source in sources:
            data=json.loads(source.read_text())
            for row in data["rows"]:
                if row["id"] not in seen:
                    seen.add(row["id"])
                    rows.append(row)
        if len(rows)<96:
            raise RuntimeError(f"{name} does not have enough distinct development prompts")
        receipt=dict(data,rows=rows,split="screen",previous_phase_sources=[
            {"path":str(f),"sha256":hashlib.sha256(f.read_bytes()).hexdigest()} for f in sources
        ],data_role="development only: both Phase I splits")
        with (a.out/base.name).open("x") as dest:
            json.dump(receipt,dest,separators=(",",":"))


if __name__=="__main__":
    main()
