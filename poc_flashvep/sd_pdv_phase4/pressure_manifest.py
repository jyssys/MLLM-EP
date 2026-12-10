"""Build a repeat-pressure cohort without counting repeats as new prompts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heldout",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workloads",default="w4,w6")
    p.add_argument("--n",type=int,default=512)
    p.add_argument("--warm",type=int,default=16)
    p.add_argument("--seed",type=int,default=465401)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for name in a.workloads.split(","):
        src=a.heldout/f"{name}.confirm.json"
        payload=src.read_bytes()
        manifest=json.loads(payload)
        warm=manifest["rows"][:a.warm]
        bank=manifest["rows"][a.warm:]
        if len(bank)<32 or len(warm)!=a.warm or a.n<len(bank):
            raise ValueError("A sustained comparison needs a distinct warm set and a nontrivial prompt bank")
        rows=[]
        step=0
        while len(rows)<a.n:
            order=bank[:]
            random.Random(a.seed+step).shuffle(order)
            for row in order:
                if len(rows)==a.n:
                    break
                rows.append(dict(row,id=f"{row['id']}/pressure-{step}",
                                 unique_source_id=row["id"],pressure_repeat=step))
            step+=1
        manifest.update(rows=warm+rows,split="pressure",source_manifest=str(src),
                        source_manifest_sha256=sha256(payload).hexdigest(),
                        unique_measured_prompt_bank=len(bank),offered_repeated_requests=a.n,
                        pressure_order_seed=a.seed,
                        evidence_scope="sustained discipline; not independent prompt generalization")
        with (a.out/f"{name}.pressure.json").open("x") as file:
            json.dump(manifest,file,separators=(",",":"))


if __name__=="__main__":
    main()
