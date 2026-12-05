"""Repeat a held-out mix for an interior load window, not for a larger quality sample."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--blocks",type=int,default=4)
    p.add_argument("--seed",type=int,default=906744)
    a=p.parse_args()
    d=json.loads(a.source.read_text())
    original=d["rows"]
    rng=Random(a.seed)
    if d["split"]!="held" or len(original)!=128 or a.blocks<2:
        p.error("Use the frozen 128-problem cohort and at least two blocks.")
    rows=[]
    for block in range(a.blocks):
        for r in rng.sample(original,k=len(original)):
            rows.append(dict(r,id=f"{r['id']}@load{block+1}",source_problem_id=r["id"],
                             seed=rng.randrange(1,99999999),load_block=block+1))
    d.update(task="math500_dense_repeated_load",split="load_only",rows=rows,
             source_manifest_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
             independent_problem_count=len(original),offered_count=len(rows),resampling_seed=a.seed,
             quality_boundary="Repeated problems support load diagnostics, not additional independent quality samples.")
    with a.out.open("x") as f:
        json.dump(d,f,ensure_ascii=False)


if __name__=="__main__":
    main()
