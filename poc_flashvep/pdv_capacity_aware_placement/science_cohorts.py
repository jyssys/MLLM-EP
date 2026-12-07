"""Reserve disjoint GPQA prompts; do not assume a math verifier is valid for them."""

import argparse
import json
from pathlib import Path
from random import Random

from ..pdv_feedback_aware_placement.workloads import convert, read
from .cohorts import revised
from .optimizer import save, sha


REV="68be7564497676e07a77a042fdb587deb88c51c3"
DIGEST="fdd6e95117cdf87075f56bf673a5bae4680b143bc2d29b486470810122c33f39"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--prior",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if sha(a.source)!=DIGEST:
        p.error("Use the pinned GPQA-Diamond representation.")
    used=set()
    for root in a.prior:
        for path in root.glob("gpqa*.json"):
            used.update(r["question_sha256"] for r in json.loads(path.read_text())["rows"])
    rows=[]
    for i,r in enumerate(read(a.source)):
        case=convert("gpqa",r,i)
        key=case["question_sha256"]
        if key not in used:
            rows.append(case)
            used.add(key)
    if len(rows)<96:
        p.error("Not enough distinct prompts after historical exclusions.")
    Random(917827).shuffle(rows)
    meta=dict(task="gpqa",repo="fingertap/GPQA-Diamond",revision=REV,
              source_sha256=DIGEST,source_name=a.source.name,
              prior_directories=[str(x) for x in a.prior])
    save(a.out/"science_dev.json",dict(meta,split="verification_validity_screen",
                                     rows=revised(rows[:32],"science_dev",917831)))
    save(a.out/"science_hold.json",dict(meta,split="final_reserved_if_verifier_valid",
                                      rows=revised(rows[32:96],"science_hold",917849)))


if __name__=="__main__":
    main()
