"""Retain native PRM score values and input hashes for a TP correctness control."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from ..pdv_feedback_aware_placement import probe
from ..pdv_feedback_aware_placement.summarize import stats


def record():
    real_score=probe.score

    async def recorded(http,lane,inputs,counts,notes):
        scores=await real_score(http,lane,inputs,counts,notes)
        notes["input_hash"]=hashlib.sha256(json.dumps(inputs,separators=(",",":")).encode()).hexdigest()
        notes["step_scores"]=scores
        return scores

    probe.score=recorded
    probe.main()


def sample_map(record):
    return {(r["label"],s["bucket"],s["batch"],s["rep"]):s for r in record["runs"] for s in r["samples"]}


def compare(base,candidate):
    a,b=map(sample_map,(base,candidate))
    if a.keys()!=b.keys() or base["source_sha256"]!=candidate["source_sha256"] or not a:
        raise ValueError("Compare probed groups from the same source and fixed seed.")
    differences=[]
    stable=changed=separated=0
    for key in sorted(a):
        x,y=a[key],b[key]
        if x["input_hash"]!=y["input_hash"] or x["step_counts"]!=y["step_counts"]:
            raise ValueError(f"TP probe inputs differ in {key}.")
        left,right=x["step_scores"],y["step_scores"]
        for l,r in zip(left,right,strict=True):
            for p,q in zip(l,r,strict=True):
                differences.extend(abs(u-v) for u,v in zip(p,q,strict=True))
        # Last-step rank is an extra numerical check, not a Search result.
        f=lambda s:s[-1][1]
        i=max(range(len(left)),key=lambda i:f(left[i]))
        j=max(range(len(right)),key=lambda j:f(right[j]))
        if i!=j:
            changed+=1
            separated+=f(left[i])-f(left[j])>.01
        else:
            stable+=1
    return dict(evidence="CORRECTNESS_ONLY",same_input_groups=len(a),score_components=len(differences),
                absolute_probability_difference=stats(differences),unchanged_last_step_winner_groups=stable,
                changed_last_step_winner_groups=changed,changed_groups_with_baseline_margin_above_1pp=separated,
                limitation="An exact token and score-shape check. Last-step ranks over randomly probed groups "
                "are not search selections or quality evidence.")


def main():
    if "--compare" not in sys.argv[1:]:
        record()
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare",type=Path,nargs=2,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=compare(*(json.loads(x.read_text()) for x in a.compare))
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
