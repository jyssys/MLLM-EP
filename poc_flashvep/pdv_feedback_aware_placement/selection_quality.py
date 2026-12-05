"""Paired first-candidate and selected-answer accuracy for native QA cohorts."""
import argparse
from math import comb
from pathlib import Path

import numpy as np

from .probe import load,write


def compare(rows):
    if not rows or len({x["id"] for x in rows})!=len(rows):
        raise ValueError("Selection quality requires unique offered problem IDs.")
    first=np.array([int(x.get("first_correct",False)) for x in rows])
    final=np.array([int(x.get("correct",False)) for x in rows])
    delta=final-first
    better,worse=int(sum(delta>0)),int(sum(delta<0))
    discordant=better+worse
    p=min(1.,2*sum(comb(discordant,k) for k in range(min(better,worse)+1))/2**discordant)
    rng=np.random.default_rng(40285)
    draws=rng.integers(len(rows),size=(6000,len(rows)))
    return dict(offered=len(rows),first=int(sum(first)),selected=int(sum(final)),
                any_correct=sum(x.get("any_correct",False) for x in rows),
                improved=better,harmed=worse,paired_delta_pp=100*float(delta.mean()),
                ci95_pp=list(map(float,100*np.quantile(delta[draws].mean(axis=1),[.025,.975]))),
                exact_discordant_p=p,
                verified=sum(x.get("verified",False) for x in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    names=["orm_cross_domain/gen_v/science","orm_cross_domain/gen_v/coding",
           "cross2_primary/gen_v/code_bon","cross2_primary/gen_v/gpqa_bon"]
    names.extend(str(path.relative_to(a.root)).removesuffix(".json.gz")
                 for pattern in ("orm_placement2/*/science.json.gz","orm_placement2/*/coding.json.gz")
                 for path in sorted(a.root.glob(pattern)))
    out={}
    for name in names:
        file=a.root/(name+".json.gz")
        if file.exists():
            out[name]=compare(load(file)["rows"])
    write(a.out,dict(evidence="MEASURED_ONLINE_SCREEN_QUALITY",runs=out,
                     limitation="First and selected candidates share a sampled set. "
                     "This does not compare two independently generated policies. "
                     "Coding uses published tests only."))


if __name__=="__main__":
    main()
