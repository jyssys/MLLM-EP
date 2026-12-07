"""Separate early G/D and Verification signals in blocked development traces."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

from ..pdv_capacity_aware_placement.optimizer import save, sha
from .joint import read
from .risk import blocked, historical, score, vector


# The column order is the existing risk.vector order. Do not change the
# production profile policy while the prospectively configured scopes run.
GENERIC=tuple(range(10))
VERIFIER=(10,12,13,14,15,18)
GENERATOR=(11,16,17)
MODES={
    "generic":GENERIC,
    "generic_v":GENERIC+VERIFIER,
    "generic_d":GENERIC+GENERATOR,
    "generic_dv":GENERIC+tuple(range(10,19)),
    "generic_dv_burst":tuple(range(21)),
}


def project(x,mode):
    if len(x)<max(MODES[mode])+1:
        raise ValueError(f"Missing real prefix observations for {mode}.")
    return [x[i] for i in MODES[mode]]


def paired(a,b):
    def key(r):
        return r["path"],r["group"],r["label"]
    left,right=({key(r):r for r in x["rows"]} for x in (a,b))
    if left.keys()!=right.keys():
        raise ValueError("The two blocked validations did not use the same arms.")
    by=defaultdict(list)
    for k,r in left.items():
        by[r["group"]].append((r["p"]-r["label"])**2-(right[k]["p"]-r["label"])**2)
    groups=[mean(x) for x in by.values()]
    if not groups:
        return None
    v=np.asarray(groups)
    rng=np.random.default_rng(90271)
    delta=v[rng.integers(0,len(v),size=(6000,len(v)))].mean(axis=1)
    return dict(groups=len(groups),arms=len(left),mean_group_delta=float(v.mean()),
                ci95=np.quantile(delta,[.025,.975]).tolist(),meaning="Negative is better than generic.")


def study(entries,proof=None):
    trials={}
    for rung in (64,128):
        for target in ("instability","deadline"):
            b=list(historical(entries,mode="burst",rung=rung,target=target))
            groups={name:blocked([dict(r,x=project(r["x"],name)) for r in b]) for name in MODES}
            comparison={k:paired(x,groups["generic"]) for k,x in groups.items()}
            transfer={}
            if proof:
                for k,v in proof["panels"].items():
                    cuts=[d for d in v["cuts"] if d["rung"]<=rung]
                    if not cuts or cuts[-1]["rung"]!=rung:
                        continue
                    x=vector(cuts,30,"phase")
                    transfer[k]={name:score(info["all_history_fit"],project(x,name)) for name,info in groups.items()
                                 if name!="generic_dv_burst" and info["all_history_fit"]}
            trials[f"{rung}_{target}"]=dict(calibration={name:info["summary"] for name,info in groups.items()},
                paired_brier_vs_generic=comparison,diagnostic_new_prefix_risk=transfer)
    return trials


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--facts",type=Path,required=True)
    p.add_argument("--motivation-prefix",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d=json.loads(a.motivation_prefix.read_text()) if a.motivation_prefix else None
    lookup=study(list(read(a.facts)),d)
    save(a.out,dict(scope="OFFLINE_PREFIX_FEATURE_ABLATION",facts_sha256=sha(a.facts),
        motivation_prefix_sha256=sha(a.motivation_prefix) if a.motivation_prefix else None,
        panels=lookup,limit="The folds contain entire model-pair and manifest groups. "
           "Training labels use complete historical traces. Input features use only events available at each cut. "
           "The separate Motivation case is diagnostic. This test does not change the frozen online policy."))
    print(json.dumps(lookup,indent=2))


if __name__=="__main__":
    main()
