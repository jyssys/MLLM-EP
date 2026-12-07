"""Compare shared pre-cap windows across independent Native cold starts."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

from ..pdv_capacity_aware_placement.optimizer import save, sha
from .signals import snapshot


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def key(row):
    return row["id"], row["prompt_sha256"], row["seed"]


def audit(paths, *, deadline=30.):
    data=[load(p) for p in paths]
    combos=[tuple(a["settings"].get(k) for k in
                  ("qps","arrival_seed","algorithm","width","verify_every","fanout",
                   "max_tokens","step_tokens","bon_fraction","rounds")) for a in data]
    if len(set(combos))!=1:
        raise ValueError("Compare exact workload and generation settings.")
    n=min(len(a["rows"]) for a in data)
    if any([key(r) for r in a["rows"][:n]] != [key(r) for r in data[0]["rows"][:n]] for a in data[1:]):
        raise ValueError("The prompt and seed sequence must be shared before the shorter cut.")
    if any(a["offsets_s"][:n]!=data[0]["offsets_s"][:n] for a in data[1:]):
        raise ValueError("The intended prefix arrival trace must match.")
    observations=[]
    for raw, src in zip(data,paths,strict=True):
        cutoffs=[]
        for rung in (16,32,64,128,256):
            if rung>=n:
                break
            when=raw["zero"]+raw["offsets_s"][rung]-1e-7
            first=[r["generations"][0]["ended"]-r["generations"][0]["started"]
                   for r in raw["rows"][:rung] if r["generations"] and
                   r["generations"][0].get("ended",float("inf"))<when]
            point=snapshot(raw["rows"][:rung],zero=raw["zero"],cut=when,deadline=deadline)
            cutoffs.append(dict(rung=rung,first_gen_observed=len(first),
                                first_gen_host_rpc_median_ms=1000*median(first) if first else None,**point))
        errors=Counter(r.get("error","STATUS_FAILED") for r in raw["rows"] if r.get("status")!="OK")
        observations.append(dict(source=str(src),sha256=sha(src),n=len(raw["rows"]),cuts=cutoffs,
            errors=errors,completed=sum(r.get("status")=="OK" for r in raw["rows"])))
    return dict(scope="MEASURED_NATIVE_EXECUTION_OFFLINE_PRE_CAP_COMPARISON",
                shared_n=n,workload=combos[0],observations=observations,
                caveat="The runs are independent starts. At each cut no later user has been offered. "
                "These client RPC facts cannot distinguish CPU stalls, clocks, GPU interference or scheduler mechanisms.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",type=Path,action="append",required=True)
    p.add_argument("--deadline",type=float,default=30.)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if len(a.trace)<2:
        p.error("Provide two or more independently started traces.")
    save(a.out,audit(a.trace,deadline=a.deadline))


if __name__=="__main__":
    main()
