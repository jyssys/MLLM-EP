"""Check the locked text split, including the intervening Motivation campaign."""

import argparse
from itertools import combinations
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save, sha
from .datasets import SLOTS, fingerprint


def questions(file):
    raw=json.loads(file.read_text())
    return {fingerprint(row["question"]) for row in raw.get("rows",[])
            if isinstance(row.get("question"),str)}


def audit(method, motivation):
    receipt=method/"pdvu_split_receipt.json"
    declared=json.loads(receipt.read_text())["files"]
    hashes={}
    partitions={}
    for dataset, splits in SLOTS.items():
        for split, count in splits.items():
            stem=f"pdvu_{dataset}_{split}"
            f=method/(stem+".json")
            if sha(f)!=declared[stem]["sha256"]:
                raise ValueError(f"Changed split: {f}.")
            hashes[stem]=questions(f)
            if len(hashes[stem])!=count:
                raise ValueError(f"A base split is not a unique problem cohort: {f}.")
            partitions[stem]=dict(unique=count,sha256=sha(f))
            for horizon in (512,1024,2048):
                suffix=f"{stem}_load{horizon}"
                if suffix not in declared:
                    continue
                load=method/(suffix+".json")
                if sha(load)!=declared[suffix]["sha256"] or not questions(load)<=hashes[stem]:
                    raise ValueError(f"Changed load cohort or prompt outside its base split: {load}.")
    bad=[(a,b,len(hashes[a]&hashes[b])) for a,b in combinations(hashes,2) if hashes[a]&hashes[b]]
    if bad:
        raise ValueError(f"Method split overlap: {bad}.")
    others={f.name:(questions(f),sha(f)) for f in sorted(motivation.glob("*.json"))}
    additional={k:{t:len(h&v[0]) for t,v in others.items() if h&v[0]} for k,h in hashes.items()}
    if any(additional[k] for k in hashes if k.endswith(("_final","_confirm","_scout","_profile"))):
        raise ValueError("Motivation work overlaps a locked Method profile, scout or final split.")
    return dict(scope="NORMALIZED_TEXT_SPLIT_AUDIT",base_cohorts=partitions,split_sha256=sha(receipt),
                motivation_manifests={k:v[1] for k,v in others.items()},
                motivation_overlap=additional,method_overlap=bad,
                caveat="Text-normalized SHA-256 overlap only. This does not establish semantic de-duplication or "
                       "that the models did not train on the public problem sets.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("method","motivation","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    save(a.out,audit(a.method,a.motivation))


if __name__=="__main__":
    main()
