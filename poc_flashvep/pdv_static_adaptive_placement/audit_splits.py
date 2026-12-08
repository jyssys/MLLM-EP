"""Verify the sealed question sets against the historical manifests."""

import argparse
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_feedback_aware_placement.workloads import read
from .datasets import fingerprint
from .select import load


def questions(path):
    data = read(path) if path.suffix==".jsonl" else load(path)
    rows = data["rows"] if isinstance(data,dict) else data
    return {fingerprint(r.get("question") or r.get("problem")) for r in rows
            if isinstance(r.get("question") or r.get("problem"),str)}


def audit(root, extra):
    folder = root/"workloads"
    receipt = folder/"split_receipt.json"
    plan = load(receipt)
    past = set()
    sources = {}
    for p, digest in plan["historical_manifests"].items():
        p = Path(p)
        if sha(p)!=digest:
            raise ValueError("A historical input changed after the split.")
        past.update(questions(p))
        sources[str(p)] = digest
    extra_sources = {str(p):sha(p) for p in extra}
    for p in extra:
        past.update(questions(p))
    files = {}
    unique = set()
    for name, r in plan["files"].items():
        if name.endswith("_load512"):
            continue
        path = folder/(name+".json")
        seen = questions(path)
        if sha(path)!=r["sha256"] or len(seen)!=r["unique_questions"] or seen & (past | unique):
            raise ValueError(f"Non-disjoint or changed split: {name}.")
        unique.update(seen)
        sampled = folder/(name+"_load512.json")
        if sampled.is_file() and (questions(sampled)!=seen or
                sha(sampled)!=plan["files"][name+"_load512"]["sha256"]):
            raise ValueError(f"Repeated load included an out-of-split question: {name}.")
        files[name]=dict(unique=len(seen),intersection=0,sha256=r["sha256"])
    return dict(scope="ACTUAL_NORMALIZED_QUESTION_AUDIT",split_sha256=sha(receipt),historical_sources=sources,
                historical_unique=len(past),extra=extra_sources,unique_across_current_base_splits=len(unique),
                base_splits=files,boundary="Exact normalized text. No claim about pretraining or semantic duplicates.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--extra",action="append",type=Path,default=[])
    a=p.parse_args()
    report=audit(a.root,a.extra)
    save(a.out,report)
    print(len(report["historical_sources"]),report["historical_unique"],report["unique_across_current_base_splits"])


if __name__=="__main__":
    main()
