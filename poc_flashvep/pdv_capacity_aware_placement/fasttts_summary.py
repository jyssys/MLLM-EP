"""Summarize upstream library diagnostics without calling them Online serving."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import mean, median

from ..pdv_feedback_aware_placement.run import grade
from .optimizer import save, sha


def flatten(value):
    if isinstance(value,list):
        return sum(flatten(x) for x in value)
    return value if isinstance(value,(int,float)) else 0


def summary(path,questions):
    with gzip.open(path,"rt") as f:
        data=json.load(f)
    rows=[]
    for rec in data["rows"]:
        o=rec["response"]
        raw=o["pred"]
        answer,correct=grade(raw[0] if isinstance(raw,list) else raw,questions[rec["id"]],False)
        rows.append(dict(id=rec["id"],answer=answer,correct=correct,wall_s=rec["wall_s"],
                         emitted_generation_tokens=o["total_num_tokens"],
                         extension_tokens_in_saved_ledger=flatten(o["extended_tokens_list"])))
    return dict(source=str(path),source_sha256=sha(path),runtime=data["runtime"],
        speculation=data["speculation"],failure=data.get("failure"),count=len(rows),
        correct=sum(x["correct"] for x in rows),mean_wall_s=mean(x["wall_s"] for x in rows) if rows else None,
        median_wall_s=median(x["wall_s"] for x in rows) if rows else None,
        mean_generation_tokens=mean(x["emitted_generation_tokens"] for x in rows) if rows else None,
        extension_tokens_in_saved_ledger=sum(x["extension_tokens_in_saved_ledger"] for x in rows),rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",action="append",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    questions={r["id"]:r for r in json.loads(a.manifest.read_text())["rows"]}
    save(a.out,dict(evidence="DIAGNOSTIC_UPSTREAM_LIBRARY_PROBE_NOT_ONLINE",manifest_sha256=sha(a.manifest),
        runs=[summary(x,questions) for x in a.raw],
        limitation="Repeated starts reuse the same calibration questions. First search_single records index only one ledger entry. Later search() records every iteration. No accuracy or online noninferiority inference."))


if __name__=="__main__":
    main()
