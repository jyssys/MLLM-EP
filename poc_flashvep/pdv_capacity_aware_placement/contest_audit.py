"""Audit one AMC integer-answer format without changing online traces or graders."""

import argparse
import gzip
import json
from pathlib import Path
import re

from .optimizer import save, sha


def integer_answer(value):
    if isinstance(value,str) and re.fullmatch(r"[+-]?[0-9]+(?:\.0+)?",value.strip()):
        return int(value.strip().split(".",1)[0])
    return None


def amc_rescore(manifest, raw):
    expected={r["id"]:r for r in manifest["rows"]}
    rows=raw["rows"]
    if (not rows or len(expected)!=len(manifest["rows"]) or
            len({r["id"] for r in rows})!=len(rows)):
        raise ValueError("Expected nonempty and uniquely named offered records.")
    outcomes=[]
    for row in rows:
        ref=expected.get(row["id"])
        if not ref or row["task"]!="amc23" or ref["task"]!="amc23":
            raise ValueError("AMC audit needs an exact request join.")
        gold=integer_answer(ref["answer"])
        if gold is None:
            raise ValueError("Unsupported non-integral AMC reference.")
        done=row["status"]=="OK"
        old=done and bool(row["correct"])
        predicted=row.get("answer")
        fixed=done and integer_answer(predicted)==gold
        if old and not fixed:
            raise ValueError("Integer-only audit would remove a recorded correct answer.")
        outcomes.append(dict(request=row["id"],problem=ref["source_problem_id"],
                             recorded_correct=old,rescored_correct=fixed,
                             verified=done and row["verified"],has_answer=predicted is not None,
                             final_ms=row.get("final_ms")))
    return dict(offered=len(outcomes),unique_problems=len({v["problem"] for v in outcomes}),
                verified=sum(v["verified"] for v in outcomes),
                missing_parsed_answer=sum(v["verified"] and not v["has_answer"] for v in outcomes),
                recorded_correct=sum(v["recorded_correct"] for v in outcomes),
                rescored_correct=sum(v["rescored_correct"] for v in outcomes),
                rescored_correct_verified_by_deadline={
                    str(s):sum(v["verified"] and v["rescored_correct"] and v["final_ms"]<=1000*s
                               for v in outcomes) for s in (30,60,120)},
                observed_duration_s=max(r["done"] for r in rows)-raw["zero"],outcomes=outcomes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--raw",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text())
    digest=sha(a.manifest)
    result=[]
    for f in a.raw:
        with gzip.open(f,"rt") as stream:
            raw=json.load(stream)
        if raw["manifest_sha256"]!=digest:
            raise ValueError(f"Manifest fingerprint differs from the original run: {f}")
        result.append(dict(source=str(f),raw_sha256=sha(f),**amc_rescore(manifest,raw)))
    save(a.out,dict(evidence="CORRECTNESS_ONLY",manifest=str(a.manifest),manifest_sha256=digest,
                    limit="Compare integral representations of recorded parsed answers. Do not repair missing answers "
                          "or change any online search, scores, or latency.",
                    inputs=result))


if __name__=="__main__":
    main()
