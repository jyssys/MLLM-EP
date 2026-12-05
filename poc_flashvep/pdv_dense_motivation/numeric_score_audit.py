"""Check exact number equality on frozen numeric secondary-task predictions."""

import argparse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import gzip
import json
from pathlib import Path
import re

from ..pd_tts_salience_workload_reduction.quality import canonical_math
from ..pd_tts_salience_workload_reduction.serve import sha


DECIMAL=r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
TARGETS={"amc23","olympiad_physics"}


def scalar(value):
    if not isinstance(value,str) or len(value)>160:
        return None
    text=canonical_math(value)
    if re.fullmatch(DECIMAL,text):
        try:
            return Fraction(Decimal(text))
        except (InvalidOperation, ValueError):
            return None
    f=re.fullmatch(r"([+-]?)\\(?:frac|tfrac)\{([+-]?\d+)\}\{([+-]?\d+)\}",text)
    if f and int(f[3]):
        return Fraction(int(f[2])*(-1 if f[1]=="-" else 1),int(f[3]))
    f=re.fullmatch(rf"({DECIMAL})(?:\\times|\\cdot)10\^\{{?([+-]?\d{{1,2}})\}}?",text)
    if f:
        return scalar(f[1]) * Fraction(10)**int(f[2])
    return None


def audit(trace,manifest):
    if trace["manifest_sha256"]!=sha(manifest):
        raise ValueError("Use the exact manifest from the measurement, not another split.")
    gold={r["id"]:r for r in json.loads(manifest.read_text())["rows"]}
    result=[]
    for row in trace["rows"]:
        expected=gold[row["id"]]
        if row["task"]!=expected["task"] or row["task"] not in TARGETS:
            raise ValueError("Apply only to a declared numeric secondary task.")
        y=scalar(expected["answer"])
        h=scalar(row.get("answer"))
        equal=y is not None and h==y
        good=row["status"]=="OK" and (row.get("correct",False) or equal)
        result.append(dict(id=row["id"],gold_is_numeric=y is not None,
                           prediction_is_numeric=h is not None,original_correct=row.get("correct",False),
                           exact_numeric_match=equal,corrected_correct=good,
                           changed=good!=row.get("correct",False)))
    return dict(rows=result,offered=len(result),original_correct=sum(r["original_correct"] for r in result),
                corrected_correct=sum(r["corrected_correct"] for r in result),
                numeric_gold=sum(r["gold_is_numeric"] for r in result),
                numeric_predictions=sum(r["prediction_is_numeric"] for r in result))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",type=Path,action="append",required=True)
    p.add_argument("--manifest-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    frozen={sha(path):path for path in a.manifest_dir.glob("*.json")}
    tests=[]
    for path in a.trace:
        with gzip.open(path,"rt") as f:
            row=json.load(f)
        m=frozen[row["manifest_sha256"]]
        tests.append(dict(trace=path.name,trace_sha256=sha(path),manifest=m.name,
                          manifest_sha256=row["manifest_sha256"],**audit(row,m)))
    with a.out.open("x") as f:
        json.dump(dict(scope="CORRECTNESS_ONLY_ON_FROZEN_NATIVE_OUTPUTS", CIs="Not estimated.",
                       limitation="Exact rational equality only; no tolerance, new predictions, re-extraction, "
                                  "or change to online latency or raw metrics.",tests=tests),f,indent=2)


if __name__=="__main__":
    main()
