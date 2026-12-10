"""Check committed output, speculative coverage and cancellation receipts."""

import argparse
from collections import Counter
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import greedy, read
from ..sd_pdv_phase2.review import write_json


def speculative_cases(data):
    finish, acceptance = Counter(), Counter()
    for row in data["rows"]:
        finish[row.get("finish_reason") or "no_finish"] += 1
        info = row.get("speculative_decoding") or {}
        for accepted,drafted in zip(info.get("per_step_accepted",[]),info.get("per_step_drafted",[])):
            if drafted < 1:
                continue
            if not 0 <= accepted <= drafted:
                raise ValueError("Accepted prefix beyond the proposal boundary")
            acceptance["first_rejection" if accepted==0 else
                       "full_acceptance" if accepted==drafted else "partial_rejection"] += 1
    return dict(finish_reasons=dict(finish), observed_speculative_cases=dict(acceptance))


def same_rounds(data, reference):
    left = {r["id"]:r for r in reference["rows"]}
    available = equal = 0
    for r in data["rows"]:
        prior = left.get(r["id"],{})
        a, b = r.get("speculative_decoding"), prior.get("speculative_decoding")
        if not (a and b and r["status"] == prior["status"] == "OK"):
            continue
        keys=("per_step_accepted","per_step_drafted")
        if not all(isinstance(side.get(k),list) for side in (a,b) for k in keys):
            continue
        available += 1
        equal += all(a[k]==b[k] for k in keys)
    return dict(paired_round_sequences=available, exact_round_sequences=equal)


def cancellation(data):
    value = data["expected_cancellation"]
    out, retained = value["refill"], value["retained_prefix"]
    return dict(close_observed=value["closed"], emitted_before_close=value["emitted_before_close"],
                sibling_completions=sum(x["status"]=="OK" for x in data["rows"][1:]),
                siblings_offered=len(data["rows"])-1, refill_status=out["status"],
                exact_retained_prefix=out["output_ids"][:len(retained)]==retained,
                retained_tokens=len(retained))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ar",type=Path)
    p.add_argument("--native",type=Path)
    p.add_argument("receipt",type=Path,nargs="+")
    a=p.parse_args()
    rows=[]
    for path in a.receipt:
        data=read(path)
        results=dict(source=str(path),offered=len(data.get("rows",[])),
                      status=data["status"], **speculative_cases(data))
        if a.ar:
            results["compare_ar"]=greedy(data,read(a.ar))
        if a.native:
            prior=read(a.native)
            results["compare_native"]=greedy(data,prior)
            results["compare_native"].update(same_rounds(data,prior))
        if "expected_cancellation" in data:
            results["cancellation"]=cancellation(data)
        rows.append(results)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write_json(a.out,rows)


if __name__ == "__main__":
    main()
