"""Compare full output IDs on a matched prompt and arrival trace."""

import argparse
import json
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import greedy
from ..sd_pdv_phase4.region import arrival_key, prompt_key


def exact(reference, candidate):
    for row in (reference,candidate):
        if not row.get("summary") or not row.get("rows"):
            return dict(passed=False,status="INCOMPLETE_COHORT")
    if prompt_key(reference) != prompt_key(candidate) or arrival_key(reference) != arrival_key(candidate):
        raise ValueError("The correctness cohorts differ in prompt order or arrival time.")
    diff = greedy(candidate,reference)
    offered = candidate["summary"]["offered"]
    return dict(status="GREEDY_FULL_OUTPUT",offered=offered,
                completed=candidate["summary"]["completed"],
                reference_completed=reference["summary"]["completed"],
                passed=diff["exact"]==diff["paired"]==offered,**diff)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True,help="A single matched AR layout directory")
    p.add_argument("--candidate",type=Path,required=True,help="The layout directory to check")
    p.add_argument("--out",type=Path)
    p.add_argument("--gate",action="store_true",help="Exit nonzero unless all matched cohorts pass")
    a = p.parse_args()
    refs = {}
    for f in a.reference.glob("0*_0.json"):
        value = json.loads(f.read_text())
        if value.get("summary"):
            refs[value["workload"],value["qps"]] = f,value
    table = []
    for f in sorted(a.candidate.glob("0*_0.json")):
        value = json.loads(f.read_text())
        key = (value.get("workload"),value.get("qps"))
        if key not in refs:
            table.append(dict(candidate=str(f),passed=False,status="REFERENCE_MISSING"))
            continue
        src,ref = refs[key]
        table.append(dict(candidate=str(f),reference=str(src),workload=key[0],qps=key[1],
                          **exact(ref,value)))
    payload = json.dumps(table,indent=2)+"\n"
    if a.out:
        with a.out.open("x") as stream:
            stream.write(payload)
    for result in table:
        print(result.get("workload"),result["status"],result.get("exact"),
              result.get("offered"),result["passed"])
    if a.gate and (not table or len(table)!=len(refs) or any(not r["passed"] for r in table)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
