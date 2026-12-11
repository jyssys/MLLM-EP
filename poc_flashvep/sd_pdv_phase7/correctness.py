"""Match each changed launch to Target AR using the same Target TP."""

import argparse
from pathlib import Path

from ..sd_pdv_phase5.exactness import exact
from .candidate_registry import physical_plan
from .common import read, write


def target_tp(plan):
    ranks={w.get("target_tp",1) for w in plan["servers"] if w["role"] in ("agg","d")}
    if len(ranks)!=1:
        raise ValueError("Target Verify workers require one common TP degree.")
    return ranks.pop()


def read_group(path):
    for f in sorted(path.glob("*/0*_0.json")):
        if not (f.parent/"plan.json").is_file():
            continue
        data=read(f)
        n,plan=physical_plan(f.parent/"plan.json")
        if data.get("summary") and not data.get("correctness_only"):
            raise ValueError(f"The arm is not an explicit Greedy gate: {f}")
        if not data.get("summary"):
            continue
        yield f,data,plan,target_tp(plan),n


def compare_runs(ref_path,candidate_paths):
    refs={}
    for f,d,plan,tp,n in read_group(ref_path):
        if plan["method"]!="ar":
            raise ValueError("The correctness reference is not Target AR.")
        refs[tp,d["workload"],d["qps"]]=(f,d)
    out=[]
    for path in candidate_paths:
        for f,d,plan,tp,n in read_group(path):
            key=tp,d["workload"],d["qps"]
            meta=dict(candidate=str(f),method=plan["method"],k=plan["k"],layout=plan["layout"],
                      target_tp=tp,workload=key[1],qps=key[2])
            if key not in refs:
                out.append(meta|dict(passed=False,status="REFERENCE_MISSING"))
                continue
            rf,rd=refs[key]
            try:
                row=exact(rd,d)
            except ValueError as exc:
                row=dict(passed=False,status="CONTRACT_MISMATCH",reason=str(exc))
            out.append(meta|dict(reference=str(rf))|row)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--candidate",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=compare_runs(a.reference,a.candidate)
    write(a.out,rows)
    print("Same-TP full-output checks",sum(r["passed"] for r in rows),"/",len(rows),flush=True)


if __name__=="__main__":
    main()
