"""Audit sensitivity of locked selection results to unqualified Native arms."""

import argparse
from collections import Counter
import json
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..compare_profiles import judge


def audit(reports):
    frames = []
    filtered = []
    counts = Counter()
    for path, doc in reports:
        if doc["scope"] != "MEASURED_NATIVE_HELD_OUT":
            raise ValueError("Only locked final Native runs enter selection sensitivity.")
        clean = []
        for c in doc["cells"]:
            qualified = sorted(k for k, m in c["metrics"].items() if m["qualified_warm"])
            diagnostic = sorted(c["metrics"].keys()-set(qualified))
            if c["missing_layouts"]:
                criterion = "INCOMPLETE"
            elif diagnostic:
                criterion = "DIAGNOSTIC_ARM_PRESENT"
            else:
                criterion = "ALL_REGISTERED_ARMS_WARM_JIT_QUALIFIED"
                clean.append(c)
            counts[criterion] += 1
            frames.append(dict(experiment=c["experiment"], family=c["family"], criterion=criterion,
                warm_jit_qualified=qualified, diagnostic=diagnostic, missing=c["missing_layouts"],
                selected_diagnostic=sorted(k for k,v in c["choices"].items() if v in diagnostic),
                primary_restricted_best=c["results"]["eligible_goodput"]["restricted_best"]))
        filtered.append((path,dict(doc,cells=clean)))
    return dict(scope="MEASURED_NATIVE_WARM_JIT_SENSITIVITY",
                starts=frames, counts=counts,
                fully_runtime_qualified_sensitivity=judge(filtered),
                boundary="Keep the complete registered outcome as primary. The sensitivity removes "
                         "any start with missing arms or an unqualified runtime. Do not relabel a "
                         "JIT-caused loss as proven placement speedup. Qualification does not imply SLO or accuracy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout",type=Path,action="append",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    r = audit([(p,json.loads(p.read_text())) for p in args.heldout])
    r["source_sha256"] = {str(p):sha(p) for p in args.heldout}
    save(args.out,r)


if __name__=="__main__":
    main()
