"""Audit a named placement contrast across completed locked starts."""

import argparse
from pathlib import Path
from statistics import median

from ...pdv_capacity_aware_placement.evaluate import interval, problem_pairs
from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..evaluate import pool_problem_delta
from ..evidence_figures import read


def summarize(values):
    return dict(starts=len(values),median=median(values) if values else None,
                mean_ci95=interval(values) if len(values)>=2 else None)


def collect(index, receipts, reference, candidate):
    runs={}
    source=read(index)
    for r in source["runs"]:
        key=(r["experiment"],r["case"])
        if key in runs:
            raise ValueError(f"Duplicated Native arm: {key}.")
        runs[key]=r
    profiles=[]
    paired_quality=[]
    qualified_quality=[]
    expected=None
    associated={}
    missing=set()
    seen=set()
    for lock,report in receipts:
        data=read(report)
        locked=read(lock)
        if (data["scope"]!="MEASURED_NATIVE_HELD_OUT" or sha(lock)!=data["sealed_sha256"] or
                sha(index)!=data["runs_sha256"]):
            raise ValueError("Use the evaluated lock and its original trace index.")
        associated[str(report)]=sha(report)
        associated[str(lock)]=sha(lock)
        missing.update(data["missing_starts"])
        for c in data["cells"]:
            e=c["experiment"]
            if e in seen or e not in locked["cases"]:
                raise ValueError(f"Duplicated or unlocked start: {e}.")
            seen.add(e)
            params={k:c[k] for k in ("family","dataset","pair","gpus","qps","deadline","algorithm",
                                     "arrivals","width","interval","bon_fraction","count")}
            if expected is not None and expected!=params:
                raise ValueError("Do not pool different workloads or runtime scopes.")
            expected=params
            if not {reference,candidate}<=c["metrics"].keys():
                missing.add(e)
                continue
            a,b=(c["metrics"][k] for k in (reference,candidate))
            raw_a,raw_b=(runs[(e,k)] for k in (reference,candidate))
            if (a["sha256"],b["sha256"])!=(raw_a["sha256"],raw_b["sha256"]):
                raise ValueError("Selected traces do not match the result.")
            ps=problem_pairs(raw_b,raw_a)
            paired_quality.append(ps)
            clean=a["qualified_warm"] and b["qualified_warm"]
            if clean:
                qualified_quality.append(ps)
            profiles.append(dict(experiment=e, qualified=clean,
                reference_on_time=a["on_time"],candidate_on_time=b["on_time"],
                reference_p95_ms=a["p95_ms"],candidate_p95_ms=b["p95_ms"],
                reference_eligible=a["eligible"],candidate_eligible=b["eligible"],
                reference_stability=a["stability"],candidate_stability=b["stability"],
                p95_ratio=b["p95_ms"]/a["p95_ms"] if clean and a["p95_ms"] and b["p95_ms"] else None,
                deadline_goodput_ratio=b["goodput"]/a["goodput"] if clean and a["goodput"] else None,
                correct_goodput_ratio=b["correct_goodput_common"]/a["correct_goodput_common"]
                    if clean and a["correct_goodput_common"] else None))
    return dict(scope="LOCKED_PAIRED_NATIVE_RUNTIME_COMPARISON", reference=reference,candidate=candidate,
                setup=expected,missing_starts=sorted(missing),starts=profiles,
                qualified_performance={k:summarize([p[k] for p in profiles if p[k] is not None])
                    for k in ("p95_ratio","deadline_goodput_ratio","correct_goodput_ratio")},
                pooled_problem_quality_all=pool_problem_delta(paired_quality),
                pooled_problem_quality_both_runtime_qualified=pool_problem_delta(qualified_quality),
                source_sha256={str(index):sha(index),**associated},
                caveat="The same unique problems are pooled across repeated starts for the quality CI. "
                       "Performance summaries use only runtime-qualified pairs. Deadlines and quality "
                       "eligibility remain separate from warm/JIT qualification. Start-level CI "
                       "is descriptive with small samples. This does not reclassify earlier runs.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--receipt",action="append",nargs=2,type=Path,required=True,metavar=("LOCK","RESULT"))
    p.add_argument("--reference",required=True)
    p.add_argument("--candidate",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    save(a.out,collect(a.index,a.receipt,a.reference,a.candidate))


if __name__=="__main__":
    main()
