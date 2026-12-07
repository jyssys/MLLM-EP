"""Prespecify quality and compare matched Native arms without mixing scopes."""

import argparse
import json
from math import log
from pathlib import Path
from statistics import mean, median
from time import time

from ..pdv_capacity_aware_placement.evaluate import interval, quality_pairs
from ..pdv_capacity_aware_placement.optimizer import save, sha


def freeze(plans, workload_dir, out, *, deadline, role, rule):
    """Write-once receipt before the first request in a locked cohort."""
    records={}
    for path in plans:
        config=json.loads(path.read_text())
        files={}
        for node in config:
            for arm in node["arms"]:
                f=workload_dir/(arm["manifest"]+".json")
                if "held" not in f.stem and "confirm" not in f.stem:
                    raise ValueError("Only locked problem frames can enter a qualification receipt.")
                files[f.name]=sha(f)
                if "--warm-manifest" in arm["args"]:
                    name=Path(arm["args"][arm["args"].index("--warm-manifest")+1]).name
                    files[name]=sha(workload_dir/name)
        records[str(path)]=dict(sha256=sha(path),manifests=files)
    module=Path(__file__).parent
    save(out,dict(scope="PRE_MEASUREMENT_QUALIFICATION_CONTRACT",created_epoch=time(),kind=role,
        suite_files=records,source={p.name:sha(p) for p in sorted(module.glob("*.py"))},
        reasoning_deadline_s=deadline,verified_deadline_fraction=.90,paired_accuracy_margin=-.03,
        target_final_p95_ratio=.85,target_correct_verified_goodput_ratio=1.10,independent_starts=3,
        minimum_long_trace_requests=512,selection_rule=rule,
        interactive=dict(ttft_ms=5000,tpot_ms=33,positive_tbt_ms=34,deadline_s=60,decode_fraction=.95),
        note="Target effects and quality evidence are separate. A threshold is not a confidence interval."))


def identify(rows,key):
    hits=[r for r in rows if r["path"]==key or str(r["path"]).removesuffix(".json.gz")==key]
    if len(hits)!=1:
        raise ValueError(f"Expected one collected Native arm for {key}; found {len(hits)}.")
    return hits[0]


def shared(candidate,base,fields):
    return all(candidate.get(k)==base.get(k) for k in fields)


def quality(candidate,base):
    left,right=[r["exact_problem_accuracy"] for r in (candidate,base)]
    if left.keys()!=right.keys():
        raise ValueError("Evaluate quality on the exact same distinct problems.")
    delta={k:left[k]-right[k] for k in left}
    result=quality_pairs(delta)
    result.update(candidate_unique_problem_accuracy=mean(left.values()),base_unique_problem_accuracy=mean(right.values()),
        candidate_verified=candidate["verified"],base_verified=base["verified"],offered=candidate["offered"],
        both_warm=candidate["qualified"] and base["qualified"])
    return result,delta


def placement(candidate,base,deadline):
    fields=("arrival_input_key","policy_key","manifest_sha256","physical_gpus","offered","qps")
    if not shared(candidate,base,fields):
        raise ValueError("This is not an architecture-only comparison on identical assigned GPUs and load.")
    if candidate["startup_epoch"]==base["startup_epoch"]:
        # A routing intervention on a warm, unchanged placement can be a
        # valid control, but it is not a separately deployed architecture.
        raise ValueError("An unchanged server start is a routing control, not a placement trial.")
    if not candidate["valid_verifier_run"] or not base["valid_verifier_run"]:
        raise ValueError("Compare placements with verification active.")
    dl=[r["deadline"][str(deadline)] for r in (candidate,base)]
    # A final p95 over only successful requests is conditional. Gate failures
    # are kept visible before it is used to support a placement conclusion.
    stats=[r["final_ms"]["p95"] for r in (candidate,base)]
    qual,delta=quality(candidate,base)
    return dict(paths=[r["path"] for r in (candidate,base)],starts=[r["startup_epoch"] for r in (candidate,base)],
        deadline=dl,deadline_pass_fractions=[v["n"]/candidate["offered"] for v in dl],
        final_p95_ms=stats,final_p95_ratio=stats[0]/stats[1] if stats[0] and stats[1] else None,
        correct_verified_goodput_ratio=(dl[0]["correct_completion_goodput"]/dl[1]["correct_completion_goodput"]
            if dl[1]["correct_completion_goodput"] else None),
        both_warm=qual["both_warm"],quality=qual,completed=[r["complete"] for r in (candidate,base)],
        offered=candidate["offered"],interactive=[r["interactive"] for r in (candidate,base)],
        host_v_share=[r["host_v_share"] for r in (candidate,base)]),delta


def aggregate(paired):
    arms,delta=zip(*paired,strict=True)
    independent=len({x["starts"][0] for x in arms})==len(arms) and len({x["starts"][1] for x in arms})==len(arms)
    first=set(delta[0])
    if any(set(p)!=first for p in delta):
        raise ValueError("Independent server starts must use the same locked problem panel.")
    quality=quality_pairs({k:mean(p[k] for p in delta) for k in first})
    n=len(arms)
    ratios={}
    for key in ("final_p95_ratio","correct_verified_goodput_ratio"):
        values=[x[key] for x in arms if x[key] is not None]
        ratios[key]=dict(starts=values,median=median(values) if values else None,
                         mean_ci95=interval(values) if len(values)>=3 and independent else None)
    sufficient=n>=3 and independent and all(x["both_warm"] and x["offered"]>=512 and
                                   x["deadline_pass_fractions"][0]>=.90 for x in arms)
    possible=(enough(ratios["final_p95_ratio"],.85,"lower") or
              enough(ratios["correct_verified_goodput_ratio"],1.1,"higher"))
    reproducible=((ratios["final_p95_ratio"]["mean_ci95"] is not None
                   and ratios["final_p95_ratio"]["mean_ci95"][1]<1.
                   and enough(ratios["final_p95_ratio"],.85,"lower")) or
                  (ratios["correct_verified_goodput_ratio"]["mean_ci95"] is not None
                   and ratios["correct_verified_goodput_ratio"]["mean_ci95"][0]>1.
                   and enough(ratios["correct_verified_goodput_ratio"],1.10,"higher")))
    return dict(trial_pairs=n,independent=independent,quality=quality,metrics=ratios,paired_trials=arms,
                meets_preregistered_point_targets=possible,direction_confirmed=reproducible,qualifies_for_claim=
                sufficient and reproducible and quality["establishes_noninferiority"],
                note="Ratios describe paired server starts. Quality resamples distinct problems, not restarts.")


def enough(result,target,direction):
    value=result["median"]
    if value is None:
        return False
    return value<=target if direction=="lower" else value>=target


def factorial(a,b,c,d,deadline):
    matches=("arrival_input_key","manifest_sha256","physical_gpus","generator_revision","verifier_revision")
    if not all(shared(a,row,matches) for row in (b,c,d)):
        raise ValueError("The four arms must match the problem, arrival, models and physical GPU set.")
    if not (a["layout"]==b["layout"] and c["layout"]==d["layout"] and a["layout"]!=c["layout"] and
            a["policy_key"]==c["policy_key"] and b["policy_key"]==d["policy_key"] and
            a["policy_key"]!=b["policy_key"]):
        raise ValueError("A,B must share Agg; C,D must share Hybrid. Original and optimized are separate policies.")
    arms={}
    for label,r in zip("ABCD",(a,b,c,d),strict=True):
        v=r["deadline"][str(deadline)]
        arms[label]=dict(path=r["path"],layout=r["layout"],policy=r["policy"],
            final_p95_ms=r["final_ms"]["p95"],verified=r["verified"],offered=r["offered"],
            accuracy=r["accuracy"],deadline=v,host_v_share=r["host_v_share"],evidence=r["scope"],
            eligible=warmed(r) and v["n"]/r["offered"]>=.90,
            v_cap_candidates=r["v_cap_candidates"],native_v=r["native"])
    effect={}
    for u,v in (("B","A"),("C","A"),("D","B"),("D","C")):
        x,y=arms[u],arms[v]
        q=quality(dict(A=a,B=b,C=c,D=d)[u],dict(A=a,B=b,C=c,D=d)[v])[0]
        gg=y["deadline"]["correct_completion_goodput"]
        ratio=x["final_p95_ms"]/y["final_p95_ms"] if x["final_p95_ms"] and y["final_p95_ms"] else None
        effect[u+"_"+v]=dict(final_p95_ratio=ratio,correct_verified_goodput_ratio=
            x["deadline"]["correct_completion_goodput"]/gg if gg else None,paired_quality=q,
            candidate_eligible=x["eligible"],reference_eligible=y["eligible"])
    x,y=(effect[tag]["final_p95_ratio"] for tag in ("D_B","C_A"))
    return dict(arms=arms,effects=effect,interaction_log_p95=log(x)-log(y) if x and y else None,
        deadline_s=deadline,offered_qps=a["qps"],physical_gpus=a["physical_gpus"],dataset=a.get("dataset"),
        generator_revision=a["generator_revision"],verifier_revision=a["verifier_revision"],
        scope="MATCHED_FACTORIAL_NATIVE_SCREEN",
        note="Quality, verification and Deadline outcomes are over all offered requests. A native comparison "
            "with changed protocol plus budget does not identify their separate effects. Do not promote "
            "a cut-budget arm without independent quality and sustained performance.")


def warmed(row):
    return row["qualified"] and row["valid_verifier_run"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    lock=sub.add_parser("freeze")
    lock.add_argument("--plan",type=Path,action="append",required=True)
    lock.add_argument("--workloads",type=Path,required=True)
    lock.add_argument("--kind",choices=("quality","placement","factorial"),required=True)
    lock.add_argument("--rule",required=True)
    compare=sub.add_parser("compare")
    compare.add_argument("--summary",type=Path,required=True)
    compare.add_argument("--pair",nargs=2,action="append",required=True,metavar=("CANDIDATE","BASE"))
    compare.add_argument("--quality-only",action="store_true")
    fac=sub.add_parser("factorial")
    fac.add_argument("--summary",type=Path,required=True)
    fac.add_argument("--arms",nargs=4,required=True,metavar=("A","B","C","D"))
    for q in (lock,compare,fac):
        q.add_argument("--out",type=Path,required=True)
        q.add_argument("--deadline",type=int,choices=(30,60,120,180),required=True)
    a=p.parse_args()
    if a.cmd=="freeze":
        freeze(a.plan,a.workloads,a.out,deadline=a.deadline,role=a.kind,rule=a.rule)
        return
    rows=json.loads(a.summary.read_text())["runs"]
    if a.cmd=="factorial":
        save(a.out,factorial(*(identify(rows,k) for k in a.arms),a.deadline))
        return
    pair=[(identify(rows,x),identify(rows,y)) for x,y in a.pair]
    out=([dict(candidate=x["path"],baseline=y["path"],**quality(x,y)[0]) for x,y in pair]
         if a.quality_only else aggregate([placement(x,y,a.deadline) for x,y in pair]))
    save(a.out,out)


if __name__=="__main__":
    main()
