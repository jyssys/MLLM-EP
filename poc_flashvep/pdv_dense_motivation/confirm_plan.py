"""Freeze a confirmatory Native matrix against the disjoint 128-problem cohort."""

import argparse
import json
from pathlib import Path

from .tuning import PROFILES, flags


WARM_PROFILES = {
    "representative": (16, 8, "@runroot/workloads/math500_followup_held.json"),
    "saturation": (32, 32, "@runroot/workloads/math500_cal.json"),
}


def build(layouts, profiles, cohort, repeat, qps, intervals, count=128, warm_profile="saturation"):
    warm, wave, warm_source=WARM_PROFILES[warm_profile]
    cases=[]
    for label, spec in layouts:
        role=tuple(spec.split(","))
        style=profiles.get(role,"reference")
        v=PROFILES[style]
        w=flags(verifier="prm",gen_kv=v["gen_kv"],v_kv=v["v_kv"],gen_seqs=v["seqs"],v_seqs=48,
                gen_batch=v["batch"],v_batch=4096,v_context=4096)
        w+=["--jit-monitor-verbose"]
        grid=[(q,k) for q in qps for k in intervals]
        if repeat%2==0:
            grid.reverse()
        args=flags(warm=warm,warm_wave=wave,algorithm="beam",width=4,rounds=8,fanout=2,
                   step_tokens=512,max_tokens=1536,count=count,arrival_seed=906700+repeat,
                   request_timeout=300)
        args+=["--semantic-steps","--warm-manifest",warm_source]
        arms=[dict(name=f"beam4_g{k}_q{str(q).replace('.','p')}",
                   manifest=cohort.stem,manifest_path=str(cohort),
                   args=args+flags(qps=q,verify_every=k)) for q,k in grid]
        cases.append(dict(name=label, layout=spec, worker=w, arms=arms, chosen_native_profile=style,
                          warm_profile=warm_profile))
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tuning",type=Path)
    p.add_argument("--layout",action="append",required=True)
    p.add_argument("--qps",type=float,nargs="+",required=True)
    p.add_argument("--intervals",type=int,nargs="+",choices=(1,2,4),default=[1,4])
    p.add_argument("--repeat",type=int,required=True)
    p.add_argument("--warm-profile",choices=tuple(WARM_PROFILES),default="saturation")
    p.add_argument("--load-only",action="store_true",help="Use a frozen repeated workload, not additional quality samples.")
    a=p.parse_args()
    rows=json.loads(a.cohort.read_text())
    count=len(rows["rows"])
    if a.load_only:
        if (rows.get("split")!="load_only" or rows.get("independent_problem_count")!=128 or count<256 or
                len({r["id"] for r in rows["rows"]})!=count or
                len({r["question_sha256"] for r in rows["rows"]})!=128 or
                not rows.get("source_manifest_sha256")):
            p.error("Use a tagged repeated load manifest sourced from the frozen held-out cohort.")
    elif rows.get("split")!="held" or count!=128 or not rows.get("followup_manifest_sha256"):
        p.error("Use the manifest frozen for the 128-question confirmatory cohort.")
    profiles={}
    if a.tuning:
        profiles={tuple(r["layout"]):r["selected"] for r in json.loads(a.tuning.read_text())
                  if r["model"]==str(a.model) and r["selected"] in PROFILES}
    made=build([x.split("=",1) for x in a.layout],profiles,a.cohort,a.repeat,a.qps,a.intervals,count,a.warm_profile)
    with a.out.open("x") as f:
        json.dump(made,f,indent=2)


if __name__=="__main__":
    main()
