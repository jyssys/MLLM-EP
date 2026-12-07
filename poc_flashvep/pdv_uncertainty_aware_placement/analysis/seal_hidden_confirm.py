"""Freeze actual Hidden Demand selections before a new Native confirm cohort."""

import argparse
import json
from pathlib import Path
from time import time

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..study import runmod


def read(p):
    return json.loads(p.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","study","prior"):
        parser.add_argument("--"+arg,type=Path,required=True)
    a=parser.parse_args()
    study=read(a.study)
    old=read(a.prior)
    d=a.root/"design"
    cases={}
    choices=dict(old["choices"])
    charges=dict(old["profile_charges"])
    sources={str(a.study):sha(a.study),str(a.prior):sha(a.prior)}
    for variant,entry in study["profile"].items():
        k=entry["name"]
        p=a.root/k/"choice.json"
        lease=a.root/"leases"/(k+".json")
        alt=a.root/k/"hidden_risk_config.json"
        plan=Path(entry["path"])
        result,booking,confirmation,preset=map(read,(p,lease,alt,plan))
        if (result["gpus"]!=study["requested_gpus"] or booking["gpus"]!=result["gpus"] or
                confirmation["plan_sha256"]!=sha(plan) or
                sha(Path(preset["hidden_risk"]["base_plan"]))!=study["archived_queue_plan_sha256"] or
                preset["candidates"]!=study["candidate_layouts"] or
                preset["budget_gpu_s"]!=study["cap_gpu_s"] or
                booking["status"]!="COLLECTED"):
            raise ValueError("The matched profile no longer matches the predeclared budget or shortlist.")
        elapsed=(booking["experiment_ended_epoch"]-booking["started_epoch"])*len(result["gpus"])
        choices["profile_hidden_"+variant]=result["picked"]
        charges["hidden_"+variant]=dict(
            observed=True,total_gpu_s=elapsed+result["scout_gpu_s"],
            budget_gpu_s=result["cap_gpu_s"],within_budget=elapsed+result["scout_gpu_s"]<=result["cap_gpu_s"],
            profile_reserved_gpu_s=elapsed,scout_gpu_s=result["scout_gpu_s"],
            ranked_candidates=list(preset["candidates"]),
            shortlist=result["original_shortlist"],
            measured_candidates=[q["key"] for q in result["attempts"]
                                 if q["result"]["status"]=="COLLECTED"],
            profile_feasible_candidates=[q["key"] for q in result["ranking"] if q["feasible"]])
        sources.update({str(y):sha(y) for y in (p,lease,alt,plan)})

    name="m1_confirm_hidden_matched"
    receipt=d/(name+".choices.json")
    if receipt.exists():
        raise ValueError("The Hidden Demand choices already have a receipt.")
    save(receipt,dict(scope="FROZEN_OLD_AND_NEW_CHOICES_FOR_NEW_COHORT",epoch=time(),
                      choices=choices,profile_charges=charges,sources=sources))
    for i in range(study["confirmed_starts"]):
        k=f"{name}_s{i+1}"
        runmod("register",["--root",a.root,"--out",d/(k+".json"),
            "--pair","m1","--data","math","--split","confirm",
            "--manifest",study["heldout_manifest"],"--count","512","--qps","3.05",
            "--width","4","--interval","1","--search","beam","--arrival","constant",
            "--gpus","6,7","--port","27760","--warm","48","--seed",744120+i,
            *[x for q in study["candidate_layouts"] for x in ("--layout",q)],
            "--record-prefix","--decision-file",receipt])
        cases[k]=dict(family="hidden_matched_q3p05",choices=choices,profile_charges=charges,
                      quality_reference="agg2")
    case_path=d/(name+".cases.json")
    save(case_path,cases)
    runmod("seal",["--root",a.root,"--cases",case_path,"--out",d/(name+".lock.json")])


if __name__=="__main__":
    main()
