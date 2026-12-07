"""Build independent Native runs only after prospective profile decisions exist."""

import argparse
import json
from pathlib import Path
from time import time

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_capacity_aware_placement.placement import Placement
from .study import runmod


def selection(root, study):
    spec=study["design"]
    source=Path(study["forecast"])
    if sha(source)!=study["forecast_sha256"]:
        raise ValueError("Forecast changed after specifying the profiles.")
    forecasts=json.loads(source.read_text())
    base=forecasts["original"]
    from .register import LAYOUTS
    by_key={Placement(tuple(LAYOUTS[len(spec["gpus"].split(","))][k].split(","))).key:k
            for k in spec["layouts"]}
    select={}
    for method,v in base["baselines"].items():
        if method!="B6_TriInferStyle":
            select[method]=by_key.get(v.get("key"))
    select.update(A0=by_key.get(base["methods"]["0"]["choice"]),
                  A1=by_key.get(base["methods"]["1"]["choice"]))
    for model,v in forecasts["candidate_comparisons"].items():
        select["pred_"+model]=by_key.get(v["point_choice"])
        if model in ("D4","D6"):
            select["robust_"+model]=by_key.get(v["cautious_choice"])
    charges={}
    paths={str(source):sha(source)}
    for policy,x in study["profiles"].items():
        p=root/x["job"]/"choice.json"
        lease=root/"leases"/(x["job"]+".json")
        if not lease.is_file():
            raise ValueError(f"Portfolio not released yet: {x['job']}.")
        r=json.loads(lease.read_text())
        if r["gpus"]!=x["physical"] or sha(Path(x["plan"]))!=x["plan_sha256"]:
            raise ValueError(f"Profile device or plan mismatch: {x['job']}.")
        source_plan=json.loads(Path(x["plan"]).read_text())
        reserved=(r["experiment_ended_epoch"]-r["started_epoch"])*len(r["gpus"]) if r["started_epoch"] else 0.
        cold_cost=max(0.,reserved)+source_plan["scout_cost_gpu_s"]
        val=json.loads(p.read_text()) if p.is_file() else None
        choice=val["picked"] if val else None
        if choice is not None and choice not in source_plan["candidates"]:
            raise ValueError("Place only within the actual campaign's measured candidate set.")
        select["profile_"+policy]=choice
        charges[policy]=dict(profile_scope_status=r["status"],profile_reserved_gpu_s=reserved,
                scout_gpu_s=source_plan["scout_cost_gpu_s"],total_gpu_s=cold_cost,
                budget_gpu_s=source_plan["budget_gpu_s"],within_budget=cold_cost<=source_plan["budget_gpu_s"],
                measured_attempts=len(val["attempts"]) if val else 0,
                ranked_candidates=list(source_plan["candidates"]),
                shortlist=list(source_plan["candidates"])[:1 if source_plan["method"]=="long"
                             else source_plan.get("candidate_limit",3)],
                measured_candidates=[a["key"] for a in val["attempts"] if a["result"]["status"]=="COLLECTED"] if val else [],
                profile_feasible_candidates=[q["key"] for q in val["ranking"] if q["feasible"]] if val else [],
                best_profile_goodput=val["ranking"][0]["goodput"] if val and val["ranking"] else None,
                observed=val is not None)
        paths[str(lease)]=sha(lease)
        paths[x["plan"]]=sha(Path(x["plan"]))
        if val:
            paths[str(p)]=sha(p)
    return dict(choices=select,profile_charges=charges,sources=paths,epoch=time(),
                scope="FROZEN_CHOICES_FROM_DISJOINT_NATIVE_PROFILES")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--supplement",type=Path,action="append",default=[])
    p.add_argument("--name",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--starts",type=int,choices=(1,2,3),default=3)
    p.add_argument("--split",choices=("final","confirm"),default="final")
    p.add_argument("--seed",type=int,default=742233)
    p.add_argument("--final-warm",type=int,
                   help="Use a common predeclared warm-up count for all final layouts.")
    a=p.parse_args()
    definition=json.loads(a.study.read_text())
    spec=definition["design"]
    warm=a.final_warm if a.final_warm is not None else spec.get("warm",48)
    if warm<=0 or warm>len(json.loads((a.root/"workloads"/f"pdvu_{spec['data']}_cal.json").read_text())["rows"]):
        p.error("Use a complete, disjoint warm-up cohort for every final layout.")
    receipt=selection(a.root,definition)
    receipt["design_sha256"]=sha(a.study)
    receipt["final_warm_count"]=warm
    receipt["supplement_sha256"]={}
    for path in a.supplement:
        extra=json.loads(path.read_text())
        if extra["design"]!=spec:
            p.error("Supplementary policies must use the same registered workload and GPU set.")
        more=selection(a.root,extra)
        keys=receipt["choices"].keys()&more["choices"].keys()
        if any(receipt["choices"][k]!=more["choices"][k] for k in keys):
            p.error("Supplementary policies disagree on the frozen common choices.")
        if receipt["profile_charges"].keys()&more["profile_charges"].keys():
            p.error("A policy cannot claim two sets of profiling charges.")
        for key in ("choices","profile_charges","sources"):
            receipt[key].update(more[key])
        receipt["supplement_sha256"][str(path)]=sha(path)
    output=a.root/"design"
    prefix=spec["pair"]+"_"+a.split+"_"+a.name
    choices=output/(prefix+".choices.json")
    save(choices,receipt)
    common=[x for k in ("pair","data","gpus","qps","search","width","interval") if k in spec
            for x in ("--"+k,spec[k])]
    layouts=[x for k in spec["layouts"] for x in ("--layout",k)]
    cases={}
    for i in range(a.starts):
        name=prefix+f"_s{i+1}"
        suite=output/(name+".json")
        runmod("register",["--root",a.root,"--out",suite,*common,*layouts,
                          "--split",a.split,"--count",spec["target"],"--port",a.port,
                          "--seed",a.seed+i,"--warm",warm,"--arrival",spec.get("arrival","constant"),
                          "--bon-fraction",spec.get("mix",0.),
                          "--record-prefix","--decision-file",choices])
        cases[name]=dict(family=a.name,choices=receipt["choices"],profile_charges=receipt["profile_charges"],
                         quality_reference=next(k for k in spec["layouts"] if k.startswith("agg")))
    manifest=output/(prefix+".cases.json")
    save(manifest,cases)
    runmod("seal",["--root",a.root,"--cases",manifest,"--out",output/(prefix+".lock.json")])


if __name__=="__main__":
    main()
