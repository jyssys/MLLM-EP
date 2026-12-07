"""Integrate joint demand with the frozen Native capacity model and shortlist."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from time import time

from ..pdv_capacity_aware_placement import optimizer
from ..pdv_capacity_aware_placement.demand import Workload, estimate
from ..pdv_capacity_aware_placement.placement import Placement
from .joint import descriptor, estimate_components, read, scout_update, unique_valid
from .oracle import with_work
from .uncertainty import bands, scenarios


def ordered(bundle,w,mappings,predictions,work_samples,level):
    result=[]
    for key,entry in mappings.items():
        p=Placement(tuple(entry["assignment"]["slot_roles"]),entry["gen_tp"],entry["v_tp"])
        native=bundle["cost"]
        main=with_work(native,w,p,level,predictions)
        if not main["estimate_available"]:
            result.append(main)
            continue
        risks=[with_work(native,w,p,level,dict(predictions,work=sample)) for sample in work_samples]
        observed=[r for r in risks if r["estimate_available"]]
        main["scenario_feasible_fraction"]=mean(r["feasible"] for r in observed) if observed else None
        main["scenario_capacity_below_offer_fraction"]=mean(
            r["effective_capacity_req_s"]<w.qps for r in observed if r["effective_capacity_req_s"] is not None
        ) if any(r["effective_capacity_req_s"] is not None for r in observed) else None
        main["scenario_count"]=len(observed)
        result.append(main)
    ranked=optimizer.group_rank([a for a in result if a["estimate_available"]])
    # More than half of plausible scenarios missing SLO is a measurement
    # priority signal. It is not a false-precision guarantee or hard prune.
    cautious=optimizer.group_rank([dict(r,feasible=(r["feasible"] and
        (r["scenario_feasible_fraction"] is None or r["scenario_feasible_fraction"]>=.5))) for r in ranked])
    return dict(predictions=result,point_ranking=[r["key"] for r in ranked],
                point_choice=ranked[0]["key"] if ranked and ranked[0]["feasible"] else None,
                cautious_ranking=[r["key"] for r in cautious],
                cautious_choice=cautious[0]["key"] if cautious and cautious[0]["feasible"] else None)


def forecast(bundle,jmodel,w,gpus,*,candidate_keys=None,scout=(),scout_cost=0.,level=2):
    old=optimizer.choose(bundle,w,gpus,levels=[0,1],candidate_keys=candidate_keys,top_k=3)
    book=bundle["cost"]["demand"]
    templates=estimate_components(jmodel["joint_model"],book,w)
    p=templates["D4"]
    calibrated=estimate(book,w)
    if scout:
        templates["D6"]=scout_update(p,scout)
    branches={}
    for label in ("D1","D3","D4","D6"):
        if label not in templates:
            continue
        wp=templates[label]
        futures=scenarios(jmodel["residuals"],w,wp) if label in ("D4","D6") else []
        b=bands(futures)
        uncertainties={**calibrated["uncertainty"],**{k:max(1.,a[2]/max(1e-9,wp[k])) for k,a in b.items()}}
        variants=ordered(bundle,w,old["compatible"],dict(work=wp,uncertainty=uncertainties),futures,level)
        variants.update(point_demand=wp,empirical_bands=b)
        if futures and label=="D4":
            marginal=scenarios(jmodel["residuals"],w,wp,method="independent")
            variants["independent_marginals"]=ordered(bundle,w,old["compatible"],
                                      dict(work=wp,uncertainty=uncertainties),marginal,level)
        branches[label]=variants
    return dict(scope="PREDICTED_DEPLOYMENT_ONLY",epoch=time(),workload=asdict(w),original=old,
                verified_scout_requests=len(scout),charged_scout_gpu_s=scout_cost,
                candidate_comparisons=branches,
                caveat="Capacity comes from historical Native calibration. Residual scenarios prioritize "
                       "probes. They do not make promises of mathematical coverage or final stable SLO.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("bundle","joint","registration","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scout-facts",type=Path,action="append",default=[])
    p.add_argument("--scout-gpu-s",type=float,default=0.)
    p.add_argument("--scout-count",type=int,choices=(0,4,8,16,32),default=0)
    p.add_argument("--initial-tokens",type=float)
    a=p.parse_args()
    reg=json.loads(a.registration.read_text())
    params=reg["command"]
    w=Workload(params["pair"],params["search"],params["width"],params["interval"],8,2,params["qps"],
        params["target_count"] or params["count"],params["deadline"],len(params["gpus"]),arrival=params["arrival"],
        bon_share=params["bon_fraction"],initial_tokens=a.initial_tokens)
    from .register import LAYOUTS
    keys=[Placement(tuple(LAYOUTS[w.budget][k].split(","))).key for k in params["layout"]]
    scouts=[]
    for path in a.scout_facts:
        for r in read(path):
            meta=r["meta"]
            if not meta["dataset"].endswith("_scout"):
                raise ValueError("Only declared disjoint scouts can inform this decision.")
            sampled=descriptor(meta)
            if sampled.pair==w.pair and sampled.shape==w.shape and meta["dataset"]==f"pdvu_{params['data']}_scout":
                scouts.extend(r["requests"])
    if a.scout_count and a.scout_gpu_s<=0:
        p.error("Account for the actual full or early scouting cost.")
    scout=unique_valid(scouts)[:a.scout_count]
    if len(scout)<a.scout_count:
        p.error("The selected full-scout budget does not have enough valid unique prompts.")
    result=forecast(json.loads(a.bundle.read_text()),json.loads(a.joint.read_text()),w,tuple(params["gpus"]),
                    candidate_keys=keys,scout=scout,scout_cost=a.scout_gpu_s)
    result["source_sha256"]={str(pth):optimizer.sha(pth) for pth in
                             [a.bundle,a.joint,a.registration,*a.scout_facts]}
    optimizer.save(a.out,result)


if __name__=="__main__":
    main()
