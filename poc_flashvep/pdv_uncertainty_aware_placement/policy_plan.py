"""Turn forecast rankings into a real budget-capped profile plan."""

import argparse
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_capacity_aware_placement.placement import Placement
from .portfolio import validate


RANKINGS=("triinfer","empirical","a0","a1","joint","joint_cautious","joint_scout")


def transform(forecast,template,method):
    ids={Placement(tuple(layout.split(","))).key:name for name,layout in template["candidates"].items()}
    baselines=forecast["original"]["baselines"]
    models=forecast["original"]["methods"]
    variants=forecast["candidate_comparisons"]
    if method=="triinfer":
        rank=baselines["B6_TriInferStyle"]["shortlist"]
    elif method=="empirical":
        rank=baselines["B7_Empirical"]["ranking"]
    elif method in ("a0","a1"):
        rank=models[method[1:]]["ranking"]
    elif method=="joint":
        rank=variants["D4"]["point_ranking"]
    elif method=="joint_cautious":
        rank=variants["D4"]["cautious_ranking"]
    elif method=="joint_scout":
        if "D6" not in variants or forecast["charged_scout_gpu_s"]<=0:
            raise ValueError("A claimed scout policy requires a costed Native scout cohort.")
        rank=variants["D6"]["cautious_ranking"]
        template=dict(template,scout_cost_gpu_s=forecast["charged_scout_gpu_s"])
    else:
        raise ValueError("Unknown forecast ranker.")
    keep=[ids[k] for k in rank if k in ids]
    if method=="triinfer" and not keep:
        raise ValueError("TriInfer-style stage replay has no profiled compatible candidate.")
    verified=forecast["original"]["compatible"]
    pool={v for k,v in ids.items() if k in verified}
    # Keep contenders not covered by a historical calibration in the pool.
    # Only an explicit structural infeasibility can eliminate a candidate.
    order=list(dict.fromkeys([*keep,*[k for k in template["candidates"] if k in pool]]))
    return validate(dict(template,candidates={k:template["candidates"][k] for k in order},
                         original_ranking=rank,ranking_policy=method))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("forecast","template","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--rank",choices=RANKINGS,required=True)
    p.add_argument("--budget-scale",type=float,default=1.)
    a=p.parse_args()
    source=json.loads(a.forecast.read_text())
    plan=json.loads(a.template.read_text())
    if (plan["gpus"]!=source["original"]["physical_gpus"] or plan["pair"]!=source["workload"]["pair"]
            or plan["deadline"]!=source["workload"]["deadline"] or plan["params"]["qps"]!=source["workload"]["qps"]
            or plan["params"]["algorithm"]!=source["workload"]["algorithm"]
            or plan["params"]["width"]!=source["workload"]["width"]
            or plan["params"]["verify_every"]!=source["workload"]["interval"]):
        p.error("Use a profile for the same rules, model pair, and physical GPU set.")
    plan["budget_gpu_s"]*=a.budget_scale
    result=transform(source,plan,a.rank)
    result["source_sha256"]={str(q):sha(q) for q in (a.forecast,a.template)}
    save(a.out,result)


if __name__=="__main__":
    main()
