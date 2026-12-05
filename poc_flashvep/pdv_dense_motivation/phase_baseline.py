"""Restricted phase-demand capacity bound; not a reproduction of TriInfer."""

import argparse
from itertools import combinations
import json
from pathlib import Path


PHASES = "pdv"


def capacity(roles, demand, loss=None):
    """Fractional type capacities from the seven nonempty phase subsets."""
    loss=loss or {}
    cuts=[]
    for count in range(1,len(PHASES)+1):
        for group in combinations(PHASES,count):
            needed=sum(demand[x] for x in group)
            available=sum(loss.get(role,1.) for role in roles if set(role)&set(group))
            if needed:
                cuts.append((available/needed,"".join(group)))
    bound,bottleneck=min(cuts)
    return dict(ideal_req_per_s_bound=bound,limiting_phase_subset=bottleneck)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",type=Path,required=True)
    p.add_argument("--interference",type=Path)
    p.add_argument("--layout",action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    source=json.loads(a.profile.read_text())
    if (not source.get("qualified") or source.get("selected_role") or source.get("native_eager_control")
            or source.get("fixed_replay")
            or set(source.get("role_stats",{}))!=set(PHASES)):
        p.error("The bound requires a qualified native P/D/V capture with all three roles.")
    d={k:source["role_stats"][k]["gpu_s_per_offered"] for k in PHASES}
    reduced={}
    if a.interference:
        for x in json.loads(a.interference.read_text())["effects"]:
            mask=x["total_active"]
            if len(mask)>1:
                reduced[mask]=min(reduced.get(mask,1.),1./max(1.,x["host_p95_ratio"]))
    candidates=[]
    for layout in a.layout:
        roles=layout.split(",")
        if not all(role and set(role)<=set(PHASES) for role in roles):
            p.error(f"Invalid role list: {layout}")
        candidates.append(dict(layout=roles,demand_only=capacity(roles,d),weighted_proxy=capacity(roles,d,reduced)))
    with a.out.open("x") as f:
        json.dump(dict(evidence="STRUCTURAL_BOUND_AND_MODELED_PROXY",recorded_profile=str(a.profile),
                       demand_gpu_s_per_offered=d,proxy_reduction=reduced,candidates=candidates,
                       limitations="No batching feedback or time-to-final-answer prediction. The unweighted cut "
                       "bound ignores communication and scheduler latency. The weighted result uses host "
                       "microbenchmarks as penalties; it is not a measured physical capacity or TriInfer."),f,indent=2)


if __name__=="__main__":
    main()
