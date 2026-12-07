"""Register one same-budget 34B verifier TP transfer test (development only)."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.demand import Workload
from ..pdv_capacity_aware_placement.matrix import large_tp, large_tp_agg
from ..pdv_capacity_aware_placement.optimizer import choose, save, sha
from ..pdv_capacity_aware_placement.placement import Placement
from ..pdv_capacity_aware_placement.plans import arm, suite


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out","bundle"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    a=p.parse_args()
    gpus=tuple(map(int,a.gpus.split(",")))
    if len(gpus)!=4 or gpus!=tuple(sorted(set(gpus))) or not set(gpus)<=set(range(8)):
        p.error("Declare four exact, sorted, approved physical GPUs.")
    seed=743197
    separate,_,sc=large_tp(seed)
    aggregate,_,ac=large_tp_agg(seed)
    tags=("hybrid_2g2v_tp1","hybrid_2g1v_tp2","agg_2g2v_both_tp2")
    layouts={k:({**separate,**aggregate})[k] for k in tags}
    configs={k:({**sc,**ac})[k] for k in tags}
    candidate={k:Placement(tuple(layouts[k].split(",")),gp,vp).key
               for k,gp,vp in zip(tags,(1,1,2),(1,2,2),strict=True)}
    workloads=[arm("beam2_g1_"+t,"m5",width=2,qps=q,count=128,
                   manifest="pdvu_math_dev_load512",warm=32,warm_manifest="pdvu_math_cal",
                   arrival_seed=seed,extra=("--warm-open-loop","--arrival-kind","constant"))
               for t,q in (("moderate",1.60),("pressure",3.20))]
    source=a.root/"workloads"/"pdvu_math_dev_load512.json"
    model=json.loads(a.bundle.read_text())
    forecasts=[]
    for q in (1.60,3.20):
        d=Workload("m5","beam",2,1,8,2,q,128,60,4)
        res=choose(model,d,gpus,levels=[0,1,3],candidate_keys=list(candidate.values()),
                   tp_pairs=((1,1),(1,2),(2,2)))
        forecasts.append(dict(workload=asdict(d),forecast=res))
    save(a.out,suite("m5",layouts,workloads,port=a.port,settings=configs))
    save(a.out.with_suffix(".registration.json"),dict(
        scope="DEVELOPMENT_NATIVE_TP_TRANSFER",spans_qps=[1.60,3.20],
        physical_gpus=gpus,source_manifest_sha256=sha(source),bundle_sha256=sha(a.bundle),
        suite_sha256=sha(a.out),candidate_ids=candidate,forecasts=forecasts,
        caveat="TP degree, verifier replica count and model residency can change together. "
               "The 34B verifier uses the prior Native eager setting. This is not an axis-isolated held-out Method comparison."))


if __name__=="__main__":
    main()
