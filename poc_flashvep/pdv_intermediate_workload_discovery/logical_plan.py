"""Separate an independently scheduled V pool from its physical placement."""

import argparse
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save
from ..pdv_capacity_aware_placement.plans import arm, suite


def make(port,gpus,n,manifest,control,coalesce=False,long=False,qps=2.5,reverse=False,beam_only=False):
    n0,n1=gpus
    seed=788159
    common=dict(count=n,warm=40,warm_manifest="pdvi_math_warm",manifest=manifest,arrival_seed=seed)
    args=("--warm-open-loop","--arrival-kind","constant")
    if long:args+=("--counter-period","2")
    def one(name,alg,qps,extra=()):
        return arm(name,"m1",algorithm=alg,width=4,qps=qps,**common,extra=(*args,*extra))
    if control:
        def bind(g,v):
            return ("--active-gen-gpu",str(g),"--v-gpu",str(v))
        # Keep both models resident on both GPUs and use one active instance
        # of each. Rotate the execution side to expose device/NUMA bias.
        jobs=[one(f"{kind}_{g}_{label}","beam",1.6,bind(g,v))
              for kind,order in (("pre",[(n0,n0,"local"),(n0,n1,"split")]),
                                 ("post",[(n1,n0,"split"),(n1,n1,"local")]))
              for g,v,label in order]
        return suite("m1",{"fixed_resident":"pdv,pdv"},jobs,port=port)
    if coalesce:
        jobs=[]
        for label,alg,qps in (("bon","bon",2.5),("beam","beam",2.8)):
            for mode,switches in (("affinity",()),
                ("pool",("--verifier-routing","pool")),
                ("bounded_pool",("--verifier-routing","pool","--lazy-v-token-budget","2048",
                                 "--lazy-v-wait-ms","2"))):
                jobs.append(one(f"{label}_{mode}",alg,qps,switches))
        return suite("m1",{"agg2":"pdv,pdv"},jobs,port=port)
    if long:
        policy=[("beam","beam")] if beam_only else [("bon","bon"),("beam","beam")]
        if reverse:policy.reverse()
        agg=[one(f"{label}_{mode}",alg,qps,("--verifier-routing",mode))
             for label,alg in policy for mode in (("pool","affinity") if reverse else ("affinity","pool"))]
        separate=[one(f"{label}_dedicated",alg,qps) for label,alg in policy]
        cases=suite("m1",{"gen_v":"pd,v","agg2":"pdv,pdv"} if reverse else
                    {"agg2":"pdv,pdv","gen_v":"pd,v"},agg,port=port)
        next(x for x in cases if x["name"]=="gen_v")["arms"]=separate
        return cases
    work=[("bon_low","bon",1.25),("bon_medium","bon",2.5),
          ("beam_low","beam",1.25),("beam_near","beam",2.8)]
    routes=[one(f"{label}_{route}",alg,qps,("--verifier-routing",route))
            for label,alg,qps in work for route in ("affinity","pool")]
    split=[one(f"{label}_dedicated",alg,qps) for label,alg,qps in work]
    cases=suite("m1",{"agg2":"pdv,pdv"},routes,port=port)
    cases.extend([dict(name="gen_v",layout="pd,v",worker=cases[0]["worker"],arms=split)])
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--gpus",type=lambda s:tuple(map(int,s.split(","))),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--count",type=int,default=64)
    p.add_argument("--manifest",default="pdvi_math_cal")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--control",action="store_true")
    group.add_argument("--coalesce",action="store_true")
    group.add_argument("--long",action="store_true")
    p.add_argument("--qps",type=float,default=2.5)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--beam-only",action="store_true")
    a=p.parse_args()
    if len(set(a.gpus))!=2:
        p.error("Use the same two physical GPUs in all cases.")
    if a.long and (a.count<512 or a.qps<=0):
        p.error("Use a sustained cohort of at least 512 arrivals for the registered comparison.")
    if a.beam_only and not a.long:
        p.error("Use the beam-specific repeat only for the locked sustained comparison.")
    save(a.out,make(a.port,a.gpus,a.count,a.manifest,a.control,a.coalesce,a.long,a.qps,a.reverse,a.beam_only))


if __name__=="__main__":
    main()
