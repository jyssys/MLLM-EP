"""Seal a cohort, placement pool and policy budget before any Native decision."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import time

from ..pdv_capacity_aware_placement.demand import Workload
from ..pdv_capacity_aware_placement import optimizer
from ..pdv_capacity_aware_placement.placement import Placement
from ..pdv_capacity_aware_placement.plans import PAIRS, TWO, arm, suite
from .portfolio import METHODS, validate
from .trace_facts import DEADLINES


LAYOUTS={
    2:TWO,
    3:{"agg3":"pdv,pdv,pdv","h2v1":"pd,pd,v","h1v2":"pd,v,v","full":"p,d,v",
       "pv_d2":"pv,d,d","p_dv2":"p,dv,dv"},
    4:{"agg4":"pdv,pdv,pdv,pdv","h3v1":"pd,pd,pd,v","h2v2":"pd,pd,v,v",
       "h1v3":"pd,v,v,v","full":"p,d,d,v","full_v2":"p,d,v,v"},
    6:{"agg6":"pdv,pdv,pdv,pdv,pdv,pdv","h4v2":"pd,pd,pd,pd,v,v",
       "h3v3":"pd,pd,pd,v,v,v","full":"p,p,d,d,v,v"},
    8:{"agg8":"pdv,pdv,pdv,pdv,pdv,pdv,pdv,pdv","h6v2":"pd,pd,pd,pd,pd,pd,v,v",
       "h4v4":"pd,pd,pd,pd,v,v,v,v","full":"p,p,d,d,d,v,v,v"},
}


def gen_options(a, manifest):
    extra=[]
    if a.bon_fraction:
        extra+=["--bon-fraction",str(a.bon_fraction)]
    return dict(qps=a.qps,count=a.count,manifest=manifest,algorithm=a.search,width=a.width,
                verify_every=a.interval,warm=a.warm,warm_manifest=f"pdvu_{a.data}_cal",
                arrival_seed=a.seed,extra=extra)


def planned_baselines(a, layouts):
    if not a.bundle:
        return None
    bundle=json.loads(a.bundle.read_text())
    w=Workload(a.pair,a.search,a.width,a.interval,8,2,a.qps,a.target_count or a.count,
               a.deadline,len(a.gpus),arrival=a.arrival,bon_share=a.bon_fraction)
    index={Placement(tuple(v.split(","))).key:k for k,v in layouts.items()}
    d=optimizer.choose(bundle,w,tuple(a.gpus),levels=[0,1],candidate_keys=list(index),top_k=3)
    return dict(scope="FROZEN_HISTORICAL_REFERENCE",index=index,request=asdict(w),details=d,
                bundle_sha256=optimizer.sha(a.bundle))


def options():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--pair",choices=PAIRS,required=True)
    p.add_argument("--data",choices=("math","omni"),required=True)
    p.add_argument("--split",choices=("dev","profile","final","confirm"),required=True)
    p.add_argument("--manifest",help="Explicit file stem; must match the requested split.")
    p.add_argument("--layout",action="append",required=True)
    p.add_argument("--gpus",type=lambda s:tuple(map(int,s.split(","))),required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--qps",type=float,required=True)
    p.add_argument("--count",type=int,default=512)
    p.add_argument("--target-count",type=int)
    p.add_argument("--width",type=int,default=4)
    p.add_argument("--interval",type=int,default=1)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--deadline",type=int)
    p.add_argument("--warm",type=int,default=48)
    p.add_argument("--v-utilization",type=float,help="Apply the same Native verifier memory limit to all layouts.")
    p.add_argument("--search",choices=("bon","beam"),default="beam")
    p.add_argument("--arrival",choices=("constant","poisson","bursty"),default="constant")
    p.add_argument("--bon-fraction",type=float,default=0.)
    p.add_argument("--bundle",type=Path)
    p.add_argument("--portfolio",choices=METHODS)
    p.add_argument("--record-prefix",action="store_true")
    p.add_argument("--budget-gpu-s",type=float,default=1800.)
    p.add_argument("--scout-gpu-s",type=float,default=0.)
    p.add_argument("--overhead-s",type=float,default=160.)
    p.add_argument("--min-rung",type=int,default=64)
    p.add_argument("--candidate-limit",type=int,choices=(1,2,3,4),default=3)
    p.add_argument("--decision-file",type=Path,action="append",default=[])
    return p


def main():
    p=options()
    a=p.parse_args()
    a.deadline=a.deadline or DEADLINES[a.pair]
    if (tuple(sorted(set(a.gpus)))!=a.gpus or len(a.gpus) not in LAYOUTS or
            not set(a.layout)<=LAYOUTS[len(a.gpus)].keys() or len(set(a.layout))!=len(a.layout)):
        p.error("Use a unique sorted physical set and named layouts for that GPU budget.")
    if a.split in ("final","confirm") and (a.portfolio or not a.decision_file):
        p.error("Seal choice receipts before creating a final native cohort.")
    if a.portfolio and a.qps<=0:
        p.error("Portfolio profiles require open-loop arrival.")
    if a.v_utilization is not None and not 0<a.v_utilization<1:
        p.error("Use an explicit verifier utilization fraction between zero and one.")
    if a.v_utilization is not None and (a.portfolio or a.record_prefix or a.split in ("final","confirm")):
        p.error("The verifier utilization override uses the pinned TP development control, without prefix replay.")
    layouts={k:LAYOUTS[len(a.gpus)][k] for k in a.layout}
    manifest=a.manifest or f"pdvu_{a.data}_{a.split}"+(f"_load{a.count}" if a.count>128 else "")
    if not manifest.startswith(f"pdvu_{a.data}_{a.split}"):
        p.error("The manifest must be in its locked split.")
    source=a.root/"workloads"/(manifest+".json")
    rows=json.loads(source.read_text())["rows"]
    if len(rows)<a.count:
        p.error("The selected manifest does not have the registered count.")
    opts=gen_options(a,manifest)
    runtime=({k:[*PAIRS[a.pair].worker_args(),"--v-utilization",str(a.v_utilization)] for k in layouts}
              if a.v_utilization is not None else None)
    reference=planned_baselines(a,layouts)
    if a.portfolio:
        model=json.loads((a.root/"snapshot_map.json").read_text())
        item=PAIRS[a.pair]
        config=dict(method=a.portfolio,gpus=a.gpus,pair=a.pair,candidates=layouts,
                    port=a.port,arrival=a.arrival,deadline=a.deadline,max_rung=a.count,min_rung=a.min_rung,
                    budget_gpu_s=a.budget_gpu_s,scout_cost_gpu_s=a.scout_gpu_s,overhead_reserve_s=a.overhead_s,
                    candidate_limit=a.candidate_limit,
                    manifests=str(a.root/"workloads"),params=opts,
                    generator=model[item.generator],verifier=model[item.verifier],runtime=runtime)
        validate(config)
    else:
        if a.bon_fraction and not a.record_prefix:
            p.error("Record the fixed mixed frame when running standalone mixed controls.")
        opts["extra"]+=["--warm-open-loop","--arrival-kind",a.arrival]
        if a.record_prefix:
            cfg=a.out.with_suffix(".prefix.json")
            optimizer.save(cfg,dict(mode="record",deadline_s=a.deadline,min_rung=32,max_rung=a.count))
            opts["extra"]+=["--prefix-config",str(cfg),"--mix-frame-count",str(a.target_count or a.count)]
        config=suite(a.pair,layouts,[arm("measured",a.pair,**opts)],port=a.port,settings=runtime)
    optimizer.save(a.out,config)
    optimizer.save(a.out.with_suffix(".registration.json"),dict(
        epoch=time(),command=vars(a)|{"root":str(a.root),"out":str(a.out),
             "bundle":str(a.bundle) if a.bundle else None,"decision_file":[str(x) for x in a.decision_file]},
        source_sha256=optimizer.sha(source),plan_sha256=optimizer.sha(a.out),
        related_decisions_sha256={str(x):optimizer.sha(x) for x in a.decision_file},
        evidence="PRELAUNCH_REGISTRATION",baseline=reference))


if __name__=="__main__":
    main()
