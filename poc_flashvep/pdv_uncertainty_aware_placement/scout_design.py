"""Register disjoint prospectively measured scouts and demand targets."""

import argparse
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save
from ..pdv_capacity_aware_placement.plans import arm, suite


def make(pair, port):
    specs=(("math",8,2),("omni",4,1),("omni",2,4))
    qps=.85 if pair=="m1" else .55
    jobs=[]
    for i,(data,width,gap) in enumerate(specs):
        for split,count,seed in (("scout",32,727535),("dev",48,727603)):
            jobs.append(arm(f"{data}_b{width}_g{gap}_{split}",pair,qps=qps,count=count,
                            width=width,verify_every=gap,manifest=f"pdvu_{data}_{split}",
                            warm=32,warm_manifest=f"pdvu_{data}_cal",arrival_seed=seed+i,
                            extra=("--warm-open-loop","--arrival-kind","constant")))
    return suite(pair,{"gen_v":"pd,v"},jobs,port=port)


def make_early(pair,port):
    jobs=[]
    for n in (8,16):
        jobs.append(arm(f"omni_early_{n}",pair,qps=.85 if pair=="m1" else .55,count=n,
                         manifest="pdvu_omni_scout",warm=32,warm_manifest="pdvu_omni_cal",
                         arrival_seed=727536,extra=("--warm-open-loop","--arrival-kind","constant",
                                                        "--scout-rounds","2")))
    return suite(pair,{"gen_v":"pd,v"},jobs,port=port)


def make_solo(pair,port,count):
    job=arm(f"omni_full_{count}",pair,qps=.85 if pair=="m1" else .55,count=count,
            manifest="pdvu_omni_scout",warm=32,warm_manifest="pdvu_omni_cal",
            arrival_seed=727536,extra=("--warm-open-loop","--arrival-kind","constant"))
    return suite(pair,{"gen_v":"pd,v"},[job],port=port)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",choices=("m1","m3"),required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--early",action="store_true")
    mode.add_argument("--solo",type=int,choices=(4,8,16,32))
    a=p.parse_args()
    if a.solo is not None:
        config=make_solo(a.pair,a.port,a.solo)
    else:
        config=(make_early if a.early else make)(a.pair,a.port)
    save(a.out,config)


if __name__=="__main__":
    main()
