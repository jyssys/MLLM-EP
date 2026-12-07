"""Prepare comparable development profiles with a fixed open-loop prefix."""

import argparse
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save
from ..pdv_capacity_aware_placement.plans import arm, suite


CONTROLS={"agg2":"pdv,pdv","gen_v":"pd,v","pv_d":"pv,d"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--pair",choices=("m1","m3"),required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--observer",action="store_true")
    p.add_argument("--revision",type=int,default=2)
    a=p.parse_args()
    root=a.root/"design"
    if a.observer:
        data,qps,deadline,count="math",2.2,30,128
        if a.pair!="m1":
            p.error("The observer control uses M1.")
        stage="observer"
    else:
        data,qps,deadline=("math",3.05,30) if a.pair=="m1" else ("omni",1.1,60)
        count=512
        stage="prefix"
    name=f"{a.pair}_dev_pdvu_{stage}_p{a.revision}"
    cfg=root/(name+"_profile.json")
    path=root/(name+".json")
    if path.exists() or cfg.exists():
        p.error("Use new suite and profile paths.")
    save(cfg,dict(mode="record",deadline_s=deadline,min_rung=32,max_rung=count))
    extra=("--warm-open-loop","--arrival-kind","constant")
    control=("--prefix-config",str(cfg))
    common=dict(qps=qps,count=count,manifest=f"pdvu_{data}_dev_load512",
                warm=48,warm_manifest=f"pdvu_{data}_cal",arrival_seed=712901)
    selected=arm("prefix",a.pair,**common,extra=(*extra,*control))
    if a.observer:
        selected=arm("profile",a.pair,**common,extra=(*extra,*control))
        clean=root/(name+"_clean.json")
        save(clean,dict(mode="clean",deadline_s=deadline,min_rung=32,max_rung=count))
        arms=[arm(k,a.pair,**common,extra=(*extra,"--prefix-config",str(clean)))
              for k in ("clean_first","clean_last")]
        cases=suite(a.pair,{"gen_v":"pd,v"},[arms[0],selected,arms[1]],port=a.port)
    else:
        cases=suite(a.pair,CONTROLS,[selected],port=a.port)
    save(path,cases)
    print(path)


if __name__=="__main__":
    main()
