"""Register matched Native quality, sustained load and factorial comparisons."""

import argparse
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save
from ..pdv_capacity_aware_placement.plans import PAIRS, arm, suite
from .think_contract import MODES


LAYOUT={
    "agg2":"pdv,pdv","gen_v":"pd,v","p_dv":"p,dv","pv_d":"pv,d",
    "agg3":"pdv,pdv,pdv","p_d_v":"p,d,v","pd2v":"pd,pd,v","pdv2":"pd,v,v","p_dv2":"p,dv,dv",
    "pv2_d":"pv,pv,d","pv_d2":"pv,d,d",
    "agg4":"pdv,pdv,pdv,pdv","pd2v2":"pd,pd,v,v","pd3v":"pd,pd,pd,v",
    "pd_d_v":"p,d,d,v","p_d_vv":"p,d,v,v",
    "p2_d_v":"p,p,d,v","p_dv3":"p,dv,dv,dv","pv2_d2":"pv,pv,d,d",
}


def parse_policy(text):
    # name:search:width:verification interval:verifier mode:critique cap
    name,search,width,interval,mode,budget=text.split(":")
    w,g,b=map(int,(width,interval,budget))
    if (not name.isidentifier() or search not in ("cot","sc","bon","beam") or
            g not in (1,2,4,8) or w not in (1,2,4,8,16) or mode not in ("prm",*MODES)):
        raise ValueError(f"Invalid policy definition {text}.")
    return name,search,w,g,mode,b


def plan(a):
    config={k:LAYOUT[k] for k in a.layout}
    widths={len(x.split(",")) for x in config.values()}
    if len(widths)!=1:
        raise ValueError("Compare identical physical GPU budgets in this suite.")
    if not 0<a.count<=2048 or a.warm<24:
        raise ValueError("Declare an actual observation cohort and qualified warm-up.")
    ctrl=[]
    provider=PAIRS[a.pair]
    for name,search,width,gap,mode,n in map(parse_policy,a.policy):
        if (provider.model_kind=="think")!=(mode!="prm"):
            raise ValueError("Keep the same verifier checkpoint and runtime contract within this suite.")
        for rate_s in a.qps:
            rate=float(rate_s)
            tag=name if len(a.qps)==1 else (name+"_q"+rate_s.replace(".","p"))
            extra=["--warm-open-loop","--arrival-kind",a.arrival]
            extra+=["--rounds",str(a.rounds),"--step-tokens",str(a.step_tokens),
                    "--max-tokens",str(a.max_tokens),"--counter-period",str(a.counter_period)]
            if mode!="prm" and search not in ("cot","sc"):
                extra.extend(("--think-mode",mode,"--v-max-tokens",str(n)))
            if search=="sc":
                extra+=["--self-consistency"]
            kwargs=dict(qps=rate,count=a.count,manifest=a.manifest,warm=a.warm,
                  warm_manifest=a.warm_manifest,width=width,verify_every=gap,arrival_seed=a.seed)
            job=arm(tag,a.pair,algorithm="bon" if search=="sc" else search,**kwargs,extra=extra)
            if provider.model_kind=="think" and not mode.endswith("forced"):
                job["args"].remove("--think-forced-decision")
            ctrl.append(job)
    return suite(a.pair,config,ctrl,port=a.port)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",choices=("m1","m2","m3","m4"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--layout",choices=LAYOUT,action="append",required=True)
    p.add_argument("--policy",action="append",required=True)
    p.add_argument("--qps",action="append",required=True)
    p.add_argument("--warm",type=int,default=48)
    p.add_argument("--count",type=int,default=128)
    p.add_argument("--manifest",default="pdvi_math_cal")
    p.add_argument("--warm-manifest",default="pdvi_math_warm")
    p.add_argument("--arrival",choices=("constant","poisson","bursty"),default="constant")
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--step-tokens",type=int,default=512)
    p.add_argument("--max-tokens",type=int,default=1536)
    p.add_argument("--counter-period",type=float,default=0.)
    a=p.parse_args()
    save(a.out,plan(a))


if __name__=="__main__":
    main()
