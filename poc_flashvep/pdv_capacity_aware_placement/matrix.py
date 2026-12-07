"""Generate matched development suites with recorded analytical scope."""

import argparse
import json
from pathlib import Path

from .plans import PAIRS, TWO, arm, first, suite


THREE = {
    "agg3":"pdv,pdv,pdv", "hybrid_2g1v":"pd,pd,v", "hybrid_1g2v":"pd,v,v",
    "partial_1p2dv":"p,dv,dv", "partial_2p1dv":"p,p,dv",
    "partial_2pv1d":"pv,pv,d", "partial_1pv2d":"pv,d,d", "full_1p1d1v":"p,d,v",
}
FOUR = {
    "agg4":"pdv,pdv,pdv,pdv", "hybrid_3g1v":"pd,pd,pd,v", "hybrid_2g2v":"pd,pd,v,v",
    "partial_2p2dv":"p,p,dv,dv", "partial_2pv2d":"pv,pv,d,d",
    "full_1p2d1v":"p,d,d,v", "full_1p1d2v":"p,d,v,v", "full_2p1d1v":"p,p,d,v",
}
SCALE = {
    6:{
        "agg6":"pdv,pdv,pdv,pdv,pdv,pdv", "hybrid_4g2v":"pd,pd,pd,pd,v,v",
        "hybrid_3g3v":"pd,pd,pd,v,v,v", "full_1p3d2v":"p,d,d,d,v,v",
        "full_2p2d2v":"p,p,d,d,v,v", "partial_2pv4d":"pv,pv,d,d,d,d",
    },
    8:{
        "agg8":"pdv,pdv,pdv,pdv,pdv,pdv,pdv,pdv", "hybrid_6g2v":"pd,pd,pd,pd,pd,pd,v,v",
        "hybrid_5g3v":"pd,pd,pd,pd,pd,v,v,v", "full_1p5d2v":"p,d,d,d,d,d,v,v",
        "full_2p4d2v":"p,p,d,d,d,d,v,v", "partial_2pv6d":"pv,pv,d,d,d,d,d,d",
    },
}


def load2(pair, seed):
    if pair not in ("m1","m3"):
        raise ValueError("The initial 2GPU sustained grid is for the main scoring pairs.")
    medium,high=(2.25,3.5) if pair=="m1" else (1.75,2.75)
    return TWO,[
        arm("beam4_1_short_reference",pair,qps=medium,count=96,manifest="cap_cal_load512",arrival_seed=seed),
        arm("beam4_1_long_reference",pair,qps=medium,count=512,manifest="cap_cal_load512",arrival_seed=seed),
        arm("beam4_1_long_high",pair,qps=high,count=512,manifest="cap_cal_load512",arrival_seed=seed),
        arm("bon4_long_high",pair,algorithm="bon",qps=high,count=512,manifest="cap_cal_load512",arrival_seed=seed),
    ]


def screen(pair, n, seed):
    group = {3:THREE,4:FOUR,**SCALE}[n]
    mid, high = {3:(2.5,4.),4:(3.,5.),6:(4.,6.),8:(5.,8.)}[n]
    if pair=="m3":
        mid,high=mid*.80,high*.80
    arms = [
        arm("bon4_medium",pair,algorithm="bon",qps=mid,arrival_seed=seed),
        arm("beam4_g1_medium",pair,qps=mid,arrival_seed=seed),
        arm("beam4_g1_high",pair,qps=high,arrival_seed=seed),
        arm("beam4_g4_high",pair,qps=high,verify_every=4,arrival_seed=seed),
    ]
    return group,arms


def horizons(pair, n, seed):
    if n not in (3,4):
        raise ValueError("Run the wide long-horizon stage on 3 or 4 GPUs.")
    medium,high=(2.5,4.) if n==3 else (3.5,5.)
    if pair=="m3":
        medium,high=medium*.8,high*.8
    names=("agg3","hybrid_2g1v","hybrid_1g2v","full_1p1d1v") if n==3 else (
        "agg4","hybrid_3g1v","hybrid_2g2v","full_1p2d1v","full_1p1d2v")
    layouts={k: (THREE if n==3 else FOUR)[k] for k in names}
    arms=[
        arm("beam4_1_high_short",pair,count=96,qps=high,arrival_seed=seed,manifest="cap_dev_load1024"),
        arm("beam4_1_medium_512",pair,count=512,qps=medium,arrival_seed=seed,manifest="cap_dev_load512"),
        arm("beam4_1_high_1024",pair,count=1024,qps=high,arrival_seed=seed,manifest="cap_dev_load1024"),
        arm("beam4_4_high_512",pair,count=512,qps=high,verify_every=4,arrival_seed=seed,manifest="cap_dev_load512"),
        arm("bon4_high_512",pair,count=512,qps=high,algorithm="bon",arrival_seed=seed,manifest="cap_dev_load512"),
    ]
    return layouts,arms


def intensity(pair, seed):
    if pair not in ("m1","m3"):
        raise ValueError("Use fixed Scoring PRM weights for intensity controls.")
    low=.9
    arms=[
        arm(f"bon{b}_low",pair,algorithm="bon",width=b,count=48,qps=low,arrival_seed=seed)
        for b in (2,4,8)
    ]
    arms += [
        arm(f"beam{b}_g{k}_low",pair,width=b,verify_every=k,count=48,qps=low,arrival_seed=seed)
        for b,k in ((2,1),(4,1),(8,1),(4,2),(4,4))
    ]
    arms += [arm("branching4_low",pair,algorithm="branching",count=48,qps=low,arrival_seed=seed)]
    return {k:TWO[k] for k in ("gen_v","agg2")},arms


def observation(pair, seed):
    base = dict(count=96,qps=2.5,arrival_seed=seed,manifest="cap_dev")
    rows=[
        arm("clean1",pair,**base),
        arm("sampled",pair,**base,extra=("--counter-period","6")),
        arm("clean2",pair,**base),
        arm("mixed_constant",pair,**base,extra=("--arrival-kind","constant","--bon-fraction",".5")),
        arm("mixed_bursty",pair,**base,extra=("--arrival-kind","bursty","--bon-fraction",".5")),
    ]
    return {"full_1p1d1v":THREE["full_1p1d1v"]},rows


def mixload(pair, n, seed):
    if n not in (3,4):
        raise ValueError("Use a matched three- or four-GPU mixed load.")
    base=THREE if n==3 else FOUR
    selected=("agg3","hybrid_2g1v","hybrid_1g2v","full_1p1d1v") if n==3 else (
        "agg4","hybrid_3g1v","hybrid_2g2v","full_1p1d2v")
    q=(3.5 if n==3 else 4.5)*(1. if pair=="m1" else .8)
    shared=dict(count=512,qps=q,arrival_seed=seed,manifest="cap_dev_load512")
    rows=[
        arm("beam_constant",pair,**shared,extra=("--arrival-kind","constant")),
        arm("beam_bursty",pair,**shared,extra=("--arrival-kind","bursty")),
        arm("mixed_constant",pair,**shared,extra=("--arrival-kind","constant","--bon-fraction",".5")),
        arm("mixed_bursty",pair,**shared,extra=("--arrival-kind","bursty","--bon-fraction",".5")),
    ]
    return {k:base[k] for k in selected},rows


def large_tp(seed):
    group={"hybrid_2g2v_tp1":"pd,pd,v,v","hybrid_2g1v_tp2":"pd,pd,v,v",
           "full_1p1d2v_tp1":"p,d,v,v","full_1p1d1v_tp2":"p,d,v,v"}
    rows=[
        arm("beam2_g1_medium", "m5", width=2,qps=2.5,count=96,arrival_seed=seed),
        arm("beam2_g1_high", "m5", width=2,qps=4.,count=96,arrival_seed=seed),
        arm("beam2_g1_long", "m5", width=2,qps=4.,count=512,arrival_seed=seed,manifest="cap_cal_load512"),
    ]
    config=PAIRS["m5"].worker_args()
    settings={name:[*config,"--v-tp","2","--v-utilization","0.55"] if name.endswith("_tp2")
              else config for name in group}
    return group,rows,settings


def large_tp_agg(seed):
    _,rows,_=large_tp(seed)
    flags=list(PAIRS["m5"].worker_args())
    # Match total explicit KV to two TP1 generator and two TP1 V replicas.
    flags[flags.index("--gen-kv")+1]="6"
    flags[flags.index("--v-kv")+1]="2"
    flags.extend(("--gen-tp","2","--v-tp","2","--v-utilization","0.60"))
    return {"agg_2g2v_both_tp2":"pdv,pdv,pdv,pdv"},rows,{"agg_2g2v_both_tp2":flags}


def scale(pair,n,seed):
    if pair!="m1" or n not in SCALE:
        raise ValueError("Use M1 and a declared 6/8-GPU scaling scope.")
    medium,high={6:(3.75,5.75),8:(4.75,7.25)}[n]
    rows=[
        arm("bon4_medium",pair,algorithm="bon",qps=medium,count=96,arrival_seed=seed),
        arm("beam4_g1_high_short",pair,qps=high,count=96,arrival_seed=seed,manifest="cap_cal_load512"),
        arm("beam4_g1_high_long",pair,qps=high,count=512,arrival_seed=seed,manifest="cap_cal_load512"),
    ]
    return SCALE[n],rows


def resident(pair,n,seed):
    if pair not in ("m1","m3","m5") or n!=4:
        raise ValueError("The two resident verifier control uses four GPUs.")
    q={"m1":4.5,"m3":3.75,"m5":3.75}[pair]
    width=2 if pair=="m5" else 4
    shared=dict(width=width,qps=q,count=512,arrival_seed=seed,manifest="cap_dev_load512")
    cases=[arm("both_first",pair,**shared),
           arm("fixed_v6",pair,**shared,extra=("--v-gpu","6")),
           arm("fixed_v7",pair,**shared,extra=("--v-gpu","7")),
           arm("both_last",pair,**shared)]
    return {"fixed_resident":"pd,pd,v,v"},cases


def generative(pair,n,seed):
    if pair not in ("m2","m4") or n!=2:
        raise ValueError("Use two GPU groups for the generative calibration.")
    layouts={k:TWO[k] for k in ("agg2","gen_v","pv_d")}
    lo,hi=(.09,.14) if pair=="m2" else (.08,.13)
    share=dict(count=48,arrival_seed=seed,warm=10,manifest="cap_dev")
    rows=[
        arm("beam2_g4_low",pair,width=2,verify_every=4,qps=lo,**share),
        arm("beam2_g4_high",pair,width=2,verify_every=4,qps=hi,**share),
        arm("bon2_high",pair,algorithm="bon",width=2,qps=hi,**share),
    ]
    flags=PAIRS[pair].worker_args()
    settings=({k:[*flags,"--v-utilization","0.47"] for k in layouts} if pair=="m4" else None)
    return layouts,rows,settings


def contests(pair,n,seed):
    if pair not in ("m1","m3") or n!=2:
        raise ValueError("Use the two scoring-model budgets on the historical contest controls.")
    shared=dict(count=48,arrival_seed=seed,warm=24)
    return {k:TWO[k] for k in ("agg2","gen_v")},[
        arm("aime24_beam4",pair,manifest="aime24_history",qps=1.1,**shared),
        arm("aime25_beam4_g4",pair,manifest="aime25_history",verify_every=4,qps=1.25,**shared),
        arm("amc23_bon4",pair,manifest="amc23_history",algorithm="bon",qps=1.5,**shared),
    ]


def generator_active(pair,n,seed):
    if pair!="m1" or n!=4:
        raise ValueError("Use M1 with two resident generator lanes and two V replicas.")
    shared=dict(count=512,arrival_seed=seed,manifest="cap_dev_load512",algorithm="bon",qps=3.5)
    # Prefer explicit constant arrivals in all arms to take the same outer
    # client path, with or without the routing override.
    base=["--arrival-kind","constant"]
    return {"fixed_resident":"pd,pd,v,v"},[
        arm("both_gen",pair,**shared,extra=base),
        arm("only_gen4",pair,**shared,extra=[*base,"--active-gen-gpu","4"]),
        arm("only_gen5",pair,**shared,extra=[*base,"--active-gen-gpu","5"]),
    ]


def scale_matched(pair,n,seed):
    if pair!="m1":
        raise ValueError("Use one frozen model pair for the same-trace scaling control.")
    layouts={2:TWO,3:THREE,4:FOUR,**SCALE}[n]
    target={
        2:("agg2","gen_v"),3:("agg3","hybrid_2g1v","full_1p1d1v"),
        4:("agg4","hybrid_2g2v","full_1p1d2v"),
        6:("agg6","hybrid_4g2v","full_2p2d2v"),
        8:("agg8","hybrid_5g3v","full_2p4d2v"),
    }[n]
    rows=[
        arm("beam4_g1_matched",pair,qps=3.2,count=128,arrival_seed=seed,manifest="cap_dev_load512",
            warm=48,warm_manifest="cap_warm_load64"),
    ]
    return {k:layouts[k] for k in target},rows


def warm_bon(pair,n,seed):
    if pair not in ("m1","m3") or n not in (3,4):
        raise ValueError("Use a declared scoring pair and a tested 3/4-GPU screen.")
    base,_=screen(pair,n,seed)
    q=2.5 if n==3 else 3.
    q*=1. if pair=="m1" else .8
    rows=[arm("bon4_representative_warm",pair,algorithm="bon",qps=q,arrival_seed=seed,
              warm=64,warm_manifest="cap_warm_load64")]
    return base,rows


def warm_shape(pair,n,seed):
    if n!=4:
        raise ValueError("Use the four-GPU shape warm-up control.")
    base,rows=warm_bon(pair,n,seed)
    tags=("agg4","hybrid_3g1v","full_2p1d1v") if pair=="m1" else ("agg4","hybrid_3g1v")
    row={**rows[0],"name":"bon4_representative_warm_open_loop",
         "args":[*rows[0]["args"],"--warm-open-loop"]}
    return {tag:base[tag] for tag in tags},[row]


def science_screen(pair,n,seed):
    if pair!="m4" or n!=2:
        raise ValueError("Use the larger generator and generative verifier validity control.")
    base=dict(count=24,arrival_seed=seed,manifest="science_dev",warm=8,qps=.085)
    rows=[
        arm("cot_reference",pair,algorithm="cot",width=1,**base),
        arm("bon2_screen",pair,algorithm="bon",width=2,**base),
        arm("beam2_g4_screen",pair,width=2,verify_every=4,**base),
    ]
    return {"gen_v":TWO["gen_v"]},rows,{"gen_v":[*PAIRS[pair].worker_args(),"--v-utilization","0.47"]}


def pressure_calibration(pair,n,seed):
    size=512
    if n==2 and pair in ("m1","m3"):
        base=TWO
        tags=("agg2","gen_v","pv_d","p_dv")
        q=2.70 if pair=="m1" else 2.10
    elif pair=="m1" and n in (3,4):
        base=THREE if n==3 else FOUR
        tags=(("agg3","hybrid_2g1v","hybrid_1g2v","full_1p1d1v") if n==3 else
              ("agg4","hybrid_3g1v","hybrid_2g2v","full_1p2d1v","full_1p1d2v"))
        q=4.65 if n==3 else 5.85
    elif pair=="m1" and n in (6,8):
        base=SCALE[n]
        tags=(("agg6","hybrid_4g2v","hybrid_3g3v","full_2p2d2v") if n==6 else
              ("agg8","hybrid_6g2v","hybrid_5g3v","full_2p4d2v"))
        q,size=(5.65 if n==6 else 6.75),1024
    else:
        raise ValueError("Use a separate scoring-pair operating-point calibration.")
    return {k:base[k] for k in tags},[
        arm("beam4_g1_pressure_calibration",pair,count=size,qps=q,arrival_seed=seed,
            manifest=f"cap_cal_load{size}",warm=48,warm_manifest="cap_warm_load64"),
    ]


def pressure_bridge(pair,n,seed):
    if pair!="m1" or n!=2:
        raise ValueError("Use the registered M1 two-GPU pressure bridge.")
    return {k:TWO[k] for k in ("agg2","gen_v")},[
        arm("beam4_g1_pressure_bridge",pair,count=512,qps=3.1,arrival_seed=seed,
            manifest="cap_cal_load512",warm=48,warm_manifest="cap_warm_load64")]


def cache_control(pair,n,seed):
    if pair!="m1" or n!=2:
        raise ValueError("The APC intervention is a two-GPU M1 diagnostic.")
    cases={"p_dv_apc":TWO["p_dv"],"p_dv_no_apc":TWO["p_dv"],
           "pv_d_no_apc":TWO["pv_d"],"pv_d_apc":TWO["pv_d"]}
    base=dict(count=128,arrival_seed=seed,manifest="cap_dev_load512",warm=48,warm_manifest="cap_warm_load64")
    arms=[arm("beam4_q225",pair,qps=2.25,**base),arm("beam4_q350",pair,qps=3.50,**base)]
    worker=PAIRS[pair].worker_args()
    settings={key:[*worker,"--no-gen-apc"] if key.endswith("_no_apc") else worker for key in cases}
    return cases,arms,settings


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("sustained2","screen","horizons","intensity","observer","mixload","m5_tp",
                                     "scale","resident","generative","generative_retry","contests","generator_active",
                                     "scale_matched","warm_bon","warm_shape","science_screen","m5_tp_agg","pressure_calibration",
                                     "pressure_bridge",
                                     "cache_control"),
                   required=True)
    p.add_argument("--pair",choices=PAIRS,required=True)
    p.add_argument("--budget",type=int,choices=(2,3,4,6,8),required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--case",action="append",default=[])
    a=p.parse_args()
    settings=None
    if a.stage in ("m5_tp","m5_tp_agg"):
        if a.pair!="m5" or a.budget!=4:
            p.error("The 34B TP calibration uses pair M5 and four GPUs.")
        group,arms,settings=(large_tp(a.seed) if a.stage=="m5_tp" else large_tp_agg(a.seed))
    elif a.stage=="generative":
        group,arms,settings=generative(a.pair,a.budget,a.seed)
    elif a.stage=="generative_retry":
        if a.pair!="m4" or a.budget!=2:
            p.error("This retry addresses only the observed M4 reservation error.")
        group,arms=first(a.pair)
        arms=arms[:2]
        settings={k:[*PAIRS[a.pair].worker_args(),"--v-utilization","0.47"] for k in group}
    elif a.stage=="science_screen":
        group,arms,settings=science_screen(a.pair,a.budget,a.seed)
    elif a.stage=="cache_control":
        group,arms,settings=cache_control(a.pair,a.budget,a.seed)
    else:
        group,arms={
            "sustained2":lambda:load2(a.pair,a.seed),
            "screen":lambda:screen(a.pair,a.budget,a.seed),
            "horizons":lambda:horizons(a.pair,a.budget,a.seed),
            "intensity":lambda:intensity(a.pair,a.seed),
            "observer":lambda:observation(a.pair,a.seed),
            "mixload":lambda:mixload(a.pair,a.budget,a.seed),
            "scale":lambda:scale(a.pair,a.budget,a.seed),
            "resident":lambda:resident(a.pair,a.budget,a.seed),
            "contests":lambda:contests(a.pair,a.budget,a.seed),
            "generator_active":lambda:generator_active(a.pair,a.budget,a.seed),
            "scale_matched":lambda:scale_matched(a.pair,a.budget,a.seed),
            "warm_bon":lambda:warm_bon(a.pair,a.budget,a.seed),
            "warm_shape":lambda:warm_shape(a.pair,a.budget,a.seed),
            "pressure_calibration":lambda:pressure_calibration(a.pair,a.budget,a.seed),
            "pressure_bridge":lambda:pressure_bridge(a.pair,a.budget,a.seed),
        }[a.stage]()
    if a.case:
        group={k:group[k] for k in a.case}
    if any(len(x.split(","))!=a.budget for x in group.values()):
        p.error("Each layout must use the declared physical GPU count.")
    with a.out.open("x") as f:
        json.dump(suite(a.pair,group,arms,port=a.port,settings=settings),f,indent=2)


if __name__=="__main__":
    main()
