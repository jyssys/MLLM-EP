"""Declare verifier budget controls and natural Native TTS work."""

import argparse
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save
from ..pdv_capacity_aware_placement.plans import PAIRS, arm, suite
from .think_contract import MODES


def fixed(model,port, *, selection="screen", count=24, policies=(),frame="process_olymp"):
    if model=="genprm15":
        cfg=PAIRS["m2"].worker_args()
        for option in ("--v-context","--v-batch"):
            cfg[cfg.index(option)+1]="16384"
        probes=[dict(name=f"card_{n}",manifest=f"{frame}_{selection}",runner="genprm",
                     args=["--count",str(count),"--budget",str(n)])
                for n in (1024,2048,8192)]
        return suite("m2",{"v":"v"},probes,port=port,settings={"v":cfg})
    scoring=model=="prm"
    if not policies:
        policies=([("natural",4096)] if scoring else
                  [("natural",n) for n in (64,128,256,512,1024,2048,4096)]+
                  [("legacy_forced",4096),("aligned_forced",4096),("concise",1024)])
    kind="prm" if scoring else "think"
    context=4096 if scoring else 8192
    arms=[]
    for mode,n in policies:
        args=[x for k,v in (("verifier",kind),("context",context),("count",count),("mode",mode),
                            ("budget",n),("batch",8)) for x in ("--"+k,str(v))]
        arms.append(dict(name=f"{mode}_{n}",manifest=f"{frame}_{selection}",runner="contractbench",args=args))
    return suite("m1" if scoring else "m2",{"v":"v"},arms,port=port)


def scoring(port, pair):
    n=64
    common=dict(count=n,manifest="pdvi_math_screen",warm=32,warm_manifest="pdvi_math_warm",arrival_seed=785763)
    qps=.95 if pair=="m1" else .65
    jobs=[
        arm("cot",pair,algorithm="cot",width=1,qps=qps,**common,extra=("--warm-open-loop",)),
        arm("sc8",pair,algorithm="bon",width=8,qps=qps,**common,
            extra=("--warm-open-loop","--self-consistency")),
        arm("bon8",pair,algorithm="bon",width=8,qps=qps,**common,extra=("--warm-open-loop",)),
        *[arm(f"beam{width}_g{gap}",pair,width=width,verify_every=gap,qps=qps,**common,
              extra=("--warm-open-loop",)) for width,gap in ((4,1),(8,1),(8,2),(8,4),(8,8))]
    ]
    return suite(pair,{"gen_v":"pd,v"},jobs,port=port)


def live_think(port, pair, model):
    policy={
        "think15":(("bon",2,1,"natural",4096,.38),("bon",4,1,"natural",4096,.32),
                   ("beam",2,4,"natural",4096,.19)),
        "think7":(("bon",2,1,"natural",4096,.30),("bon",4,1,"natural",4096,.23),
                  ("beam",2,4,"natural",4096,.14)),
        "think14":(("bon",2,1,"legacy_forced",4096,.18),("bon",2,1,"natural",4096,.18),
                   ("bon",2,1,"natural",2048,.18)),
    }[model]
    jobs=[]
    for algorithm,width,gap,mode,budget,rate in policy:
        forced=mode.endswith("forced")
        extra=["--warm-open-loop","--think-mode",mode,"--v-max-tokens",str(budget)]
        job=arm(f"{algorithm}{width}_g{gap}_{mode}_{budget}",pair,algorithm=algorithm,
                width=width,verify_every=gap,qps=rate,count=32,manifest="pdvi_math_screen",
                warm=24,warm_manifest="pdvi_math_warm",arrival_seed=785902,extra=extra)
        if not forced:
            job["args"].remove("--think-forced-decision")
        jobs.append(job)
    return suite(pair,{"gen_v":"pd,v"},jobs,port=port)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=("fixed","scoring","live-think"),required=True)
    p.add_argument("--pair",choices=("m1","m2","m3","m4"),default="m1")
    p.add_argument("--model",choices=("prm","think14","think7","think15","genprm15"),default="think14")
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--selection",choices=("screen","held"),default="screen")
    p.add_argument("--frame",default="process_olymp")
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--policy",action="append",default=[],
                   help="Only an explicitly declared mode:token-budget, e.g. natural:1024.")
    p.add_argument("--archive",type=Path)
    p.add_argument("--archive-manifest",type=Path)
    a=p.parse_args()
    policies=[]
    for x in a.policy:
        mode,n=x.split(":")
        if mode not in MODES or not 10<int(n)<=8192:
            p.error("Invalid verifier contract or declared budget.")
        policies.append((mode,int(n)))
    if a.kind=="fixed":
        config=fixed(a.model,a.port,selection=a.selection,count=a.count,policies=policies,frame=a.frame)
        if a.archive:
            if a.model!="think14" or not a.archive_manifest:
                p.error("Replay only the archived ThinkPRM-14B contract with its pinned manifest.")
            config[0]["arms"].append(dict(name="archived_match",runner="contractreplay",
                args=["--archive",str(a.archive),"--manifest",str(a.archive_manifest)]))
    elif a.kind=="scoring":
        config=scoring(a.port,a.pair)
    else:
        config=live_think(a.port,a.pair,a.model)
    save(a.out,config)


if __name__=="__main__":
    main()
