"""Compare the model-card and released-API stopping policies in Native vLLM."""

import argparse
from pathlib import Path
import sys

from ..pdv_capacity_aware_placement.optimizer import save
from ..pdv_capacity_aware_placement.plans import PAIRS,arm,suite
from . import api_run,native_suite


def client(case,ready,job,args):
    out=native_suite.client(case,ready,job,args)
    if job.get("runner","run")=="run":
        out[3]=__package__+".api_run"
    return out


def design():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--qps",type=float,default=.38)
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--width",type=int,choices=(2,4,8),default=2)
    p.add_argument("--manifest",default="pdvi_math_cal")
    p.add_argument("--agg",action="store_true")
    p.add_argument("--verify",action="append",choices=("paper8192","paper2048","aligned8192","natural4096"))
    a=p.parse_args()
    opts={"paper8192":(8192,True,"legacy_forced"),"paper2048":(2048,True,"legacy_forced"),
          "aligned8192":(8192,False,"aligned_forced"),"natural4096":(4096,False,"natural")}
    variants=a.verify or list(opts)
    cases={"agg2":"pdv,pdv","gen_v":"pd,v"} if a.agg else {"gen_v":"pd,v"}
    flags=PAIRS["m2"].worker_args()
    for k in ("--v-context","--v-batch"):
        flags[flags.index(k)+1]="16384"
    # Native can chunk large verifier prompts at the same 8192-token
    # batch cap across all arms. The context admits the full budget.
    flags[flags.index("--v-batch")+1]="8192"
    arms=[]
    for name in variants:
        budget,early,kind=opts[name]
        extra=["--warm-open-loop","--arrival-kind","constant","--think-mode",kind,
               "--v-context","16384","--v-max-tokens",str(budget),"--weighted-vote"]
        if early:extra.append("--api-terminal-stop")
        x=arm(name,"m2",algorithm="bon",width=a.width,count=a.count,qps=a.qps,
            manifest=a.manifest,warm=32,warm_manifest="pdvi_math_warm",arrival_seed=787321,extra=extra)
        if kind=="natural":
            x["args"].remove("--think-forced-decision")
        arms.append(x)
    save(a.out,suite("m2",cases,arms,port=a.port,settings={k:flags for k in cases}))


def main():
    if sys.argv[1:2]==["design"]:
        sys.argv.pop(1)
        design()
        return
    legacy=native_suite.legacy
    legacy.dense.native.client_call=client
    legacy.dense.native.run_suite=legacy.run
    legacy.dense.run.prior.parser=api_run.parser
    legacy.dense.native.main()


if __name__=="__main__":
    main()
