"""Run matched feedback-edge controls on the existing Native deployment suite."""

import argparse
from pathlib import Path
import sys

from ..pdv_capacity_aware_placement.optimizer import save
from ..pdv_capacity_aware_placement.plans import suite
from . import native_suite as native


def call(case,ready,job,args):
    if job.get("runner")!="naturalreplay":
        return native.client(case,ready,job,args)
    return [sys.executable,"-B","-m",__package__+".natural_replay","--ready",str(ready),
            "--out",str(case/(job["name"]+".json.gz")),"--model",str(args.model),
            "--prm",str(args.prm),"--manifest",job["source"],"--source",job["source"],*job["args"]]


def design():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--qps",default=.25,type=float)
    p.add_argument("--count",default=16,type=int)
    p.add_argument("--warm",default=6,type=int)
    p.add_argument("--reverse",action="store_true")
    a=p.parse_args()
    modes=["blocking","g-overlap-only"]
    if a.reverse:
        modes.reverse()
    arms=[dict(name=m.replace("-","_"),runner="naturalreplay",source=str(a.source),args=[
        "--edges",m,"--verifier","think","--request-timeout","420","--count",str(a.count),
        "--qps",str(a.qps),"--arrival-seed","786631","--warm",str(a.warm),"--sticky",
        "--v-context","8192","--max-tokens","1536","--step-tokens","512"]) for m in modes]
    configs={"agg2":"pdv,pdv","gen_v":"pd,v"}
    if a.reverse:
        configs=dict(reversed(list(configs.items())))
    save(a.out,suite("m2",configs,arms,port=a.port))


def main():
    if sys.argv[1:2]==["design"]:
        sys.argv.pop(1)
        design()
        return
    native.legacy.dense.native.client_call=call
    native.legacy.dense.native.run_suite=native.legacy.run
    native.legacy.dense.native.main()


if __name__=="__main__":
    main()
