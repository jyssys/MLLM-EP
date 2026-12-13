"""Register fixed deployments and repeated capacity boundaries from development."""

import argparse
from pathlib import Path

from ..sd_pdv_phase7.common import digest, read, write
from .selection import POLICIES, choose, development_rows


NATURAL={3:[1,2,3,4,5,6,8,10],4:[2,4,6,8,10,12,14],5:[2,4,6,8,10,12,14,16],
         8:[4,8,12,16,20],2:[1,2,3,4,5,6]}
INTERACTIVE={2:{"w4":[2,3,4,5,6,7]},
             3:{"w2":[.8,1.2,1.8,2.2,2.7,3.2],"mix":[.8,1.4,2.,2.4,3.,3.6]},
             4:{"w2":[1.,1.5,2.,3.,4.,5.],"mix":[1.,2.,2.5,3.5,4.,5.]},
             5:{"w2":[1.,1.6,2.2,2.8,3.6,4.4],"mix":[1.,1.8,2.5,3.2,4.,5.]}}
SUSTAINED={2:{"w4":[3,6,7]},3:{"w6":[1,2,6,8,10],"w2":[1.2,2.2,3.2],"mix":[1.4,2.4,3.6]},
           4:{"w6":[4,8,12,14],"w2":[1.5,3.,5.],"mix":[2.,3.5,5.]},
           5:{"w6":[2,4,10,14,16],"w2":[1.6,2.8,4.4],"mix":[1.8,3.2,5.]}}


def registration(raw, gpu, method, modes, workloads, registry, fit, suffix):
    data=read(registry)
    results=[]
    dev=list(development_rows(raw,read(raw/"inputs"/"manifest.json")))
    g=len(gpu)
    for w in workloads:
        case=dict(id=f"{g}g_{method}_{w}"+suffix,method=method,workload=w,gpus=gpu,
                  qps=NATURAL[g] if w=="w6" else INTERACTIVE[g][w],
                  seed=557327,seconds=198.,sustained=SUSTAINED[g][w],
                  systems=modes,protocol="A",require_cancellation=True,fit=str(fit),
                  correctness=str(registry),fixed={})
        for s in modes:
            if s=="H7":
                # Queue-only uses the same frozen worker composition as H9.
                picked,_=choose(dev,case,"H9",POLICIES,data)
                if picked:
                    case["fixed"]["H7"]=picked|dict(
                        comparison_scope="Matched H9 composition; generic queue routing.")
        results.append(case)
    return results


def confirmation(study,previous,keep):
    prior=read(previous)
    cases=[]
    for case in read(study):
        g=case["id"]
        if g not in keep:
            continue
        qps=keep[g]
        use={v["system"]:v["configuration"] for v in prior["arms"].values()
             if v["name"].startswith(f"test_{g}_")}
        if not use or not qps or not set(qps)<=set(case["qps"]):
            raise ValueError(f"No frozen confirmation scope for {g}")
        cases.append(case|dict(fixed=use,systems=list(use),repeat=2,
                               qps=qps,sustained=qps,seed=571001,
                               previous_lock_sha256=digest(previous)))
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    first=sub.add_parser("register")
    for f in ("raw","registry","fit","out"):
        first.add_argument("--"+f,type=Path,required=True)
    first.add_argument("--gpus",type=lambda a:[int(q) for q in a.split(",")],required=True)
    first.add_argument("--method",choices=("dflash","eagle3"),required=True)
    first.add_argument("--systems",default="HOM,H7,H8,H9",type=lambda x:x.split(","))
    first.add_argument("--workloads",default="w6,w2,mix",type=lambda x:x.split(","))
    first.add_argument("--suffix",default="")
    new=sub.add_parser("confirm")
    for f in ("study","previous","points","out"):
        new.add_argument("--"+f,type=Path,required=True)
    a=p.parse_args()
    result=(registration(a.raw,a.gpus,a.method,a.systems,a.workloads,a.registry,a.fit,a.suffix)
            if a.mode=="register" else confirmation(a.study,a.previous,read(a.points)))
    write(a.out,result)


if __name__=="__main__":
    main()
