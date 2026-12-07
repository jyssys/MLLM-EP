"""Declare same-budget prospective selector comparisons and hold-out inputs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from ..pdv_capacity_aware_placement.optimizer import save, sha


# Each entry is a workload family, not an independent statistical sample.
# The long target is locked separately after the cold profile choices.
DESIGNS={
    "m1_2g":dict(pair="m1",data="math",gpus="6,7",qps=3.05,count=512,target=512,
                  budget=1470,overhead=170,port=27200,layouts=["gen_v","agg2","pv_d","p_dv"],seed=741231),
    "m3_2g":dict(pair="m3",data="omni",gpus="2,3",qps=1.25,count=512,target=512,
                  budget=1860,overhead=198,port=22000,layouts=["agg2","gen_v","pv_d","p_dv"],seed=741235),
    "m3_gap4":dict(pair="m3",data="omni",gpus="0,1",qps=1.50,count=512,target=512,
                  budget=1860,overhead=198,port=30900,layouts=["agg2","gen_v","pv_d","p_dv"],
                  seed=741237,width=2,interval=4),
    "m1_3g":dict(pair="m1",data="math",gpus="0,1,2",qps=4.10,count=512,target=1024,
                  budget=2480,overhead=180,port=27400,layouts=["agg3","h2v1","h1v2","full"],seed=741241),
    "m1_4g":dict(pair="m1",data="math",gpus="4,5,6,7",qps=4.65,count=512,target=1024,
                  budget=3220,overhead=190,port=28200,layouts=["agg4","h2v2","h3v1","full"],seed=741243),
    "m1_mixed":dict(pair="m1",data="math",gpus="0,1,2",qps=3.85,count=512,target=512,
                  budget=2440,overhead=173,port=29000,layouts=["agg3","h2v1","h1v2","full"],seed=741249,
                  mix=.25,arrival="bursty"),
    "m1_6g":dict(pair="m1",data="math",gpus="0,1,2,4,5,6",qps=5.75,count=512,target=1024,
                  budget=5280,overhead=220,port=31100,layouts=["agg6","h4v2","h3v3","full"],seed=741257),
    "m1_8g":dict(pair="m1",data="math",gpus="0,1,2,3,4,5,6,7",qps=7.25,count=512,target=1024,
                  budget=7680,overhead=235,port=31900,layouts=["agg8","h6v2","h4v4","full"],seed=741263),
}

POLICIES={
    "tri":("fixed","triinfer"),
    "emp":("uniform","empirical"),
    "uniform":("uniform","a1"),
    "halving":("halving","joint"),
    "a1_halving":("halving","a1"),
    "generic":("generic","joint"),
    "queue":("queue","joint"),
    "phase":("verifier","joint"),
    "a1_phase":("verifier","a1"),
    "burst":("burst","joint"),
    "long":("long","empirical"),
    "joint_scout":("verifier","joint_scout"),
    "incumbent_generic":("generic","empirical"),
    "incumbent_phase":("verifier","empirical"),
}


def runmod(module,args):
    subprocess.run([sys.executable,"-B","-m",__package__+"."+module,*map(str,args)],check=True)


def setup(root, design, policies, bundle, joint, *, tag, scouting=(), scouts=0, scout_cost=0.):
    spec=DESIGNS[design]
    common=[item for k,v in spec.items() if k in ("pair","data","gpus","qps","count","seed","search","width","interval","warm")
            for item in ("--"+k,v)]
    layout=[item for k in spec["layouts"] for item in ("--layout",k)]
    shared=[*common,*layout,"--root",root,"--split","profile","--target-count",spec["target"],
            "--budget-gpu-s",spec["budget"],"--overhead-s",spec["overhead"],
            "--arrival",spec.get("arrival","constant"),"--bon-fraction",spec.get("mix",0.)]
    directory=root/"design"
    cfg=directory/(tag+".template.json")
    prediction=directory/(tag+".forecast.json")
    runmod("register",[*shared,"--port",spec["port"],"--portfolio","fixed","--out",cfg])
    runmod("select",["--bundle",bundle,"--joint",joint,"--registration",cfg.with_suffix(".registration.json"),
                      "--out",prediction,*[x for f in scouting for x in ("--scout-facts",f)],
                      "--scout-count",scouts,"--scout-gpu-s",scout_cost])
    base=json.loads(cfg.read_text())
    definitions={}
    for policy in policies:
        mode,order=POLICIES[policy]
        job=spec["pair"]+"_profile_"+tag+"_"+policy
        path=directory/(job+".json")
        template=directory/(job+".template.json")
        values=dict(base,method=mode)
        if policy in ("incumbent_generic","incumbent_phase"):
            values["accept_safe_incumbent"]=True
        save(template,values)
        runmod("policy_plan",["--forecast",prediction,"--template",template,"--rank",order,"--out",path])
        definitions[policy]=dict(job=job,plan=str(path),plan_sha256=sha(path),
                                 physical=base["gpus"],method=mode,rank=order)
    out=dict(design=spec,forecast=str(prediction),forecast_sha256=sha(prediction),
             scope="PREDECLARED_PROFILE_STUDY",profiles=definitions)
    save(directory/(tag+".study.json"),out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","bundle","joint"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--design",choices=DESIGNS,required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--policy",choices=POLICIES,action="append",required=True)
    p.add_argument("--scout-facts",type=Path,action="append",default=[])
    p.add_argument("--scout-count",type=int,default=0)
    p.add_argument("--scout-gpu-s",type=float,default=0.)
    a=p.parse_args()
    setup(a.root,a.design,a.policy,a.bundle,a.joint,tag=a.tag,scouting=a.scout_facts,
          scouts=a.scout_count,scout_cost=a.scout_gpu_s)


if __name__=="__main__":
    main()
