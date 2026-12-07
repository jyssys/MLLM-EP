"""Release a predeclared Native final family after all of its profiles close."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from ..pdv_capacity_aware_placement.optimizer import sha


def call(module,args):
    subprocess.run([sys.executable,"-B","-m",__package__+"."+module,*map(str,args)],check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","base","native-python"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--frame",required=True)
    p.add_argument("--split",choices=("final","confirm"),default="final")
    p.add_argument("--wait",type=int,default=7200)
    p.add_argument("--ready-only",action="store_true")
    a=p.parse_args()
    spec_file=Path(__file__).with_name("final_frames.json")
    frames=json.loads(spec_file.read_text())
    if a.frame not in frames:
        p.error("Specify a predeclared final frame.")
    f=frames[a.frame]
    design=a.root/"design"
    studies=[design/(s+".study.json") for s in (f["study"],*f["supp"])]
    profiles=[]
    for path in studies:
        study=json.loads(path.read_text())
        if (study["design"]["pair"],study["design"]["gpus"])!=(f["pair"],f["gpus"]):
            raise ValueError("A final frame must preserve the physical GPU set and model pair.")
        profiles.extend(study["profiles"].values())
    missing=[q["job"] for q in profiles if not (a.root/"leases"/(q["job"]+".json")).is_file()]
    print(json.dumps(dict(frame=a.frame,missing_profiles=missing,frame_sha256=sha(spec_file))),flush=True)
    if a.ready_only or missing:
        return
    base=f'{f["pair"]}_{a.split}_{a.frame}'
    lock=design/(base+".lock.json")
    if not lock.is_file():
        call("confirm_study",["--root",a.root,"--study",studies[0],
             *[x for s in studies[1:] for x in ("--supplement",s)],
             "--name",a.frame,"--port",f["port"],"--starts",f["starts"],
             "--split",a.split,"--seed",f["seed"]+(100 if a.split=="confirm" else 0),
             "--final-warm",f["warm"]])
    previous=None
    for i in range(f["starts"]):
        name=base+f"_s{i+1}"
        if not any((a.root/k).exists() for k in (name,"jobs/"+name,"leases/"+name+".json")):
            flags=["--after",previous] if previous else []
            call("launch",["--root",a.root,"--base",a.base,"--native-python",a.native_python,
                 "--suite",design/(name+".json"),"--name",name,"--pair",f["pair"],
                 "--gpus",f["gpus"],"--affinity",f["cpu"],"--wait",a.wait,
                 "--final-lock",lock,*flags])
        previous=name


if __name__=="__main__":
    main()
