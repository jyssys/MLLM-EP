"""Measure one static profile, seal the decision, then run its repeated cohorts."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from ..pdv_capacity_aware_placement.optimizer import save, sha
from .launch import LAYOUTS, MODEL
from .select import compare, load, lock, qualified, cost


def commands(args, route, name, mode, n, *, wait, after=(), decision=None, reverse=False):
    cmd = [sys.executable,"-B","-m",__package__+".launch",
           "--root",str(args.root),"--base",str(args.base),"--native-python",str(args.native_python),
           "--name",name,"--pair",args.pair,"--dataset",args.dataset,"--gpus",args.gpus,"--cpus",args.cpus,
           "--port",str(args.port),"--mode",mode,"--agg-route",route,"--warm",str(args.warm),
           "--cell",f"{args.label},{args.qps},{args.width},{args.gap},{n},{args.seed}",
           "--wait",str(wait)]
    for p in after:
        cmd += ["--after",p]
    if decision:
        cmd += ["--decision",str(decision)]
    if reverse:
        cmd += ["--reverse"]
    return cmd


def wait_value(path, cutoff):
    while time()<cutoff:
        if path.is_file():
            try:
                return load(path)
            except ValueError:
                pass
        sleep(10)
    raise TimeoutError(f"Stopped waiting at campaign cutoff: {path.name}.")


def route_for(path, args):
    if not path:
        return "pool", {"basis":"historical_tuned_pool"}
    d = load(path)
    g = len(args.gpus.split(","))
    reg = d["registration"]
    if reg["mode"]!="screen" or reg["pair"]!=args.pair or reg["dataset"]!=args.dataset:
        raise ValueError("Use same model/dataset development evidence for Agg tuning.")
    exact = [r for r in d["arms"] if r["case"] in (f"agg{g}",f"agg{g}_affinity") and
             r["gpus"]==list(map(int,args.gpus.split(","))) and
             r["qps"]==args.qps and r["width"]==args.width and r["verify_every"]==args.gap and qualified(r)]
    if len(exact)<2:
        return "pool", {"basis":"historical_tuned_pool_no_two_qualified_dev_routes","dev_sha256":sha(path)}
    pick = min(exact,key=lambda r:(-r["service"]["common_verified_goodput"],
                                   r["service"]["p95_ms"] or float("inf"),r["route"]))
    return pick["route"],{"basis":"matched_native_development","dev_sha256":sha(path),
                         "screened":[r["route"] for r in exact]}


def run(args):
    root, label = args.root, args.name
    latest = load(root/"environment.json")["cutoff_epoch"]
    if args.tuning:
        wait_value(args.tuning,latest)
    route, why = route_for(args.tuning,args)
    status_path = root/"design"/(label+(".resume.json" if args.resume else ".frame.json"))
    if args.resume and status_path.is_file():
        status_path = root/"design"/(label+f".resume.{int(time())}.json")
    save(status_path,dict(epoch=time(),route=route,tuning=why,parameters={
        k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))
    layouts = len(LAYOUTS[len(args.gpus.split(","))])

    def do(mode, name, n, *, after=(), decision=None, reverse=False):
        dest = root/"review"/(name+".json")
        registration = root/"design"/(name+".registration.json")
        if args.resume and registration.is_file():
            previous = load(registration)
            c = previous["cells"][0]
            if (previous["mode"]!=mode or previous["pair"]!=args.pair or
                previous["dataset"]!=args.dataset or previous["cpus"]!=args.cpus or
                previous["gpus"]!=list(map(int,args.gpus.split(","))) or previous["warm"]!=args.warm or
                previous["agg_route"]!=route or previous["decision_sha256"]!=(sha(decision) if decision else None) or
                (c["width"],c["gap"],c["qps"],c["seed"],c["n"],c["key"])!=
                (args.width,args.gap,args.qps,args.seed,n,args.label)):
                raise ValueError(f"Resume does not match registered scope {name}.")
            run = wait_value(dest,latest)
            print(name,"ALREADY_REGISTERED",len(run["arms"]),len(run["failures"]),flush=True)
            return dest
        # Avoid starting a scope too late. The guard still owns all releases.
        minimum = layouts*(90+n/args.qps+(args.warm/2)/args.qps)
        wait = int(min(args.wait if after else min(900,args.wait),latest-time()-minimum-600))
        if wait<1:
            raise TimeoutError(f"Insufficient remaining time for {name}.")
        subprocess.run(commands(args,route,name,mode,n,wait=wait,after=after,decision=decision,reverse=reverse),
                       check=True)
        run = wait_value(dest, latest)
        print(name,len(run["arms"]),len(run["failures"]),flush=True)
        return dest

    decision = root/"design"/(label+".decision.json")
    deps = args.after
    if args.resume:
        selected = wait_value(decision,latest)
        expected = dict(pair=args.pair,dataset=args.dataset,gpus=list(map(int,args.gpus.split(","))),
                        agg_route=route,warm=args.warm,qps=args.qps,width=args.width,gap=args.gap)
        if any(selected["frame"][k]!=v for k,v in expected.items()):
            raise ValueError("Resume must keep the original case, GPU assignment, route and warm-up.")
        profiles = [load(Path(k))["registration"] for k in selected["profile_sha256"]]
        if any(r["cpus"] != args.cpus for r in profiles):
            raise ValueError("Resume must keep the original CPU mask.")
    else:
        profile = do("profile",label+"_profile",args.profile_n,after=deps)
        selected = lock(root,profile)
        save(decision,selected)
        deps = ()
    print("FROZEN",label,selected["result"]["selected"],flush=True)
    if args.long:
        # Fixed long replays are cost/selection controls. They cannot change
        # the decision already written from the shorter adaptive profile.
        path = do("long",label+"_long",512,after=deps)
        deps = ()
        archived = load(path)
        control = root/"review"/(label+".long_comparison.json")
        if not control.is_file():
            save(control,dict(scope="SAME_CALIBRATION_FIXED_LONG_CONTROL",profile_lock_sha256=sha(decision),
                     short=selected["result"]["selected"],long=compare(archived)["selected"],
                     long_cost=cost(archived)))
        elif not args.resume or load(control)["profile_lock_sha256"]!=sha(decision):
            raise ValueError("Existing control uses a different decision.")
    for i in range(1,args.starts+1):
        do("final",label+f"_final_s{i}",args.final_n,after=deps,decision=decision,reverse=i%2==0)
        deps = ()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","base","native-python"):
        p.add_argument("--"+k,required=True,type=Path)
    for k in ("name","gpus","cpus"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--pair",choices=MODEL,required=True)
    p.add_argument("--dataset",choices=("math","omni","aime"),required=True)
    p.add_argument("--label",default="main")
    p.add_argument("--qps",type=float,required=True)
    p.add_argument("--width",type=int,choices=(2,4,8),default=4)
    p.add_argument("--gap",type=int,choices=(1,2,4),default=1)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--starts",type=int,choices=(0,1,2,3),default=3,
                   help="Use zero to freeze calibration and release the devices before Final.")
    p.add_argument("--profile-n",type=int,choices=(128,256,512),default=256)
    p.add_argument("--final-n",type=int,choices=(128,256,512),default=512)
    p.add_argument("--warm",type=int,default=48)
    p.add_argument("--wait",type=int,default=900)
    p.add_argument("--after",action="append",default=[])
    p.add_argument("--tuning",type=Path)
    p.add_argument("--long",action="store_true")
    p.add_argument("--resume",action="store_true",help="Use the existing locked calibration. Do not rerun it.")
    run(p.parse_args())


if __name__=="__main__":
    main()
