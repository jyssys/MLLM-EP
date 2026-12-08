"""Register and reserve a complete static Native 2GPU or 3GPU suite."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from time import time

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_capacity_aware_placement.plans import PAIRS, Pair, arm, suite
from ..pdv_uncertainty_aware_placement.signals import LADDER


LAYOUTS = {
    2: {"agg2":"pdv,pdv", "gen_v":"pd,v", "pv_d":"pv,d"},
    3: {"agg3":"pdv,pdv,pdv", "h2v1":"pd,pd,v", "h1v2":"pd,v,v",
        "pv2_d":"pv,pv,d", "pv_d2":"pv,d,d", "full":"p,d,v"},
}
MODEL = {"m1":PAIRS["m1"], "m3":PAIRS["m3"], "m2":PAIRS["m2"], "m4":PAIRS["m4"],
         "m5think15":Pair("m","think15","think",16,8,64,40)}
DEADLINE = {"m1":30,"m3":60,"m2":180,"m4":180,"m5think15":120}
MODES = {"screen":"dev","profile":"profile","long":"profile","final":"final","confirm":"confirm"}


def fields(s):
    key, qps, width, gap, n, seed = s.split(",")
    return dict(key=key,qps=float(qps),width=int(width),gap=int(gap),n=int(n),seed=int(seed))


def bound_inputs(root, a, split):
    index = json.loads((root/"workloads/split_receipt.json").read_text())
    stems = {f"pdvs_{a.dataset}_{split}_load512", f"pdvs_{a.dataset}_warm"}
    out = {k: index["files"][k] for k in stems}
    for k,r in out.items():
        if sha(root/"workloads"/(k+".json")) != r["sha256"]:
            raise ValueError(f"Manifest changed: {k}.")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","base","native-python"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--pair",choices=MODEL,required=True)
    p.add_argument("--dataset",choices=("math","omni","aime"),required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--cpus",required=True)
    p.add_argument("--port",required=True,type=int)
    p.add_argument("--cell",type=fields,action="append",required=True)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--warm",type=int,default=48)
    p.add_argument("--after",action="append",default=[])
    p.add_argument("--wait",type=int,default=900)
    p.add_argument("--decision",type=Path)
    p.add_argument("--agg-route",choices=("affinity","pool","both"),default="pool")
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--preflight",action="store_true")
    a = p.parse_args()
    ids = tuple(map(int,a.gpus.split(",")))
    if tuple(sorted(set(ids)))!=ids or len(ids) not in LAYOUTS or not set(ids)<=set(range(8)):
        p.error("Use two or three distinct approved physical GPUs.")
    if not a.name.startswith(a.pair+"_") or not re.fullmatch("[a-z0-9_]+",a.name):
        p.error("Use an experiment name with its model pair prefix.")
    if a.warm<24 or (a.agg_route=="both" and a.mode!="screen") or a.wait<1:
        p.error("Use representative warm-up and fix Agg routing outside development.")
    if (a.mode in ("profile","long","final","confirm") and len(a.cell)!=1):
        p.error("Charge each decision or final cohort in a separate Native scope.")
    if a.mode in ("final","confirm") and not a.decision:
        p.error("Use the pre-measurement Profile decision lock.")
    root, design = a.root, a.root/"design"
    lease, job = root/"leases"/(a.name+".json"), root/"jobs"/a.name
    config, reg = design/(a.name+".json"), design/(a.name+".registration.json")
    if any(x.exists() for x in (lease,job,config,reg,root/a.name)):
        p.error("Use a new scope name. Do not overwrite receipts.")
    environment = json.loads((root/"environment.json").read_text())
    if time()+a.wait+300 >= environment["cutoff_epoch"]:
        p.error("This reservation window crosses the campaign cutoff.")
    sources = bound_inputs(root,a,MODES[a.mode])
    if a.warm > sources[f"pdvs_{a.dataset}_warm"]["rows"]:
        p.error("The disjoint warm cohort is too short.")
    chosen = dict(LAYOUTS[len(ids)])
    if a.reverse:
        chosen = dict(reversed(list(chosen.items())))
    if a.agg_route=="both":
        agg = "agg"+str(len(ids))
        chosen[agg+"_affinity"] = chosen[agg]
    # Method III uses a distinct ThinkPRM-1.5B ID. Do not overwrite Method
    # II's historic m5 (Llemma Reward-34B).
    model = MODEL[a.pair]
    paths = json.loads((root/"snapshot_map.json").read_text())
    if model.verifier=="think15":
        paths["think15"] = str(next(Path(paths["think"]).parent.parent.parent.glob(
            "models--launch--ThinkPRM-1.5B/snapshots/fcf2c6f6ca28ac2b901206609d8714845290f72e")))
    legacy_pair = "m2" if a.pair=="m5think15" else a.pair
    dl = DEADLINE[a.pair]
    names = set()
    arms = []
    for c in a.cell:
        label = c["key"]
        if (not re.fullmatch("[a-z0-9_]+",label) or label in names or c["qps"]<=0 or
                c["width"] not in (2,4,8) or c["gap"] not in (1,2,4) or c["n"] not in LADDER[:5]):
            p.error("Use unique cell names and registered Search, QPS and observation rungs.")
        names.add(label)
        spec = design/(a.name+"."+label+".prefix.json")
        save(spec,dict(mode="queue" if a.mode=="profile" else "record", deadline_s=dl,
                       min_rung=64 if c["n"]>=64 else 32,max_rung=c["n"]))
        arms.append(arm(label,legacy_pair,width=c["width"],verify_every=c["gap"],qps=c["qps"],
                        count=c["n"],manifest=f"pdvs_{a.dataset}_{MODES[a.mode]}_load512",
                        warm=a.warm,warm_manifest=f"pdvs_{a.dataset}_warm",arrival_seed=c["seed"],
                        extra=["--warm-open-loop","--arrival-kind","constant","--counter-period","5",
                               "--prefix-config",str(spec)]))
    wire = suite(legacy_pair,chosen,arms,port=a.port,
                 settings={key:model.worker_args() for key in chosen})
    for ln in wire:
        route = "pool" if ln["name"]=="agg"+str(len(ids)) and a.agg_route!="affinity" else "affinity"
        ln["arms"] = [dict(arm_doc,args=[*arm_doc["args"],"--verifier-routing",route]) for arm_doc in arms]
    if a.decision:
        from .select import validate_final
        validate_final(root,a,ids,dl,sources)
    save(config,wire)
    top = Path(__file__).resolve().parents[2]
    native = [str(a.native_python),"-B","-m",__package__+".native"]
    shared = ["--suite",str(config),"--model",paths[model.generator],"--prm",paths[model.verifier],
              "--manifests",str(root/"workloads")]
    save(reg,dict(scope="PRELAUNCH_STATIC_SUITE",epoch=time(),name=a.name,pair=a.pair,
                  dataset=a.dataset,cells=a.cell,gpus=ids,cpus=a.cpus,mode=a.mode,deadline=dl,
                  layouts=chosen,agg_route=a.agg_route,warm=a.warm,suite_sha256=sha(config),manifests=sources,
                  model=paths[model.generator],verifier=paths[model.verifier],
                  decision=str(a.decision) if a.decision else None,
                  decision_sha256=sha(a.decision) if a.decision else None,
                  sources={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")}))
    subprocess.run([*native,"preflight",*shared],cwd=top,check=True)
    if a.preflight:
        return
    guard = [sys.executable,"-B",str(top/"poc_flashvep/pdv_dense_motivation/gpu_scope.py"),
             "--base",str(a.base),"--registry",str(root/"gpu_locks"),"--receipt",str(lease),
             "--gpus",a.gpus,"--after-burner","--wait",str(a.wait)]
    for prev in a.after:
        if not re.fullmatch("[a-z0-9_]+",prev):
            p.error("Use an exact predecessor scope name.")
        guard += ["--after-receipt",str(root/"leases"/(prev+".json"))]
    args = [sys.executable,"-B","-m","poc_flashvep.pdv_dense_motivation.detach","--job",str(job),
            "--cwd",str(top),"--",*guard,"--","taskset","-c",a.cpus,*native,"launch",
            *shared,"--gpus",a.gpus,"--port",str(a.port),"--root",str(root/a.name)]
    subprocess.run(args,cwd=top,check=True)


if __name__ == "__main__":
    main()
