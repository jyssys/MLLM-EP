"""Reserve approved devices and start a declared native prefix suite."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import time

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_capacity_aware_placement.plans import PAIRS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","base","native-python"):
        p.add_argument("--"+k,type=Path,required=True)
    form=p.add_mutually_exclusive_group(required=True)
    form.add_argument("--suite",type=Path)
    form.add_argument("--portfolio",type=Path)
    p.add_argument("--name",required=True)
    p.add_argument("--pair",choices=PAIRS,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--affinity",required=True)
    p.add_argument("--after",action="append",default=[])
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--final-lock",type=Path)
    p.add_argument("--wait",type=int,default=600)
    a=p.parse_args()
    gpus=tuple(int(k) for k in a.gpus.split(","))
    if (not a.name.startswith(a.pair+"_") or
            not all(x.isascii() and (x.isalnum() or x=="_") for x in a.name)):
        p.error("Use a fresh experiment name that begins with the model pair.")
    if tuple(sorted(set(gpus)))!=gpus or not set(gpus) <= set(range(8)):
        p.error("Use a distinct sorted subset of the approved devices.")
    if a.wait<0 or any(not n or "/" in n for n in a.after):
        p.error("Use a nonnegative reservation wait and exact predecessor IDs.")
    dest=a.root/a.name
    job=a.root/"jobs"/a.name
    lease=a.root/"leases"/(a.name+".json")
    if any(x.exists() for x in (dest,job,lease)):
        p.error("Use fresh experiment paths.")
    environment=json.loads((a.root/"environment.json").read_text())
    if time()+a.wait+300 > environment["cutoff_epoch"]:
        p.error("The reservation window reaches the campaign cutoff.")
    top=Path(__file__).resolve().parents[2]
    models=json.loads((a.root/"snapshot_map.json").read_text())
    spec=PAIRS[a.pair]
    if a.suite:
        config=json.loads(a.suite.read_text())
        if not config or any(len(c["layout"].split(","))!=len(gpus) for c in config):
            p.error("The recorded suite must match the physical GPU budget.")
        if any(set(c["worker"])&{"--gen-tp","--v-tp","--v-utilization"} for c in config):
            p.error("Use the prior TP suite for TP controls.")
        final=any("_final" in x.get("manifest","") or "_confirm" in x.get("manifest","")
                  for c in config for x in c["arms"])
        if final:
            if not a.final_lock:
                p.error("Seal the decision, timings, and split before launching final Native work.")
            lock=json.loads(a.final_lock.read_text())
            if a.name not in lock["cases"] or lock["cases"][a.name]["suite_sha256"]!=sha(a.suite):
                p.error("The suite does not match its pre-measurement decision lock.")
            identity=lock["cases"][a.name]
            manifests={x["manifest"] for c in config for x in c["arms"]}
            if (len(manifests)!=1 or sha(a.root/"workloads"/(next(iter(manifests))+".json"))!=identity["manifest_sha256"]
                    or sha(Path(identity["registration"]))!=identity["registration_sha256"]
                    or sha(a.root/"workloads/pdvu_split_receipt.json")!=lock["split_sha256"]):
                p.error("The planned final manifest, registration, or split changed after sealing.")
            if "post_motivation_audit" in lock and sha(Path(lock["post_motivation_audit"]))!=lock["post_motivation_audit_sha256"]:
                p.error("The Motivation-to-Method split audit changed after sealing.")
            files=Path(__file__).parent
            if "final_frames_sha256" in lock and sha(files/"final_frames.json")!=lock["final_frames_sha256"]:
                p.error("The declared final family file changed after sealing.")
            if any(sha(files/k)!=v for k,v in lock["source_sha256"].items()):
                p.error("Implementation changed after sealing; use a separate confirmatory frame.")
        base=[str(a.native_python),"-B","-m",__package__+".prefix_suite"]
        common=["--suite",str(a.suite),"--model",models[spec.generator],
                "--prm",models[spec.verifier],"--manifests",str(a.root/"workloads")]
        subprocess.run([*base,"preflight",*common],cwd=top,check=True)
        serve=[*base,"launch",*common,"--root",str(dest),"--gpus",a.gpus,
               "--port",str(config[0]["suite_base_port"])]
    else:
        from .portfolio import validate
        plan=validate(json.loads(a.portfolio.read_text()))
        if (tuple(plan["gpus"])!=gpus or plan["pair"]!=a.pair
                or plan["generator"]!=models[spec.generator] or plan["verifier"]!=models[spec.verifier]
                or any(len(x.split(","))!=len(gpus) for x in plan["candidates"].values())):
            p.error("The portfolio must match the approved device and Native checkpoint receipt.")
        if time()+a.wait+plan["budget_gpu_s"]/len(gpus)+120>environment["cutoff_epoch"]:
            p.error("The portfolio budget reaches the campaign cutoff.")
        serve=[str(a.native_python),"-B","-m",__package__+".portfolio",
               "--plan",str(a.portfolio),"--out",str(dest)]
    if a.preflight:
        return
    guard=[sys.executable,"-B",str(top/"poc_flashvep/pdv_dense_motivation/gpu_scope.py"),
           "--base",str(a.base),"--registry",str(a.root/"gpu_locks"),"--receipt",str(lease),
           "--gpus",a.gpus,"--after-burner","--wait",str(a.wait)]
    for n in a.after:
        guard.extend(("--after-receipt",str(a.root/"leases"/(n+".json"))))
    launch=[sys.executable,"-B","-m","poc_flashvep.pdv_dense_motivation.detach","--job",str(job),
            "--cwd",str(top),"--",*guard,"--","taskset","-c",a.affinity,*serve]
    subprocess.run(launch,cwd=top,check=True)
    save(job/"deployment_identity.json",dict(name=a.name,pair=a.pair,gpus=gpus,
         input_sha256=sha(a.suite or a.portfolio),native_command=serve,launcher_sha256=sha(Path(__file__))))


if __name__=="__main__":
    main()
