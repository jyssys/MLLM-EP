"""Renew only unreserved Method jobs after the Motivation handoff."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import time

from ..pdv_capacity_aware_placement.optimizer import save,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","method-root","method-worktree","motivation-root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--tag",default="after_motivation1")
    p.add_argument("--select",action="append",default=[])
    p.add_argument("--start",action="store_true")
    a=p.parse_args()
    cp=json.loads(a.checkpoint.read_text())
    curr=subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.method_worktree,text=True).strip()
    if curr!=cp["head"]:
        p.error("Expected the original checked-out Method branch and pinned base.")
    for k,h in cp["untracked_sha256"].items():
        if sha(a.method_worktree/k)!=h:
            p.error(f"Method source changed since the handoff: {k}. Review it before renewal.")
    original=cp["jobs"]
    pending={k for k,v in original.items() if v["pausing"]=="CANCELLED_UNRESERVED_GUARD"}
    enabled=set(a.select) if a.select else pending
    if not enabled<=pending:
        p.error("Renew only jobs that never reserved GPUs.")
    for key in enabled:
        if (set(original[key]["dependencies"])&pending)-enabled:
            p.error(f"Include every unfinished prerequisite for {key}.")
    for k,v in original.items():
        if v["pausing"]=="DRAIN_AT_NATURAL_BOUNDARY":
            receipt=a.method_root/"leases"/(k+".json")
            if not receipt.is_file() or not json.loads(receipt.read_text()).get("experiment_ended_epoch"):
                p.error(f"Wait until the original reserved scope releases the GPU: {k}.")
    if a.start:
        for job in (a.motivation_root/"jobs").glob("*/spawn.json"):
            name=job.parent.name
            if not (a.motivation_root/"leases"/(name+".json")).is_file():
                p.error(f"Wait until the Motivation scope releases its GPUs: {name}.")
    replacements={str(a.method_root/"leases"/(k+".json")):
                  str(a.method_root/"leases"/(k+"_"+a.tag+".json")) for k in enabled}
    epoch=time()
    remaining=json.loads((a.method_root/"environment.json").read_text())["cutoff_epoch"]-epoch
    if a.start and remaining<1200:
        p.error("The Method campaign needs enough authorized time for a complete scope.")
    renewed={}
    for k in sorted(enabled):
        item=original[k]
        name=k+"_"+a.tag
        output=str(a.method_root/k)
        command=[replacements.get(x,str(a.method_root/name) if x==output else x) for x in item["command"]]
        at=command.index("--wait")+1
        command[at]=str(max(0,min(int(command[at]),int(remaining-1200))))
        renewed[k]=dict(name=name,command=command,dependency_receipts=[command[i+1] for i,x in enumerate(command)
                         if x=="--after-receipt"],original_source=item["command"])
    save(a.out,dict(epoch=epoch,scope="VERIFIED_METHOD_RENEWAL_PLAN",method_head=curr,
                 previous_checkpoint_sha256=sha(a.checkpoint),original_cutoff_remaining_s=remaining,
                 renewed=renewed))
    if a.start:
        for job in renewed.values():
            command=[sys.executable,"-B","-m","poc_flashvep.pdv_dense_motivation.detach",
                     "--job",str(a.method_root/"jobs"/job["name"]),
                     "--cwd",str(a.method_worktree),"--",*job["command"]]
            subprocess.run(command,cwd=a.method_worktree,check=True)


if __name__=="__main__":
    main()
