"""Collect only sealed, completed native starts from a single frozen optimizer."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import budget, optimizer


def inventory(root, bundle, seals):
    identity=optimizer.sha(bundle)
    found=[]
    experiments={}
    for file in sorted(seals or (root/"freeze").glob("*/frozen_receipt.json")):
        receipt=budget.load(file)
        if receipt["input_sha256"]["bundle"]!=identity:
            continue
        if receipt["scope"]!="BLIND_FINAL_PLACEMENT_RECEIPT":
            raise ValueError(f"Not a held-out receipt: {file}.")
        found.append(file)
        for name,plan in receipt["native_starts"].items():
            if name in experiments:
                raise ValueError(f"More than one receipt for {name}.")
            lease=budget.load(root/"leases"/(name+".json")) or {}
            progress=budget.load(root/name/"progress.json") if lease else None
            observed={x["name"]:x for x in (progress or {}).get("cases",[])}
            experiments[name]=dict(seal=str(file),lease_status=lease.get("status","PENDING"),
                ended=lease.get("ended_epoch"),case_status={x["name"]:observed.get(x["name"],{}).get(
                    "status","NOT_COLLECTED") for x in plan["cases"]})
    return found,experiments


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","bundle","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--seal",action="append",type=Path,default=[])
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    seals,starts=inventory(a.root,a.bundle,a.seal)
    names=[k for k,x in starts.items() if x["ended"]]
    if not names:
        p.error("No finished GPU Scope matches this frozen model.")
    a.out.mkdir(parents=True,exist_ok=False)
    optimizer.save(a.out/"inventory.json",dict(bundle_sha256=optimizer.sha(a.bundle),
        sealed=[str(x) for x in seals],starts=starts,closed_scopes=len(names),
        limit="A finished scope can contain failed arms. Missing raw results never count as success."))
    collect=[sys.executable,"-B","-m",__package__+".measure","--root",str(a.root),
             "--out",str(a.out/"native"),"--workers",str(a.workers)]
    for name in names:
        collect.extend(("--include",name))
    subprocess.run(collect,check=True)
    runfile=a.out/"native"/"runs.json"
    if not json.loads(runfile.read_text())["runs"]:
        raise ValueError("No matched native record was recovered; see inventory and GPU logs.")
    command=[sys.executable,"-B","-m",__package__+".evaluate","--bundle",str(a.bundle),
             "--runs",str(runfile),"--scope","FINAL_HELD_OUT"]
    for file in seals:
        command.extend(("--seal",str(file)))
    for k in (1,3,5):
        subprocess.run([*command,"--top-k",str(k),"--out",str(a.out/("r"+str(k)))],check=True)
    for k in (3,5):
        subprocess.run([*command,"--interactive","--top-k",str(k),"--out",
                        str(a.out/("interactive_r"+str(k)))],check=True)


if __name__=="__main__":
    main()
