"""Check preservation and index the source, experiment, and decision receipts."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from time import time

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.archive import inventory


def git(root,*args):
    return subprocess.check_output(["git",*args],cwd=root,text=True,
                                   env=os.environ|{"GIT_OPTIONAL_LOCKS":"0"}).strip()


def git_state(root):
    i=Path(git(root,"rev-parse","--path-format=absolute","--git-path","index"))
    return dict(head=git(root,"rev-parse","HEAD"),index_sha256=digest(i))


def preserve(start):
    checkouts={}
    for path, before in start["preservation"].items():
        new=git_state(path)
        checkouts[path]=new|dict(head_unchanged=new["head"]==before["head"],
                                 index_unchanged=new["index_sha256"]==before["index_sha256"])
    checkpoint=start["resume"]
    checkpoint_sha=digest(checkpoint["path"])
    recorded={int(x.split()[0]):x.split()[1] for x in start["tts_processes"].splitlines() if x}
    pids=",".join(map(str,recorded))
    ps=subprocess.run(["ps","-p",pids,"-o","pid=,stat="],text=True,capture_output=True,check=False)
    actual={int(x.split()[0]):x.split()[1] for x in ps.stdout.splitlines() if x}
    tts={k:dict(before=v,after=actual.get(k),still_stopped=actual.get(k,"").startswith("T"))
         for k,v in recorded.items()}
    intact=all(x["head_unchanged"] and x["index_unchanged"] for x in checkouts.values())
    okay=intact and checkpoint_sha==checkpoint["sha256"] and all(x["still_stopped"] for x in tts.values())
    return dict(epoch=time(),checkouts=checkouts,resume=checkpoint|dict(current_sha256=checkpoint_sha,
         identical=checkpoint_sha==checkpoint["sha256"]),stopped_processes=tts,passed=okay)


def visits(raw,out):
    scopes=[]
    for path in sorted((raw/"jobs").glob("*/spawn.json")):
        before=read(path)
        plan=Path(before["plan"])
        lease=raw/"leases"/(path.parent.name+".json")
        check=read(lease) if lease.is_file() else {}
        scopes.append(dict(scope=path.parent.name,planned=plan.is_file(),
            unchanged=plan.is_file() and digest(plan)==before["plan_sha256"],
            terminal=lease.is_file(),status=check.get("status","PENDING")))
    write(out/"lease_coverage.json",scopes)
    return scopes


def calibration_cost(raw,out):
    """Report the new GPU work that supplied development or tuning cohorts."""
    rows=[]
    for file in sorted((raw/"plans").glob("*.results.jsonl")):
        scope=file.name.removesuffix(".results.jsonl")
        plan=read(file.parent/(scope+".json"))
        gpus=len(plan["gpus"].split(","))
        for line in file.read_text().splitlines():
            r=json.loads(line)
            if not r["name"].startswith("dev_") or "end" not in r or "start" not in r:
                continue
            rows.append(dict(run=r["name"],scope=scope,track=plan["track"],gpu_count=gpus,
                             used_gpu_hours=gpus*(r["end"]-r["start"])/3600,
                             serving_wall_seconds=r["end"]-r["start"],exit_status=r.get("exit_status")))
    csv_write(out/"calibration_cost.csv",rows or [{"status":"NO_NEW_CALIBRATION"}])
    summary=dict(gpu_hours=sum(r["used_gpu_hours"] for r in rows),runs=len(rows),
                 failed_runs=sum(r["exit_status"]!=0 for r in rows),
                 scope="New development-arm elapsed time times reserved GPU count. Includes boot. "
                       "Earlier History B/C GPU cost is not charged to Phase X.")
    write(out/"calibration_cost.json",summary)
    return summary


def collect(raw,out):
    out.mkdir()
    start=read(raw/"campaign_start.json")
    protected=preserve(start)
    write(out/"preservation_receipt.json",protected)
    scopes=visits(raw,out)
    items=inventory(raw,out)
    calibration=calibration_cost(raw,out)
    objects=[]
    preserved=("campaign_start.json","burner_final.json","correctness_*.json","pairs_*.json",
              "cases_*.json","*build*.log","*.patch","new_inputs/bank_manifest.json",
              "sealed*/*.json","history*/history_receipt.json","sealed_mixed_inputs/bank_manifest.json")
    for glob in preserved:
        for p in sorted(raw.glob(glob)):
            if p.is_file():
                objects.append(dict(path=str(p.relative_to(raw)),sha256=digest(p),bytes=p.stat().st_size))
    with (out/"selection_lock_sources.csv").open("x",newline="") as fp:
        stream=csv.DictWriter(fp,fieldnames=("path","sha256","bytes"))
        stream.writeheader()
        stream.writerows(objects)
    locks={p.parent.name:digest(p) for p in sorted(raw.glob("sealed*/selection_lock.json"))}
    write(out/"selection_lock.json",dict(locks=locks,scope="Index of immutable input-time locks"))
    boot=raw/"burner_final.json"
    result=dict(raw=str(raw),source_repo=start["repository"],audit_epoch=time(),
        duration_hours=(time()-start["start_epoch"])/3600,
        budget_gpu_hours=start["total_GPU_bound_hours"],leases_completed=sum(r["terminal"] for r in scopes),
        leases_total=len(scopes),raw_inventory_count=items,preservation_passed=protected["passed"],
        new_development_gpu_hours=calibration["gpu_hours"],
        burner_receipt_sha256=digest(boot) if boot.is_file() else None,
        plan_drift=[r["scope"] for r in scopes if not r["unchanged"]])
    write(out/"campaign_receipt.json",result)
    print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    collect(a.raw,a.out)


if __name__=="__main__":
    main()
