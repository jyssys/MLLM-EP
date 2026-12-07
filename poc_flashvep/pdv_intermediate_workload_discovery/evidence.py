"""Index experiment provenance without putting bulk captures in Git."""

import argparse
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save,sha


def existing(p):
    return json.loads(p.read_text()) if p.is_file() else None


def scoped(root):
    rows=[]
    for directory in sorted((root/"jobs").glob("*")):
        lease=root/"leases"/(directory.name+".json")
        history=existing(lease) or {}
        started,ended=(history.get(k) for k in ("started_epoch","experiment_ended_epoch"))
        declared=existing(directory/"declared_scope.json") or existing(directory/"profile_receipt.json")
        dest=root/directory.name
        ready=list(dest.glob("*/server/ready.json"))
        if (dest/"server/ready.json").is_file():
            ready.append(dest/"server/ready.json")
        startup=[]
        for path in sorted(ready):
            x=existing(path)
            startup.append(dict(path=str(path.relative_to(root)),sha256=sha(path),version=x.get("versions"),
                start_epoch=x.get("started_epoch"),layout=x.get("layout"),gpu_uuid={
                    k["role"]+":"+str(k["index"]):dict(ids=k["gpu"],uuids=k["uuids"],command=k.get("cmd"))
                    for k in x["lanes"]},generator=x.get("gen_snapshot"),verifier=x.get("prm_snapshot")))
        command=history.get("command")
        rows.append(dict(name=directory.name,lease_status=history.get("status","RUNNING_OR_WAITING"),
            lease_sha256=sha(lease) if lease.is_file() else None,authorized_ids=history.get("gpus"),
            scope_ended=bool(ended),started_epoch=started,ended_epoch=ended,
            process_exit=history.get("exit_status"),declared=declared,guarded_command=command,
            reserved_gpu_seconds=(ended-started)*len(history["gpus"]) if started and ended else None,
            restored_devices=sorted(history.get("final_burners",{})),startups=startup))
    return rows


def receipt(root,summary,files,strict=False):
    jobs=scoped(root)
    pending=[x["name"] for x in jobs if x["lease_status"]=="RUNNING_OR_WAITING"]
    if pending and strict:
        raise ValueError(f"GPU scopes still active: {pending}")
    x=existing(summary)
    runs=[]
    for run in x["runs"]:
        fields=("path","sha256","physical_gpus","layout","qps","realized_qps","offered","unique_problems","qualified",
                "startup_epoch","generator_revision","verifier_revision","manifest_sha256","policy_key","arrival_input_key")
        runs.append({k:run[k] for k in fields})
    indexed=[]
    for path in files:
        indexed.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size))
    return dict(evidence="RUN_INDEX_AND_GPU_RESERVATION_RECEIPTS",external_trace_root=str(root),
                summary=dict(path=str(summary),sha256=sha(summary)),registered_files=indexed,
                scopes=jobs,active_scopes=pending,live_runs=runs,
                reserved_gpu_hours=sum(r["reserved_gpu_seconds"] or 0 for r in jobs)/3600,
                fixed=[{k:r[k] for k in ("path","sha256","budget","revision","manifest_sha256","scope")}
                       for r in x["fixed"]],
                device=[dict(path=r["result"],sha256=r["sha256"],evidence=r["evidence"],
                    streams=[dict(path=s["path"],sha256=s["sha256"],pid=s["pid"],gpu=s["gpu"])
                             for s in r["activity"]["streams"]]) for r in x["device"]],
                replay=[{k:r[k] for k in ("path","sha256","source_sha256","scope")} for r in x.get("replay",())],
                diagnostic_collection_failures=x["parse_errors"],
                note="Reserved GPU-hours count loading and warm-up. They are not kernel-active GPU-hours. "
                     "Burners are not research work. Large traces are preserved at the recorded external root.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","summary","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--include",type=Path,action="append",default=[])
    p.add_argument("--strict",action="store_true")
    a=p.parse_args()
    save(a.out,receipt(a.root,a.summary,a.include,a.strict))


if __name__=="__main__":
    main()
