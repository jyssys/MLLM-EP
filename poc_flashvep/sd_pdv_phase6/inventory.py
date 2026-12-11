"""Inventory immutable receipts, reserved GPU-hours and release inputs."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

from .account import read
from .evidence import csv_out, dump


def stream_hash(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def reservations(root):
    for path in sorted((root/"leases").glob("*.json")):
        lease=read(path)
        start=lease.get("started_epoch")
        end=lease.get("experiment_ended_epoch")
        yield dict(scope=path.stem,start_epoch=start,experiment_end_epoch=end,
                   reservation_end_epoch=lease.get("ended_epoch"),gpus=",".join(map(str,lease["gpus"])),
                   n_gpus=len(lease["gpus"]),status=lease["status"],
                   experiment_gpu_hours=(end-start)*len(lease["gpus"])/3600 if start and end else 0.,
                   exit_status=lease.get("exit_status"),error=lease.get("error"))


def include(path):
    return (path.name in {"invocation.json","plan.json","result.json","phase6_observer.json",
                         "arm_failures.json","cleanup.json","phase_shapes.json","device_memory.json",
                         "phase5_source_sha256.json","phase6_source_sha256.json","owned_processes.json"}
            or path.name.endswith((".shared_draft_metrics.json",".shared_actor.json"))
            or path.suffix in {".jsonl",".log"} or path.name.startswith(("0","gpu")))


def scan(root):
    for files in ("plans","leases","runs","jobs"):
        for path in sorted((root/files).rglob("*")):
            if not path.is_file():
                continue
            if files=="jobs" and path.name not in {"transcript.log","launch.json","status.json"}:
                continue
            if files!="runs" or include(path):
                yield str(path.relative_to(root)),path.stat().st_size,stream_hash(path)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    leases=list(reservations(a.raw))
    csv_out(a.out/"gpu_reservations.csv",leases)
    scopes={r["scope"]:r for r in leases}
    records=[]
    for path in sorted((a.raw/"plans").glob("*.results.jsonl")):
        scope=path.name.removesuffix(".results.jsonl")
        for line in path.read_text().splitlines():
            records.append(dict(scope=scope,**json.loads(line)))
    with (a.out/"executed_invocations.jsonl").open("x") as f:
        for r in records:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
    configs={p.stem:read(p) for p in sorted((a.raw/"plans").glob("*.json"))}
    dump(a.out/"registered_plans.json",configs)
    counter=Counter()
    for r in records:
        if "exit_status" in r:
            counter["invocations_attempted"]+=1
            counter["invocations_completed" if r["exit_status"]==0 else "invocations_failed"]+=1
        else:
            counter["invocations_not_started"]+=1
    for plan in sorted((a.raw/"runs").glob("*/*/plan.json")):
        counter["deployment_layout_attempts"]+=1
        for f in sorted(plan.parent.glob("0*_*.json")):
            row=read(f)
            if not row.get("summary"):
                counter["cohorts_without_summary"]+=1
                continue
            counter["cohorts_with_summary"]+=1
            counter["offered_requests"]+=row["summary"]["offered"]
            counter["completed_requests"]+=row["summary"]["completed"]
    counter.update(total_scopes=len(scopes),
                   experiment_gpu_hours=sum(r["experiment_gpu_hours"] for r in leases))
    dump(a.out/"campaign_counts.json",dict(counter))
    print(dict(counter),flush=True)
    with (a.out/"raw_receipts_sha256.tsv").open("x") as stream:
        stream.write("path\tbytes\tsha256\n")
        for name,size,digest in scan(a.raw):
            stream.write(f"{name}\t{size}\t{digest}\n")


if __name__=="__main__":
    main()
