"""Account for declared serving reservations without treating them as GPU busy time."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..pd_tts_salience_workload_reduction.profile_b import length, union
from .probe import write


def collect(root):
    per_gpu=defaultdict(list)
    records=[]
    still_open=[]
    for path in sorted(root.rglob("server/closed.json")):
        x=json.loads(path.read_text())
        if "requested_gpus" not in x or "started_epoch" not in x or "ended_epoch" not in x:
            continue
        a,b=x["started_epoch"],x["ended_epoch"]
        for gpu in x["requested_gpus"]:
            per_gpu[gpu].append((a,b))
        records.append(dict(path=str(path.relative_to(root)),gpus=x["requested_gpus"],
                            layout=x["layout"],start_epoch=a,end_epoch=b,reserved_gpu_seconds=(b-a)*len(x["requested_gpus"]),
                            started_workers=len(x["lanes"]), startup_complete=(path.parent/"ready.json").exists()))
    for path in sorted(root.rglob("server/ready.json")):
        if not path.with_name("closed.json").exists():
            still_open.append(str(path.relative_to(root)))
    allocated={gpu: length(union(items,min(t[0] for t in items),max(t[1] for t in items)))/3600
               for gpu,items in sorted(per_gpu.items())}
    upstream=None
    launched=root/"spex_followup/launch.json"
    finished=list((root/"spex_followup").glob("*/receipt.json"))
    if launched.is_file() and finished:
        rec=json.loads(launched.read_text())
        end=max(path.stat().st_mtime for path in finished)
        gpus=sorted(server["gpu"] for server in rec["servers"])
        upstream=dict(gpus=gpus,launch_epoch=rec["started"],last_client_receipt_epoch=end,
                      launch_to_receipt_gpu_hours=max(0.,end-rec["started"])*len(gpus)/3600,
                      limitation="Public SGLang run. Does not include all startup or shutdown. Not part of Native totals.")
    return dict(reserved_gpu_hours_by_device=allocated,native_reserved_gpu_hours=sum(allocated.values()),
                first_reservation_epoch=min((r["start_epoch"] for r in records),default=None),
                final_reservation_epoch=max((r["end_epoch"] for r in records),default=None),
                still_open=still_open,runs=records,upstream_spex=upstream,
                limitation="Reservation includes start, warm-up, warm ready idle, and drain. It excludes burner and data preparation.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    write(a.out,collect(a.root))


if __name__=="__main__":
    main()
