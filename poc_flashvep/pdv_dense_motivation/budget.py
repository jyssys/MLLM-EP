"""Compute reserved GPU-hours from exact leases; never substitute sampled utilization."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def merged(spans):
    result=[]
    for begin,end in sorted(spans):
        if not result or begin>result[-1][1]:
            result.append([begin,end])
        else:
            result[-1][1]=max(result[-1][1],end)
    return result


def account(root):
    leases=[]
    for p in sorted((root/"leases").glob("*.json")):
        data=json.loads(p.read_text())
        started=data.get("started_epoch")
        ended=data.get("experiment_ended_epoch")
        leases.append(dict(experiment=p.stem,gpus=data["gpus"],started_epoch=started,
                           ended_epoch=ended,status=data["status"],
                           receipt=str(p.relative_to(root))))
    covered={x["experiment"] for x in leases}
    for p in sorted(root.glob("*/progress.json")):
        name=p.parent.name
        if name in covered:
            continue
        data=json.loads(p.read_text())
        assigned=data["gpus"]
        gpus=list(map(int,assigned.split(",") if isinstance(assigned,str) else assigned))
        closed=[x for x in data["cases"] if x.get("began") and x.get("ended")]
        if not closed:
            continue
        start=min(x["began"] for x in closed)
        end=max(x["ended"] for x in closed)
        leases.append(dict(experiment=name,gpus=gpus,started_epoch=start,ended_epoch=end,
                           status="NATIVE_SPAN_ONLY",receipt=str(p.relative_to(root))))
    spans=defaultdict(list)
    for x in leases:
        if x["started_epoch"] is None or x["ended_epoch"] is None:
            continue
        for g in x["gpus"]:
            spans[g].append((x["started_epoch"],x["ended_epoch"]))
    per_gpu={str(g):sum(b-a for a,b in merged(spans[g]))/3600 for g in range(8)}
    return dict(leases=leases,gpu_hours=per_gpu,total_gpu_hours=sum(per_gpu.values()),
                limitation="GPU reservation time, including native startup and client wait. "
                "Pilot spans begin at native startup; approved burner hours and time waiting for a lease are excluded.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(account(a.root),indent=2))


if __name__=="__main__":
    main()
