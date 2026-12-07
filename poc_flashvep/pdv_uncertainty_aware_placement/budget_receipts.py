"""Export audited experiment reservations and separate unused requests and burners."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import time

from ..pdv_capacity_aware_placement.optimizer import save, sha


def ledger(root):
    env=json.loads((root/"environment.json").read_text())
    scopes=[]
    by_gpu=defaultdict(list)
    statuses=Counter()
    for p in sorted((root/"leases").glob("*.json")):
        r=json.loads(p.read_text())
        used=r["started_epoch"] is not None
        start=r["started_epoch"]
        stop=r.get("experiment_ended_epoch")
        if used and (stop is None or stop<start or any(g not in range(8) for g in r["gpus"])):
            raise ValueError(f"Unresolved reservation interval: {p}.")
        gpus=r["gpus"]
        gpu_s=(stop-start)*len(gpus) if used else 0.
        statuses[r["status"]]+=1
        try_name=root/p.stem/"choice.json"
        choice=json.loads(try_name.read_text()) if try_name.is_file() else None
        budget=None
        failures=[]
        if choice:
            scout=choice["scout_gpu_s"]
            cap=choice["cap_gpu_s"]
            budget=dict(profile_gpu_s=gpu_s,scout_gpu_s=scout,cap_gpu_s=cap,
                        policy_charged_gpu_s=gpu_s+scout,within_cap=gpu_s+scout<=cap,
                        choice_sha256=sha(try_name),selected=choice["picked"])
            failures=[dict(layout=a["key"],profile_rung=a["rung"],gpu_s=a["charge_gpu_s"],
                           timeout=a.get("hard_timeout",False),status=a["result"]["status"])
                      for a in choice["attempts"] if a["result"]["status"]!="COLLECTED"]
        if used:
            for gpu in gpus:
                by_gpu[gpu].append((start,stop,p.stem))
        scopes.append(dict(scope=p.stem,src=str(p),sha256=sha(p),gpus=gpus,status=r["status"],
                           exit_status=r.get("exit_status"),booking_gpu_s=gpu_s,
                           started_epoch=start,experiment_end_epoch=stop,profile=budget,
                           failed_attempts=failures,command=r.get("command"),
                           final_unknown=r.get("final_unknown",[]),error=r.get("error")))
    for gpu,recorded in by_gpu.items():
        recorded.sort()
        for a,b in zip(recorded,recorded[1:]):
            if a[1]>b[0]:
                raise ValueError(f"Overlapping booked intervals for GPU {gpu}: {a[2]}, {b[2]}.")
    booked=sum(r["booking_gpu_s"] for r in scopes)
    # Scout charges affect policy budgets. The scout reservation is already
    # in the lease sum and is not added again to total physical utilization.
    waiting=sorted(p.parent.name for p in (root/"jobs").glob("*/spawn.json")
                   if not (root/"leases"/(p.parent.name+".json")).is_file())
    return dict(scope="ACTUAL_PHYSICAL_RESERVATION_RECEIPTS",scopes=scopes,
                totals=dict(receipts=len(scopes),statuses=statuses,
                            reserved_scopes=sum(r["booking_gpu_s"]>0 for r in scopes),
                            physical_reserved_gpu_hours=booked/3600,
                            budget_gpu_hours=env["reservation_budget_gpu_hours"],
                            within_gpu_budget=booked/3600<=env["reservation_budget_gpu_hours"],
                            per_gpu_lease_hours={g:sum(b-a for a,b,_ in v)/3600 for g,v in by_gpu.items()}),
                latest_timestamp=time(),pending_unclosed_scopes=waiting,
                cutoff_epoch=env["cutoff_epoch"],sources=dict(environment=str(root/"environment.json"),
                       environment_sha256=sha(root/"environment.json")),
                caveat="Intervals begin only after safe GPU reservation. Waiting and approved burners are excluded. "
                "Data contain lease time, not integrated GPU kernel-active time.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=ledger(a.root)
    save(a.out,result)
    print(result["totals"],"Pending scopes",len(result["pending_unclosed_scopes"]))


if __name__=="__main__":
    main()
