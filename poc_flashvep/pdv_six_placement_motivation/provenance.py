"""Archive GPU reservation costs and exact Native launch receipts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def load(p):
    return json.loads(p.read_text())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def receipts(root):
    jobs, failures=[],[]
    total = 0.
    for lease in sorted((root/"leases").glob("*.json")):
        raw=load(lease)
        scope=lease.stem
        reserved=0.
        if raw["started_epoch"] is not None:
            reserved=(raw["experiment_ended_epoch"]-raw["started_epoch"])*len(raw["gpus"])
        total+=reserved
        arms=[]
        for case in sorted((root/scope).glob("*/case.json")):
            c=load(case)
            arms.append(dict(receipt=str(case),sha256=digest(case),**c))
            if c["status"]!="COLLECTED" or any(x["status"]!=0 for x in c.get("clients",())):
                failures.append(dict(scope=scope,arm=c["name"],controller_state=c["status"],
                                      client_exits=[(x["name"],x["status"]) for x in c.get("clients",())]))
        if raw["status"]!="COLLECTED" or len(arms)!=4:
            failures.append(dict(scope=scope,lease_state=raw["status"],arms=len(arms)))
        jobs.append(dict(scope=scope,lease=raw,gpu_s=reserved,lease_sha256=digest(lease),
                         arm_receipts=arms,compiled_suite_sha256=digest(root/"design"/(scope+".json")),
                         spawn=load(root/"jobs"/scope/"spawn.json")))
    manifests={p.name:dict(sha256=digest(p),rows=len(load(p)["rows"])) for p in sorted((root/"workloads").glob("*.json"))}
    return dict(root=str(root),scopes=jobs,failures=failures,
                experimental_gpu_s=total,experimental_gpu_hours=total/3600,manifest_receipts=manifests)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.out.open("x") as f:
        json.dump(receipts(a.root),f,ensure_ascii=False,indent=1)
