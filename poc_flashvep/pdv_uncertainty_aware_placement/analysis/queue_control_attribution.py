"""Apply both registered queue rules to the same already-observed Native cutoffs."""

import argparse
import gzip
import json
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..prefix_client import stop_rule


def receipt(root, name):
    rel=root/"leases"/(name+".json")
    src=root/name/"choice.json"
    lease=json.loads(rel.read_text())
    data=json.loads(src.read_text())
    first=data["attempts"][0]["result"]
    raw=Path(first["path"])
    assert first["status"]=="COLLECTED" and first["sha256"]==sha(raw)
    assert data["gpus"]==lease["gpus"] and lease["status"]=="COLLECTED"
    with gzip.open(raw,"rt") as f:
        run=json.load(f)
    p=run["profile_receipt"]
    config=p["config"]
    cuts=p["checkpoints"]
    rows=[]
    for i,c in enumerate(cuts,1):
        same_trace={}
        for m in ("queue","verifier"):
            decision=stop_rule(dict(config,mode=m),cuts[:i])
            same_trace[m]=dict(reason=decision["reason"],stop=decision["stop"])
        rows.append(dict(rung=c["rung"],outstanding=c["outstanding"],v_outstanding=c["v_outstanding"],
                         actual_reason=c["action"]["reason"],same_trace=same_trace))
    budget=(lease["experiment_ended_epoch"]-lease["started_epoch"])*len(lease["gpus"])
    return dict(scope=name,model=run["settings"]["model"],verifier=run["settings"]["prm"],
                settings={k:run["settings"].get(k) for k in ("qps","arrival_seed","algorithm","width",
                  "verify_every","fanout","rounds","max_tokens","step_tokens","temperature")},
                raw_sha256=sha(raw),lease_sha256=sha(rel),choice_sha256=sha(src),
                physical_gpus=data["gpus"],manifest_sha256=run["manifest_sha256"],
                cap_gpu_s=data["cap_gpu_s"],actual_reserved_gpu_s=budget,first_candidate=first["key"],
                chosen=data["picked"],actual_attempts=len(data["attempts"]),first_actual_count=first["count"],
                checkpoints=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--profile",action="append",required=True)
    a=parser.parse_args()
    r=[receipt(a.root,p) for p in a.profile]
    keys=("settings","model","verifier","physical_gpus","manifest_sha256","cap_gpu_s","first_candidate")
    if len(r)!=2 or any(r[0][k]!=r[1][k] for k in keys):
        raise ValueError("Use two matched Native profiles with the same incumbent and budget.")
    save(a.out,dict(scope="NATIVE_PROFILES_WITH_OFFLINE_SAME_TRACE_ACTION_CHECK",
                profiles=r,different_same_trace_actions=sum(x["same_trace"]["queue"]!=x["same_trace"]["verifier"]
                    for t in r for x in t["checkpoints"]),
                boundary="Actual costs differ across cold runs. Reapplying a rule to recorded"
                         " cutoffs does not measure counterfactual GPU time."))


if __name__=="__main__":
    main()
