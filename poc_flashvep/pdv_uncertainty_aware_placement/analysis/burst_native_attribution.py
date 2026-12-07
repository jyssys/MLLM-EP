"""Audit which recorded Native prefix actions required a V burst signal."""

import argparse
import gzip
import json
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..evidence_figures import read
from ..prefix_client import stop_rule


def audit_profile(root, name):
    receipt=root/"leases"/(name+".json")
    source=root/name/"choice.json"
    lease, choice=read(receipt),read(source)
    if (lease["status"]!="COLLECTED" or lease["gpus"]!=choice["gpus"] or
            choice["method"]!="burst"):
        raise ValueError("Use an actual closed Native burst reservation.")
    attempts=[]
    for a in choice["attempts"]:
        raw=a["result"]
        r={k:a[k] for k in ("key","rung","charge_gpu_s")}
        status=raw["status"]
        if status!="COLLECTED":
            attempts.append(dict(r,status=status,checkpoints=[],first_burst_stop_difference=None))
            continue
        path=Path(raw["path"]).resolve()
        if not path.is_relative_to((root/name).resolve()) or sha(path)!=raw["sha256"]:
            raise ValueError("Recorded attempt and Native trace do not match.")
        with gzip.open(path,"rt") as stream:
            p=json.load(stream)["profile_receipt"]
        config=p["config"]
        cutoffs=p["checkpoints"]
        if config["mode"]!="burst" or cutoffs!=raw["all_observations"]:
            raise ValueError("Use the profile's original action and as-of states.")
        rows=[]
        for i, cut in enumerate(cutoffs,1):
            action={m:stop_rule(dict(config,mode=m),cutoffs[:i])
                    for m in ("queue","verifier","burst")}
            actual=cut["action"]
            if action["burst"]!=actual:
                raise ValueError("The frozen action cannot be reproduced from that cutoff.")
            rows.append(dict(rung=cut["rung"],matured=cut["matured"],
                recent_v_peak_to_mean=cut.get("recent_v_peak_to_mean"),
                outstanding=cut["outstanding"], v_outstanding=cut["v_outstanding"],
                actions={m:{k:d[k] for k in ("stop","reason")} for m,d in action.items()}))
        differences=[c["rung"] for c in rows if
                     c["actions"]["burst"]["stop"]!=c["actions"]["verifier"]["stop"]]
        attempts.append(dict(r,status=status, qualified=raw["qualified"],actual_count=raw["count"],
            actual_deadline_rate=raw["deadline_rate"],p95_ms=raw["p95_ms"],trace_sha256=raw["sha256"],
            checkpoints=rows,first_burst_stop_difference=min(differences,default=None)))
    return dict(name=name,profile_selected=choice["picked"], cap_gpu_s=choice["cap_gpu_s"],
        actual_gpu_s=(lease["experiment_ended_epoch"]-lease["started_epoch"])*len(lease["gpus"]),
        attempts=attempts,choice_sha256=sha(source),lease_sha256=sha(receipt))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--profile",action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    profiles=[audit_profile(a.root,k) for k in a.profile]
    save(a.out,dict(scope="SAME_NATIVE_AS_OF_PREFIX_ACTION_AUDIT",profiles=profiles,
        caveat="Actual actions and costs belong to the recorded burst run. The policy "
               "without burst was reapplied only at those same cutoffs. No counterfactual "
               "lease, ranking, or later queue state was measured."))


if __name__=="__main__":
    main()
