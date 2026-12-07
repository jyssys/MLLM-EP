"""Replay registered risk checks at actual earlier profile cutoffs only."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..prefix_client import stop_rule
from ..risk import score, vector
from .hidden_demand import observed_prefix, predictors


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--choice",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    calibration=json.loads(a.calibration.read_text())
    bank={tuple(c["shape"]):dict(curve=np.asarray(c["curve"]),reps=c["reps"])
          for c in calibration["bank"]}
    threshold=calibration["thresholds"]
    modes=("user_dv_ready","user_dv_cadence","user_dv_search")
    observations=[]
    for choice in a.choice:
        meta=json.loads(choice.read_text())
        for sample in meta["attempts"]:
            result=sample["result"]
            if result["status"]!="COLLECTED":
                continue
            source=Path(result["path"])
            if sha(source)!=result["sha256"]:
                raise ValueError("A profile trace changed.")
            with gzip.open(source,"rt") as f:
                raw=json.load(f)
            hist=raw["profile_receipt"]["checkpoints"]
            spec=dict(raw["profile_receipt"]["config"],mode="queue")
            for i,last in enumerate(hist):
                fitted=calibration["models"].get(str(last["rung"]))
                if not fitted:
                    continue
                cut=raw["zero"]+last["cut_s"]
                rows=observed_prefix(raw["rows"][:last["rung"]],settings=raw["settings"],
                                    pair="m1",deadline=spec["deadline_s"],cut=cut)
                data=dict(base=vector(hist[:i+1],spec["deadline_s"],"phase"),requests=rows)
                xs,amounts,support=predictors(data,bank)
                ok=sum(support.values())>=len(rows)*threshold["minimum_reference_coverage"]
                base=stop_rule(spec,hist[:i+1])
                risk={k:score(fitted[k],xs[k]) if fitted[k] and ok else None for k in modes}
                change={k:base["reason"]=="MATURED_DEADLINE_SUCCESS" and v is not None
                          and v>=threshold["predict_failure"] for k,v in risk.items()}
                observations.append(dict(profile=str(choice),candidate=sample["key"],
                    rung=last["rung"],observed_profile_rung=result["count"],observed_end_reason=result["reason"],
                    asof_base_reason=base["reason"],observed_user_wait=last["outstanding"],
                    observed_d_wait=last["d_outstanding"],observed_v_wait=last["v_outstanding"],
                    risk=risk,reference_support=support,potential=amounts,extend=change,
                    archive_raw_sha256=result["sha256"]))
    save(a.out,dict(scope="OFFLINE_PROFILE_SHADOW_NOT_ACTUAL_STOPPING",rows=observations,
                    fits_sha256=sha(a.calibration),choice_sha256={str(q):sha(q) for q in a.choice},
                    limit="No outcome is inferred after the original probe stopped. "
                          "Do not assign GPU-s or Rank/Regret benefits to these shadow decisions."))
    print(len(observations),{m:sum(r["extend"][m] for r in observations) for m in modes})


if __name__=="__main__":
    main()
