"""Compare the same Native V scheduler with ordinary or feedback priority."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ..pd_verification_disaggregation.run import good_decode, qstats
from .probe import load, write
from .summarize import corrected_gate


def measures(data):
    rows=data["rows"]
    attempts=[v for r in rows for v in r["verifications"]]
    outputs={}
    for group in ("beam","bon"):
        offered=[r for r in rows if r.get("search_algorithm")==group]
        completed=[r for r in offered if r["status"]=="OK"]
        outputs[group]=dict(offered=len(offered),completed=len(completed),
                            correct=sum(r["correct"] for r in completed),
                            decode=sum(all(good_decode(b) for b in r["branches"]) for r in completed),
                            final_ms=qstats([r["final_ms"] for r in completed]),
                            v_http_ms=qstats([(v["v_ready"]-v["v_submit"])*1000
                                             for r in completed for v in r["verifications"]]))
    verdicts=[v for v in attempts if v.get("v_verdict_usage") is not None]
    observed=lambda a,b:qstats([(v[a]-v[b])*1000 for v in verdicts])
    return dict(classes=outputs,cohort=corrected_gate(data),
                final_ms=data["summary"]["time_to_vote_ms"],
                tpot_ms=data["summary"]["tpot_ms"],tbt_ms=data["summary"]["tbt_ms"],
                logical_attempts=len(attempts),correct=data["summary"]["correct"],
                prioritized_groups=sum(v.get("v_priority")==-1 for v in attempts),
                prioritized_with_ordinary_inflight=sum(v.get("v_priority")==-1 and v["v_ordinary_inflight"]>0
                                                       for v in attempts),
                verdict_count=len(verdicts),
                verdict_priority_count=sum(v.get("v_verdict_priority")==-1 for v in attempts),
                v_critique_rpc_ms=observed("v_critique_ready","v_submit"),
                v_verdict_rpc_ms=observed("v_ready","v_verdict_submit"),
                error_counts=dict(Counter(r.get("error") for r in rows if r["status"]!="OK")))


def paired_quality(before, after):
    delta=np.asarray([int(x.get("correct",False))-int(y.get("correct",False))
                      for x,y in zip(after["rows"],before["rows"],strict=True)])
    seed=np.random.default_rng(720221)
    indexes=seed.integers(len(delta),size=(6000,len(delta)))
    ci=np.quantile(delta[indexes].mean(axis=1),[.025,.975])*100
    return dict(difference_pp=float(delta.mean()*100),ci95_pp=ci.tolist(),matched_prompts=len(delta))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    pairs=[]
    sources=[(base,"feedback_priority") for base in a.root.glob("think_priority4_*/*/default.json.gz")]
    sources+=[(base,"verdict_priority") for base in a.root.glob("think_verdict4_*/*/default.json.gz")]
    for base,method in sorted(sources):
        treat=base.with_name(method+".json.gz")
        if not treat.is_file():
            continue
        x,y=load(base),load(treat)
        if x["offsets_s"]!=y["offsets_s"] or [r["id"] for r in x["rows"]]!=[r["id"] for r in y["rows"]]:
            raise ValueError("The method changed the cohort or scheduled times.")
        pairs.append(dict(default_path=str(base.relative_to(a.root)),
                          method_path=str(treat.relative_to(a.root)),
                          policy=method,
                          same_native_start=x["ready_sha256"]==y["ready_sha256"],
                          quality=paired_quality(x,y),
                          default=measures(x),method=measures(y)))
    write(a.out,dict(evidence="MEASURED_ONLINE_SCREEN",pairs=pairs,
                     limit="Schedule-only intervention. Priority admission does not demonstrate preemption or useful overlap."))


if __name__=="__main__":
    main()
