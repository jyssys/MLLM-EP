"""Audit which profiling rules change a decision at the same historical cut."""

import argparse
from collections import Counter
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save,sha
from .joint import read
from .prefix_client import stop_rule
from .trace_facts import DEADLINES


def d_guard(spec,cuts):
    action=stop_rule(spec,cuts)
    if action["reason"]!="MATURED_DEADLINE_SUCCESS" or len(cuts)<3:
        return action
    slopes=[]
    for a,b in zip(cuts[-3:],cuts[-2:]):
        grown=b["d_outstanding"]-a["d_outstanding"]
        arrivals=b["offered"]-a["offered"]
        started=b["d_submitted"]-a["d_submitted"]
        slopes.append((grown/max(1,arrivals),grown/max(1,started)))
    if all(g>.25 and f>.08 for g,f in slopes):
        return dict(action,stop=False,reason="EXTEND_DECODE_BACKLOG_DIAGNOSTIC")
    return action


def decisions(cuts, deadline,mode):
    spec=dict(mode=mode if mode!="verifier_d_guard" else "verifier",
              deadline_s=deadline,min_rung=64,max_rung=256)
    for i,x in enumerate(cuts,1):
        decision=(d_guard if mode=="verifier_d_guard" else stop_rule)(spec,cuts[:i])
        if decision["stop"]:
            return dict(rung=x["rung"],elapsed_s=x["cut_s"],reason=decision["reason"])
    raise ValueError("The historical trace did not include the common final observation.")


def audit(facts):
    modes=("generic","queue","verifier","burst","verifier_d_guard")
    cases=[]
    for r in facts:
        m=r["meta"]
        if (m["count"]<512 or not all(m["warm"][k] for k in ("qualified","shape_jit_qualified"))
                or m.get("run_purpose")=="SHAPE_PREPARATION"):
            continue
        cuts=[x for x in r["prefixes"] if x["rung"]<=256]
        if len(cuts)<3 or cuts[-1]["rung"]!=256:
            continue
        deadline=DEADLINES[m["pair"]]
        service=m["sustained"]
        windows=service["interior_windows"]
        assessed=sum(w["arrived"] for w in windows)
        if assessed<1:
            continue
        fraction=sum(w["verified_by"][str(deadline)] for w in windows)/assessed
        cases.append(dict(path=m["path"],sha256=m["sha256"],pair=m["pair"],manifest=m["manifest_sha256"],
            full_observed_deadline_rate=fraction,assessed=assessed,long_scope=service["label"],
            decisions={k:decisions(cuts,deadline,k) for k in modes}))
    summaries={}
    for k in modes:
        result=[(x,x["decisions"][k]) for x in cases]
        summaries[k]=dict(n=len(result),by_reason=dict(Counter(x["reason"] for _,x in result)),
            earlier_than_generic=sum(x["rung"]<c["decisions"]["generic"]["rung"] for c,x in result),
            later_than_generic=sum(x["rung"]>c["decisions"]["generic"]["rung"] for c,x in result),
            later_than_user_queue_only=sum(x["rung"]>c["decisions"]["queue"]["rung"] for c,x in result),
            early_success_but_long_fails=sum(x["reason"]=="MATURED_DEADLINE_SUCCESS"
                and c["full_observed_deadline_rate"]<.9 for c,x in result),
            early_failure_but_long_passes=sum(x["reason"]=="MATURED_DEADLINE_FAILURE"
                and c["full_observed_deadline_rate"]>=.9 for c,x in result))
    return cases,summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--facts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    cells,summaries=audit(read(a.facts))
    save(a.out,dict(scope="OFFLINE_HISTORICAL_PREFIX_RULE_AUDIT",facts_sha256=sha(a.facts),
        cases=cells,summaries=summaries,caveat="Archived executions continued. A policy here cannot change their "
        "realized queue. Elapsed checkpoint time is not counterfactual GPU reservation or drain cost. "
        "The D guard is a separate diagnostic. It does not replace the registered Native selector."))
    print(json.dumps(summaries,indent=2))


if __name__=="__main__":
    main()
