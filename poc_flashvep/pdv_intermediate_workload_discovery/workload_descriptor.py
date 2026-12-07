"""Describe realized joint demand and feedback from each actual Native run."""

import argparse
from collections import defaultdict
from math import floor
from pathlib import Path
from statistics import mean,pstdev

from ..pdv_capacity_aware_placement.optimizer import save,sha
from .collect import raw
from .trace_audit import distribution


def correlation(a,b):
    sa,sb=pstdev(a),pstdev(b)
    if not sa or not sb:
        return None
    ma,mb=mean(a),mean(b)
    return mean((x-ma)*(y-mb) for x,y in zip(a,b,strict=True))/(sa*sb)


def summarize(trace):
    turns=defaultdict(list)
    work=defaultdict(list)
    events=[]
    for row in trace["rows"]:
        generation=row["generations"]
        vs=row["verifications"]
        v_input=sum(sum(q.get("input_tokens",[]))+sum(q.get("v_verdict_input_tokens",[])) for q in vs)
        v_output=sum(q.get("v_output_tokens",0) for q in vs)
        d=sum(len(x["token_ids"]) for x in row["branches"])
        seen_slots=sum(q.get("num_inputs",0) for q in vs)
        dvars=dict(initial_prompt_tokens=row["input_tokens"],generator_submitted_context_tokens=sum(
            g["input_tokens"] for g in generation),total_generated_tokens=d,V_input_tokens=v_input,
            V_output_tokens=v_output,V_candidate_scorings=seen_slots,V_logical_groups=len(vs),
            feedback_barriers=sum(bool(q.get("blocking")) for q in vs),
            feedback_wait_ms=row["feedback_wait_ms"],discarded_generation=row["discarded_tokens"])
        for k,v in dvars.items():
            work[k].append(v)
        for v in vs:
            if "v_submit" not in v:continue
            key=v["round"]
            turns[key].extend(v.get("input_tokens",[]))
            events.append((v["v_submit"],v.get("num_inputs",0),sum(v.get("input_tokens",[]))))
    base=trace["zero"]
    last=max(r["scheduled"] for r in trace["rows"])
    burst={}
    for w in (.05,.1,.5,1.):
        n=floor((last-base)/w)
        if n==0:continue
        specs={"groups":[0]*n,"candidates":[0]*n,"input_tokens":[0]*n}
        for t,nc,L in events:
            b=floor((t-base)/w)
            if 0<=b<n:
                specs["groups"][b]+=1
                specs["candidates"][b]+=nc
                specs["input_tokens"][b]+=L
        burst[str(w)]=dict(uniform_window_s=w,point_origin="first offered arrival",
            stats={k:dict(distribution(v),maximum=max(v),fano=pstdev(v)**2/mean(v) if mean(v) else None,
                peak_over_mean=max(v)/mean(v) if mean(v) else None) for k,v in specs.items()})
    return dict(offered=len(trace["rows"]),unique_problems=len({r["prompt_sha256"] for r in trace["rows"]}),
        observed_request_work={k:dict(distribution(v),maximum=max(v)) for k,v in work.items()},
        verifier_context_length_by_round={k:dict(distribution(v),maximum=max(v)) for k,v in turns.items() if v},
        generated_vs_verifier_context_correlation=correlation(work["total_generated_tokens"],work["V_input_tokens"]),
        candidate_count_vs_verifier_context_correlation=correlation(work["V_candidate_scorings"],work["V_input_tokens"]),
        offered_input_throughput_observation=burst,
        note="Includes submitted work of failed requests where the trace recorded it. Generation input above "
             "is submitted context, not APC misses. Verification arrivals depend on this deployment; "
             "do not use the held-out values as prospective predictor features.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    save(a.out,[dict(evidence="MEASURED_NATIVE_REQUEST_WORK",source=str(path),sha256=sha(path),
                     **summarize(raw(path))) for path in a.trace])


if __name__=="__main__":
    main()
