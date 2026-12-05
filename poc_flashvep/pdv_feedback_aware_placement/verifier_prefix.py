"""Count causal verifier prefixes that were complete before another RPC was sent."""
import argparse
import json
from pathlib import Path

from .probe import load


def common(a,b):
    for k,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            return k
    return min(len(a),len(b))


def summarize(data,block,step_token=151651):
    candidates=tokens=identical=full_prefix=same=any_lane=blocks=0
    decisions=order_changes=top_changes=0
    deltas=[]
    for request in data["rows"]:
        if request["status"]!="OK":
            continue
        calls=sorted((e for e in request["verifications"] if e.get("inputs")),key=lambda e:e["v_submit"])
        for j,e in enumerate(calls):
            prior=[p for p in calls[:j] if p["v_ready"]<=e["v_submit"]]
            scores=e.get("step_rewards",[])
            substitute=[]
            for i,row in enumerate(e["inputs"]):
                here=other=0
                exact=False
                source=None
                for p in prior:
                    local=p["v_gpu"]==e["v_gpu"]
                    for index,previous in enumerate(p["inputs"]):
                        n=common(row,previous)
                        other=max(other,n)
                        if local:
                            if n>here:
                                source=p["step_rewards"][index] if p.get("step_rewards") else None
                            here=max(here,n)
                            exact|=n==len(row)==len(previous)
                candidates+=1
                tokens+=len(row)
                identical+=exact
                full_prefix+=here==len(row)
                same+=here
                any_lane+=other
                blocks+=here//block*block
                if scores:
                    ps=[x[1] for x in scores[i]]
                    prefix_steps=row[:here//block*block].count(step_token)
                    if source and 0<prefix_steps<=min(len(source),len(ps)):
                        prior_probs=[x[1] for x in source[:prefix_steps]]
                        deltas.extend(abs(x-y) for x,y in zip(prior_probs,ps[:prefix_steps],strict=True))
                        ps[:prefix_steps]=prior_probs
                    substitute.append(min(ps))
            if substitute and e.get("scores"):
                decisions+=1
                originals=e["scores"]
                o=sorted(range(len(originals)),key=originals.__getitem__,reverse=True)
                s=sorted(range(len(substitute)),key=substitute.__getitem__,reverse=True)
                order_changes+=o!=s
                top_changes+=o[0]!=s[0]
    return dict(candidates=candidates,verifier_input_tokens=tokens,identical_same_lane_candidates=identical,
                full_prefix_same_lane_candidates=full_prefix,
                prior_same_lane_prefix_tokens=same,prior_any_lane_prefix_tokens=any_lane,
                aligned_same_lane_prefix_tokens=blocks,block_tokens=block,
                aligned_same_lane_prefix_share=blocks/tokens if tokens else None,
                replaced_step_scores=len(deltas),max_observed_step_score_delta=max(deltas,default=None),
                count_step_score_deltas_above_1e_3=sum(d>1e-3 for d in deltas),
                observed_candidate_order_changes=order_changes,checked_score_batches=decisions,
                observed_top_candidate_changes=top_changes,
                limitation="Within-request structural count only. No native reuse, eviction, score delivery, or latency estimate.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--block",type=int,default=128)
    a=p.parse_args()
    if a.block<=0:
        p.error("The alignment must be a positive number of tokens.")
    result={}
    for pattern in ("m1_3g_*/beam_q065.json.gz","held3_*/*/beam*.json.gz",
                    "followup3_*/*/beam*.json.gz","scale_warm8/*/beam*.json.gz"):
        for path in sorted(a.root.glob(pattern)):
            result[str(path.relative_to(a.root))]=summarize(load(path),a.block)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
