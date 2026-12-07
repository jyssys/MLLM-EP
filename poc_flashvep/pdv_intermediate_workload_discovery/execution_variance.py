"""Audit placement-only answer variation on actual paired Native trajectories."""

import argparse
from collections import Counter
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save,sha
from .collect import raw
from .trace_audit import distribution


def earliest(a,b):
    """Find the first observable aligned divergence, not an inferred cause."""
    shares={k:{v["id"]:v for v in a[k]} for k in ("branches","generations","verifications")}
    right={k:{v["id"]:v for v in b[k]} for k in shares}
    audits=[]
    for k,ga in shares["generations"].items():
        gb=right["generations"].get(k)
        if gb is None:
            audits.append((ga["started"],"GENERATION_GROUP_MISSING",k))
            continue
        if ga["prompt"]!=gb["prompt"]:
            audits.append((ga["started"],"GENERATION_PROMPT_CHANGED",k))
            continue
        sa=[shares["branches"][x]["token_ids"] for x in ga["branches"] if x in shares["branches"]]
        sb=[right["branches"][x]["token_ids"] for x in gb["branches"] if x in right["branches"]]
        if sa!=sb:
            audits.append((ga["started"],"SAME_PROMPT_NATIVE_OUTPUT_CHANGED",k))
    scores=[]
    changed_order=0
    changed_selected_set=0
    for k,x in shares["verifications"].items():
        y=right["verifications"].get(k)
        if y is None:
            audits.append((x["started"],"VERIFICATION_GROUP_MISSING",k))
            continue
        if x.get("inputs")!=y.get("inputs"):
            audits.append((x["started"],"VERIFIER_INPUT_CHANGED",k))
            continue
        left=x.get("scores",[])
        second=y.get("scores",[])
        if len(left)!=len(second):
            audits.append((x["started"],"VERIFIER_RESULT_COUNT_CHANGED",k))
            continue
        d=max((abs(l-r) for l,r in zip(left,second,strict=True)),default=0.)
        scores.append(d)
        ix=sorted(range(len(left)),key=lambda j:(-left[j],j))
        jx=sorted(range(len(second)),key=lambda j:(-second[j],j))
        changed_order+=int(ix!=jx)
        ka,kb=(x["branches"][j] for j in ix),(y["branches"][j] for j in jx)
        selection_left=list(ka)
        selection_right=list(kb)
        # Native Beam only admits its configured top frontier. Compute both
        # the whole ranking and the first-place selection on aligned inputs.
        changed_selected_set+=int(selection_left[:1]!=selection_right[:1])
        if d>1e-6:
            audits.append((x["started"],"SAME_INPUT_SCORE_CHANGED",k))
    more=dict(order_changed=changed_order,first_candidate_changed=changed_selected_set)
    if not audits:
        return "NO_ALIGNED_DIFFERENCE",None,scores,more
    first=min(audits)
    return first[1],first[2],scores,more


def analyze(reference,candidate):
    old,new=raw(reference),raw(candidate)
    def identity(x):
        return [(r["id"],r["prompt_sha256"],r["seed"]) for r in x["rows"]]
    if identity(old)!=identity(new) or old["offsets_s"]!=new["offsets_s"]:
        raise ValueError("Compare only identical offered traces.")
    rows=[]
    diff=[]
    for a,b in zip(old["rows"],new["rows"],strict=True):
        if a["status"]!="OK" or b["status"]!="OK":
            rows.append(dict(id=a["id"],reference_status=a["status"],candidate_status=b["status"],first="FAILURE"))
            continue
        category,key,scores,rank=earliest(a,b)
        diff.extend(scores)
        rows.append(dict(id=a["id"],first=category,first_event=key,
            same_selected_tokens=a["selected_tokens"]==b["selected_tokens"],
            reference_correct=a["correct"],candidate_correct=b["correct"],
            answer_changed=a["answer"]!=b["answer"],same_input_scoring_groups=len(scores),**rank))
    return dict(scope="DIAGNOSTIC_NATIVE_TRAJECTORY_VARIATION",reference_sha256=sha(reference),
        candidate_sha256=sha(candidate),offered=len(rows),first_divergence=Counter(r["first"] for r in rows),
        wrong_from_right=sum(r.get("reference_correct") and not r.get("candidate_correct") for r in rows
                            if "reference_correct" in r),
        right_from_wrong=sum(r.get("candidate_correct") and not r.get("reference_correct") for r in rows
                            if "reference_correct" in r),
        same_input_max_score_delta=distribution(diff),
        same_input_order_changed=sum(r.get("order_changed",0) for r in rows),
        same_input_first_candidate_changed=sum(r.get("first_candidate_changed",0) for r in rows),rows=rows,
        note="Pairs use event IDs and exact input token IDs. An earlier measured divergence does not establish "
             "GPU numerical causality. No reference scores or future generation are used to choose placement.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("reference","candidate","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    save(a.out,analyze(a.reference,a.candidate))


if __name__=="__main__":
    main()
