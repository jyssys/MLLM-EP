"""Compare realized Native search work without modifying a held-out selection."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save, sha


POLICY = ("algorithm","width","verify_every","rounds","fanout","temperature","max_tokens",
          "step_tokens","v_max_tokens","context","semantic_steps")


def inputs(raw):
    return [(r["id"],r["prompt_sha256"],r["seed"]) for r in raw["rows"]]


def first_group(row):
    events = row["generations"]
    if not events:
        return ()
    return tuple(sorted(tuple(b["token_ids"]) for b in row["branches"] if b["group"]==events[0]["id"]))


def diagnostic(base, other):
    if (inputs(base)!=inputs(other) or base["offsets_s"]!=other["offsets_s"] or
        any(base["settings"].get(k)!=other["settings"].get(k) for k in POLICY)):
        raise ValueError("Paired diagnostics require the same offered requests, arrivals and declared search.")
    counts, baseline, candidate = Counter(), Counter(), Counter()
    for a,b in zip(base["rows"],other["rows"],strict=True):
        if a["status"]!="OK" or b["status"]!="OK":
            counts["noncompleted_pair"] += 1
        else:
            counts["completed_pair"] += 1
            left,right=first_group(a),first_group(b)
            counts["same_first_candidate_set"] += bool(left) and left==right
            counts["shared_first_candidate"] += bool(set(left)&set(right))
            counts["same_selected_text"] += sha256(a["selected_text"].encode()).digest()==sha256(
                                                   b["selected_text"].encode()).digest()
            counts["only_baseline_correct"] += bool(a["correct"] and not b["correct"])
            counts["only_candidate_correct"] += bool(b["correct"] and not a["correct"])
        for r, out in ((a,baseline),(b,candidate)):
            out["generated"] += sum(len(x["token_ids"]) for x in r["branches"])
            out["verification_candidates"] += sum(v.get("num_inputs",0) for v in r["verifications"] if "v_submit" in v)
            out["verification_groups"] += sum("v_submit" in v for v in r["verifications"])
            out["verified"] += bool(r.get("verified"))
    return dict(evidence="DIAGNOSTIC_REALIZED_SEARCH",offered=len(base["rows"]),pairs=dict(counts),
                baseline_work=dict(baseline),candidate_work=dict(candidate),
                limitation="Identical declared Search and seeds do not imply identical branches across Native batches. "
                           "This analysis does not identify a causal source of divergence or replace paired quality CI.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","candidate","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    with gzip.open(args.baseline,"rt") as f:
        base = json.load(f)
    with gzip.open(args.candidate,"rt") as f:
        candidate = json.load(f)
    doc = diagnostic(base,candidate)
    save(args.out,dict(doc, sources={str(p):sha(p) for p in (args.baseline,args.candidate)}))
    print(doc)


if __name__=="__main__":
    main()
