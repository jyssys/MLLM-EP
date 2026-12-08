"""Freeze a confirmation-only Interactive guard from an actual Native profile."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import time

from ..pdv_capacity_aware_placement.optimizer import save, sha
from ..pdv_uncertainty_aware_placement.signals import valid
from .client import interactive
from .select import load, rank


WINDOW = 128
MIN_WINDOWS = 2
MIN_POSITIVE_GAPS = 128 * WINDOW


def row_flags(row):
    branches = row.get("branches", ())
    present = [b["times"] for b in branches if b.get("times")]
    tpot = any(len(t)>=2 and (t[-1]-t[0])/(len(t)-1)>33 for t in present)
    gaps = [b-a for t in present for a,b in zip(t,t[1:]) if b>a]
    return dict(
        invalid_or_missing_verification=not valid(row),
        missing_token_samples=not branches or len(present)!=len(branches),
        ttft_violation=bool(present) and min(t[0] for t in present)>5_000,
        tpot_violation=tpot, tbt_violation=any(g>34 for g in gaps),
        final_violation=row.get("final_ms",0)>60_000,
        joint_pass=bool(interactive(row)), positive_gaps=len(gaps))


def counts(rows):
    c = Counter()
    for r in rows:
        c.update({k:int(v) for k,v in row_flags(r).items()})
    return dict(offered=len(rows),**c)


def observed_growth(checkpoints):
    keys = ("outstanding","p_outstanding","d_outstanding","v_outstanding")
    last = checkpoints[-3:]
    return [k for k in keys if len(last)==3 and all(
        b[k]-a[k]>.10*max(1,b["offered"]-a["offered"]) for a,b in zip(last,last[1:]))]


def guarded_windows(rows, checkpoints):
    windows = [counts(rows[i:i+WINDOW]) for i in range(0,len(rows),WINDOW)]
    failed = []
    if (len(windows)<MIN_WINDOWS or any(w["offered"]!=WINDOW or
        w["positive_gaps"]<MIN_POSITIVE_GAPS for w in windows)):
        failed.append("I_OBSERVATION_INSUFFICIENT")
    if any(w["joint_pass"]/w["offered"]<.95 for w in windows):
        failed.append("I_WINDOW_BELOW_95_PERCENT")
    growing = observed_growth(checkpoints)
    if len(checkpoints)<3 or growing:
        failed.append("I_QUEUE_UNRESOLVED")
    return dict(windows=windows,persistent_growth=growing,gate_reasons=failed,
                all_observed_joint=sum(w["joint_pass"] for w in windows),
                all_observed_offered=len(rows))


def lock_confirmation(root, original):
    decision = load(original)
    if (decision["scope"]!="LOCKED_STATIC_SELECTION" or decision.get("interactive_policy") or
            len(decision["profile_sha256"])!=1):
        raise ValueError("Use the original single-profile decision.")
    profile_path, digest = next(iter(decision["profile_sha256"].items()))
    if sha(Path(profile_path))!=digest:
        raise ValueError("Calibration receipt changed.")
    profile = load(Path(profile_path))
    if profile["registration"]["mode"]!="profile":
        raise ValueError("Gate only on a Native calibration, never the original Final.")
    arms = {r["case"]:r for r in profile["arms"]}
    old = dict(decision["result"]["selected"])
    debug = {}
    for c in decision["result"]["candidates"]:
        arm = arms.get(c["layout"])
        if not arm:
            debug[c["layout"]] = {"gate_reasons":["NO_CALIBRATION_TRACE"]}
            c["eligible_I"] = False
            continue
        path = root/arm["path"]
        if sha(path)!=arm["sha256"]:
            raise ValueError(f"Calibration trace changed: {c['layout']}.")
        with gzip.open(path,"rt") as f:
            raw = json.load(f)
        result = guarded_windows(raw["rows"],arm["profile_checkpoints"])
        if arm["service"]["i_joint"]!=result["all_observed_joint"]:
            raise ValueError("The qualification audit does not reproduce the original joint count.")
        debug[c["layout"]] = dict(result,old_eligible_I=c["eligible_I"])
        c["eligible_I"] = c["eligible_I"] and not result["gate_reasons"]
        c["i_guard_reasons"] = result["gate_reasons"]
    ideas = rank(decision["result"]["candidates"],"I")
    initial = rank(decision["result"]["candidates"],"I",initial_only=True)
    selected = ideas[0]["layout"] if ideas else None
    decision["result"]["selected"]["I"] = selected
    decision["result"]["best_with_initial_ratio"]["I"] = initial[0]["layout"] if initial else None
    decision["result"]["best_ratio_per_family"]["I"] = {
        family:next((k["layout"] for k in ideas if k["family"]==family),None)
        for family in decision["result"]["best_ratio_per_family"]["I"]}
    decision["result"]["margin"].pop("I",None)
    gpus = decision["frame"]["gpus"]
    decision["static_deployment"]["I"] = (
        dict(layout=selected,assignment=dict(zip(gpus,profile["registration"]["layouts"][
             selected].split(","),strict=True))) if selected else None)
    decision["interactive_policy"] = dict(name="I_TWO_WINDOW_GUARD_V1",old_selection=old,
         minimum_windows=MIN_WINDOWS,arrivals_per_window=WINDOW,minimum_positive_gaps=MIN_POSITIVE_GAPS,
         original_decision_sha256=sha(original),source_sha256=sha(Path(__file__)),
         diagnostics=debug,mode="CONFIRM_ONLY", reasoning_rule="UNCHANGED",
         limitation="Gap counts are coverage checks, not independent trials. Existing Calibration is reused; "
                    "the confirmation cannot estimate the extra cost of extending candidates that previously stopped.")
    decision["locked_epoch"] = time()
    return decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","original","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    doc = lock_confirmation(a.root,a.original)
    save(a.out,doc)
    print(doc["result"]["selected"],flush=True)


if __name__=="__main__":
    main()
