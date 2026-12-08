"""Audit matched profiling cost and the frozen Interactive guard."""

import argparse
import gzip
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.evaluate import problem_pairs, quality_pairs
from ..pdv_capacity_aware_placement.optimizer import save, sha
from .interactive_gate import guarded_windows
from .select import compare, cost, load, signature
from .tables import service


def matched_long(profile, longer, decision):
    short, long, lock = (load(p) for p in (profile,longer,decision))
    a, b = (r["registration"] for r in (short,long))
    if (a["mode"],b["mode"])!=("profile","long") or signature(a)!=signature(b):
        raise ValueError("Use the registered adaptive and fixed-run conditions.")
    for key in ("cpus","manifests","layouts","model","verifier"):
        if a[key]!=b[key]:
            raise ValueError(f"Calibration comparison changes {key}.")
    if a["cells"][0]["seed"]!=b["cells"][0]["seed"]:
        raise ValueError("Calibration comparison changes the arrival and sampling seed.")
    if lock["profile_sha256"].get(str(profile))!=sha(profile) or lock["locked_epoch"]>=b["epoch"]:
        raise ValueError("The short result must be locked before the fixed control.")
    adaptive, fixed = cost(short),cost(long)
    fixed_rank = compare(long)
    return dict(scope="SAME_CALIBRATION_FIXED_LONG_CONTROL", profile_lock_sha256=sha(decision),
                native_short_sha256=sha(profile),native_long_sha256=sha(longer),
                short=lock["result"]["selected"],long=fixed_rank["selected"],
                short_cost=adaptive,long_cost=fixed,
                gpu_s_reduction=1-adaptive["gpu_s"]/fixed["gpu_s"],
                short_candidates=lock["result"]["candidates"],long_candidates=fixed_rank["candidates"])


def windows(root, row):
    path = root/row["path"]
    if sha(path)!=row["sha256"]:
        raise ValueError("Native event trace changed.")
    with gzip.open(path,"rt") as f:
        emitted = json.load(f)["rows"]
    observed = guarded_windows(emitted,row["profile_checkpoints"])
    if observed["all_observed_joint"]!=row["service"]["i_joint"]:
        raise ValueError("Interactive decomposition does not reproduce the measured numerator.")
    out = [{k:s[k] for k in ("offered","outstanding","p_outstanding","d_outstanding",
                             "v_outstanding","i_matured","interactive_on_time")}
           for s in row["profile_checkpoints"]]
    return dict(**observed,trace_sha256=row["sha256"],profile_checkpoints=out,
                service_native_queue={k:phase["wall_histograms"]["queue"].get("mean_ms")
                    for k,phase in row["native"].items() if "queue" in phase.get("wall_histograms",{})})


def audited_runs(root, old_lock, guard_lock, paths, *, compare_on_original=False):
    old,new = load(old_lock),load(guard_lock)
    policy = new["interactive_policy"]
    if (policy["original_decision_sha256"]!=sha(old_lock) or
            old["result"]["selected"]["R"]!=new["result"]["selected"]["R"]):
        raise ValueError("The new policy must only change Interactive.")
    report = dict(evidence="MEASURED_ONLINE_AUDIT", policy=policy["name"],
                  rule_scope="Revocation-only Interactive qualification. No replay cost saving claimed.",
                  original_final=[],new_confirm=[])
    for path in paths:
        d = load(path)
        reg = d["registration"]
        m = reg["mode"]
        if (m=="final" and reg["decision_sha256"]==sha(old_lock)):
            dest = report["original_final"]
        elif (m=="confirm" and reg["decision_sha256"]==sha(guard_lock)):
            dest = report["new_confirm"]
        else:
            raise ValueError("Expected a paired original Final or a new sealed confirmation.")
        # The second workload can reuse an already planned all-candidate
        # Final, but only if the guard predates that run's registration.
        guard_frozen_before_registration = new["locked_epoch"]<reg["epoch"]
        try_guard = guard_frozen_before_registration and (m=="confirm" or compare_on_original)
        if m=="confirm" and not try_guard:
            raise ValueError("The guarded confirmation was not sealed before registration.")
        by = {r["case"]:r for r in d["arms"]}
        agg = by.get("agg"+str(len(reg["gpus"])))
        measured = {layout:service(r,quality_pairs(problem_pairs(r,agg)) if agg else {})
                    for layout,r in by.items()}
        outcomes = [{k:r[k] for k in ("layout_id","architecture","offered","interactive_pct","reasoning_pct",
                    "valid_verification_pct","paired_quality_NI","eligible_I","warm_jit_qualified")}
                    for r in measured.values()]
        eligible = [r["layout_id"] for r in outcomes if r["eligible_I"]]
        full = set(by)==set(reg["layouts"]) and all(r["warm_jit_qualified"] for r in outcomes)
        choices = {}
        for label,lock in (("original",old),("guard",new)):
            if label=="guard" and not try_guard:
                continue
            chosen = lock["result"]["selected"]["I"]
            row = measured.get(chosen)
            choices[label] = dict(selected=chosen,
                false_feasible=(not row["eligible_I"]) if row and row["warm_jit_qualified"] else None,
                missed_eligible=bool(eligible and (not row or not row["eligible_I"])) if full else None,
                abstention_supported=(not eligible) if chosen is None and full else None)
        detail = {key:windows(root,by[key]) for key in
                  {r["selected"] for r in choices.values()} if key in by}
        dest.append(dict(scope=reg["name"],review_sha256=sha(path),budget_complete=full,
                         guard_frozen_before_registration=guard_frozen_before_registration,
                         manifests=reg["manifests"],
                         choices=choices,eligible=eligible,arms=outcomes,token_windows=detail))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    long = commands.add_parser("cost")
    for key in ("profile","long","decision","out"):
        long.add_argument("--"+key,type=Path,required=True)
    interactive = commands.add_parser("interactive")
    for key in ("root","original","guard","out"):
        interactive.add_argument("--"+key,type=Path,required=True)
    interactive.add_argument("--report",type=Path,action="append",required=True)
    interactive.add_argument("--compare-on-original",action="store_true")
    a = parser.parse_args()
    if a.mode=="cost":
        result = matched_long(a.profile,a.long,a.decision)
        print(result["short"],result["long"],result["gpu_s_reduction"])
    else:
        result = audited_runs(a.root,a.original,a.guard,a.report,compare_on_original=a.compare_on_original)
        print([(len(result[k]),[r["choices"] for r in result[k]]) for k in ("original_final","new_confirm")])
    save(a.out,result)


if __name__=="__main__":
    main()
