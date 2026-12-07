"""Audit measured Hidden Demand decisions, actual costs, and locked outcomes."""

import argparse
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..compare_profiles import OBJECTIVE, cells_by_family, compare, summarize
from ..evidence_figures import read
from .extended_viewer import profile


MODES=("ready","cadence","search")
CONTROLS=("profile_tri","profile_emp","profile_halving","profile_queue","profile_phase",
          "profile_incumbent_generic","B1_FixedHybrid","B7_Empirical")


def audit(root,registry,heldout):
    reg=read(registry)
    results={}
    for mode in MODES:
        r=profile(root,reg,mode)
        if "attempts" not in r:
            results[mode]=dict(scope=r["state"],expected_case=r["key"])
            continue
        log=[(a,c) for a in r["attempts"] for c in a["checkpoints"]]
        signals=[c["action"]["hidden_risk"] for _,c in log if "hidden_risk" in c["action"]]
        effects=[dict(candidate=a["candidate"],rung=c["rung"],risk=c["action"]["hidden_risk"])
                 for a,c in log if c["action"]["reason"]=="EXTEND_FROZEN_RELEASE_RISK"]
        durations=[c["decision_overhead_s"]*1000 for _,c in log]
        total=r["reserved_gpu_s"]+r["scout_gpu_s"]
        results[mode]=dict(scope=r["scope"],chosen=r["chosen"],reservation_gpu_s=r["reserved_gpu_s"],
            scout_gpu_s=r["scout_gpu_s"],cap_gpu_s=r["cap_gpu_s"],within_cap=total<=r["cap_gpu_s"],
            raw_sources={k:r[k] for k in ("plan_sha256","lease_sha256","choice_sha256")},
            measured_attempts=[dict({k:a[k] for k in ("candidate","rung","count","status","reason")})
                               for a in r["attempts"]],
            checkpoints=len(log),risk_evaluated=len(signals),
            fallbacks=sum(s["fallback"] for s in signals),
            extended_by_risk=effects,decision_overhead_ms=summarize(durations))
    paired=[]
    missing=[]
    proof=None
    if heldout:
        truth=read(heldout)
        if truth["scope"]!="MEASURED_NATIVE_HELD_OUT" or any(
                c["dataset"]!=reg["heldout_manifest"] or c["family"]!="hidden_matched_q3p05"
                for c in truth["cells"]):
            raise ValueError("Use the separately locked Hidden Demand confirmation.")
        proof=sha(heldout)
        missing=truth["missing_starts"]
        groups=cells_by_family([(heldout,truth)])
        for mode in MODES:
            for base in (*CONTROLS,*(f"profile_hidden_{m}" for m in MODES if m!=mode)):
                result=compare(groups,f"profile_hidden_{mode}",base,objective=OBJECTIVE)
                if result["included_profiles"]:
                    paired.append(result)
    return dict(scope="ACTUAL_NATIVE_PROFILE_ABLATION_AND_SEPARATE_CONFIRMATION",
                registry_sha256=sha(registry),profiles=results,comparison=paired,
                heldout_sha256=proof,missing_confirmation_starts=missing,
                boundary="The registered cap is not an equal actual expense. Preserve each reservation. "
                         "A checkpoint prediction does not imply the policy changed. Reused prior "
                         "baseline receipts were charged at original cost; the hold-out is independent.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","registry","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--heldout",type=Path)
    a=parser.parse_args()
    save(a.out,audit(a.root,a.registry,a.heldout))


if __name__=="__main__":
    main()
