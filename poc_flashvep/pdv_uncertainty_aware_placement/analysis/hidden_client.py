"""Add a frozen release-deficit risk check to the Native Prefix Client."""

import json
import os
from pathlib import Path

import numpy as np

from ...pdv_capacity_aware_placement.optimizer import sha
from .. import prefix_client
from ..risk import score, vector
from .hidden_demand import observed_prefix, predictors


MODES={
    "ready":"user_dv_ready",
    "cadence":"user_dv_cadence",
    "search":"user_dv_search",
}


def make_wrapper(mode, calibration, pair):
    key=MODES[mode]
    bank={tuple(c["shape"]):dict(curve=np.asarray(c["curve"]),reps=c["reps"])
          for c in calibration["bank"]}
    prior_serve=prefix_client.serve
    original_stop=prefix_client.stop_rule
    original_snapshot=prefix_client.snapshot
    limit=calibration["thresholds"]

    async def serve(a,ready,rows,verifier,warm):
        if a.bon_fraction or a.algorithm!="beam":
            raise ValueError("The new release-risk cohort declares one Semantic Beam policy.")
        settings={k:getattr(a,k) for k in ("algorithm","width","verify_every","rounds","fanout")}
        sampled={}

        def observe(states, *, zero, cut, deadline, add_burst=False):
            cohort=list(states)
            result=original_snapshot(cohort,zero=zero,cut=cut,deadline=deadline,add_burst=add_burst)
            sampled[result["cut_s"]]=observed_prefix(cohort,settings=settings,pair=pair,
                                                     deadline=deadline,cut=cut)
            return result

        def decide(spec, snapshots):
            result=original_stop(spec,snapshots)
            last=snapshots[-1]
            model_group=calibration["models"].get(str(last["rung"]),{})
            if not model_group or not sampled.get(last["cut_s"]):
                return result
            data=dict(base=vector(snapshots,spec["deadline_s"],"phase"),
                      requests=sampled.pop(last["cut_s"]))
            xs,amounts,coverage=predictors(data,bank)
            observed=len(data["requests"])
            fraction=sum(coverage.values())/max(1,observed)
            fallback=fraction<limit["minimum_reference_coverage"]
            chosen="user_dv_ready" if fallback else key
            model=model_group.get(chosen)
            risk=score(model,xs[chosen]) if model else None
            evidence=dict(model=chosen,planned_model=key,fallback=fallback,
                         supported=coverage,observed=observed,score=risk,potential=amounts,
                         unit="Expected branch or candidate counts, not GPU activity.")
            if (result["reason"]=="MATURED_DEADLINE_SUCCESS" and risk is not None
                    and risk>=limit["predict_failure"]):
                result.update(stop=False,reason="EXTEND_FROZEN_RELEASE_RISK")
            result["hidden_risk"]=evidence
            return result

        prefix_client.snapshot=observe
        prefix_client.stop_rule=decide
        try:
            out=await prior_serve(a,ready,rows,verifier,warm)
        finally:
            prefix_client.snapshot=original_snapshot
            prefix_client.stop_rule=original_stop
        out["hidden_risk_receipt"]=dict(variant=mode,thresholds=limit,
            support="References come only from earlier development traces. No final events enter a cut.")
        return out
    return serve


def main():
    mode=os.environ["PDVU_HD_VARIANT"]
    path=Path(os.environ["PDVU_HD_CALIBRATION"])
    if sha(path)!=os.environ["PDVU_HD_CALIBRATION_SHA"]:
        raise ValueError("Frozen calibration changed.")
    doc=json.loads(path.read_text())
    if doc["scope"]!="FROZEN_HISTORICAL_NATIVE_RISK":
        raise ValueError("Use the archived development-only risk fit.")
    prefix_client.serve=make_wrapper(mode,doc,os.environ["PDVU_HD_PAIR"])
    prefix_client.main()


if __name__=="__main__":
    main()
