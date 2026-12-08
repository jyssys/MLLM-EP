"""Use the native prefix client with a shared sampler warm-up and static V routing."""

import json
from math import inf
from time import monotonic

from ..pd_verification_disaggregation.run import good_decode
from ..pdv_dense_motivation.run import DenseSearch
from ..pdv_uncertainty_aware_placement import prefix_client as prefix
from ..pdv_uncertainty_aware_placement.analysis.prime_client import prime
from ..pdv_uncertainty_aware_placement.signals import finished_by, valid


def parser():
    p = base_parser()
    p.add_argument("--verifier-routing", choices=("affinity", "pool"), default="affinity")
    return p


base_parser, base_serve, base_snapshot = prefix.parser, prefix.serve, prefix.snapshot
base_choose = DenseSearch.choose


def choose(self, lanes, ordinal, affinity=None):
    # Same pooled routing as the Motivation Agg control. The Native engines
    # and their physical placement do not change.
    if self.a.verifier_routing == "pool" and lanes and all(w["role"] == "v" for w in lanes):
        affinity = None
    return base_choose(self, lanes, ordinal, affinity)


def interactive(r):
    branches = r.get("branches", ())
    return (valid(r) and r["final_ms"] <= 60_000 and bool(branches) and
            all(b.get("times") and good_decode(b) for b in branches) and
            min(b["times"][0] for b in branches) <= 5000)


def snapshot(rows, *, zero, cut, deadline, add_burst=False):
    rows = list(rows)
    record = base_snapshot(rows, zero=zero, cut=cut, deadline=deadline, add_burst=add_burst)
    matured_i = [r for r in rows if r["scheduled"]+60 <= cut]
    record.update(i_matured=len(matured_i),
                  interactive_on_time=sum(interactive(r) for r in matured_i if finished_by(r, cut)),
                  p_outstanding=sum(g.get("p_submit", inf)<cut<=g.get("p_ready", inf)
                                    for r in rows if not finished_by(r, cut)
                                    for g in r.get("generations", ())))
    return record


def stop_rule(spec, snapshots):
    """Use only observed deadlines and persistent growth. Never stop active requests."""
    r = snapshots[-1]
    n = r["rung"]
    if n >= spec["max_rung"]:
        return dict(stop=True, reason="FIDELITY_CAP")
    if spec["mode"] == "record" or n < 64:
        return dict(stop=False, reason="CONTINUE")
    r_lo, r_hi = prefix.pass_interval(r["on_time_matured"], r["matured"])
    i_lo, i_hi = prefix.pass_interval(r["interactive_on_time"], r["i_matured"])
    r_fail = r["matured"] >= 24 and r_hi < .90
    i_fail = r["i_matured"] >= 24 and i_hi < .95
    # For this profile, report the separate 60s joint Decode outcome. If the
    # I deadline has not matured, do not prune using the shorter R deadline.
    if r_fail and i_fail:
        return dict(stop=True, reason="BOTH_DEADLINES_FAIL", r_bounds=[r_lo, r_hi], i_bounds=[i_lo, i_hi])
    changes = list(zip(snapshots[-3:], snapshots[-2:])) if len(snapshots)>=3 else []
    growing = [key for key in ("outstanding","p_outstanding","d_outstanding","v_outstanding")
               if changes and all((b[key]-a[key])>.10*max(1,b["offered"]-a["offered"])
                                  for a,b in changes)]
    if n >= 128 and r["matured"] >= 48 and r_lo >= .90 and (
            i_fail or (r["i_matured"] >= 48 and i_lo >= .95)) and not growing:
        return dict(stop=True, reason="ENCLOSED_PROFILE_WITHOUT_GROWTH",
                    r_bounds=[r_lo, r_hi], i_bounds=[i_lo, i_hi])
    return dict(stop=False, reason="EXTEND_QUEUE" if growing else "EXTEND_EVIDENCE",
                growing=growing, r_bounds=[r_lo, r_hi], i_bounds=[i_lo, i_hi])


async def serve(a, ready, rows, verifier, warm_rows):
    began = monotonic()
    info = await prime(ready, a.temperature)
    print(json.dumps({"primer":info}), flush=True)
    raw = await base_serve(a, ready, rows, verifier, warm_rows)
    raw["sampler_priming"] = info
    raw["warm_client_begin_mono"] = began
    return raw


def main():
    DenseSearch.choose = choose
    prefix.parser, prefix.serve, prefix.snapshot, prefix.stop_rule = parser, serve, snapshot, stop_rule
    prefix.main()


if __name__ == "__main__":
    main()
