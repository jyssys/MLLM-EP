"""Measure per-user host blocking in the fixed-residency V-routing control."""

import argparse
import gzip
import json
from pathlib import Path

from ..pd_tts_salience_workload_reduction.profile_b import length, overlap, union
from ..pdv_feedback_aware_placement.feedback_metrics import generator_descendants
from .budget import write_table
from .demand import qualified
from .optimizer import save, sha


ARMS=("both_first","fixed_v6","fixed_v7","both_last")
PRESSURE_CASES=("agg3","hybrid_2g1v","hybrid_1g2v")


def request_spans(r,lo,hi):
    """Critical verification must have a later generator descendant."""
    deps=generator_descendants(r.get("dag",[]))
    g=union([(x["started"],x["ended"]) for x in r["generations"] if x.get("ended") is not None],lo,hi)
    b=union([(x["v_submit"],x["v_ready"]) for x in r["verifications"]
             if x.get("blocking") and x["id"] in deps and x.get("v_ready") is not None],lo,hi)
    gen_inflight=[(x["d_submit"],x["d_ready"]) for y in r["generations"] for x in y["emissions"]
                  if x.get("d_ready") is not None]
    return g,b,gen_inflight


def window(requests,lo,hi):
    lifetime=0.
    only_gate=0.
    all_g=[]
    all_gate=[]
    all_streams=[]
    for r in requests:
        a,b=max(lo,r["scheduled"]),min(hi,r["done"])
        if a>=b:
            continue
        lifetime+=b-a
        g,gate,streams=request_spans(r,a,b)
        # Union within each user first. Never sum overlaps of its branches.
        only_gate+=length(gate)-length(overlap(gate,g))
        all_g.extend(g)
        all_gate.extend(gate)
        all_streams.extend(streams)
    g=union(all_g,lo,hi)
    gate=union(all_gate,lo,hi)
    wall=hi-lo
    return dict(window_s=wall,observed_request_s=lifetime,blocking_without_own_generator_s=only_gate,
                average_unsettled=lifetime/wall,
                average_users_in_v_gate_without_own_g=only_gate/wall,
                fraction_request_s_in_v_gate_without_own_g=only_gate/lifetime if lifetime else None,
                fraction_wall_any_g=length(g)/wall,
                fraction_wall_any_native_generation_stream=length(union(all_streams,lo,hi))/wall,
                fraction_wall_any_v_gate_without_any_g=(length(gate)-length(overlap(gate,g)))/wall)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--counterexample",action="store_true",
                   help="Use the matched 3GPU pressure comparison with different model replicas.")
    a=p.parse_args()
    name,field,order=("m1_cal_pressure_3g","case",PRESSURE_CASES) if a.counterexample else (
        "m1_dev_resident_4g","arm",ARMS)
    rows=[r for r in json.loads(a.runs.read_text())["runs"]
          if r["experiment"]==name and qualified(r) and r[field] in order]
    identity={(r["trace_key"],tuple(r["gpus"])) for r in rows}
    if len(identity)!=1 or len(rows)!=len(order) or {r[field] for r in rows}!=set(order):
        p.error("Use the expected warm-qualified arms of one trace and physical GPU set.")
    if not a.counterexample and len({r["startup_epoch"] for r in rows})!=1:
        p.error("The residency control must keep a single server start.")
    result=[]
    for r in sorted(rows,key=lambda r:order.index(r[field])):
        path=a.root/r["path"]
        if sha(path)!=r["sha256"]:
            raise ValueError(f"Native trace changed: {path}.")
        with gzip.open(path,"rt") as f:
            raw=json.load(f)
        s=r["sustained"]
        cuts=s["interior_fractions"]
        times=[raw["zero"]+f*s["observation_horizon_s"] for f in cuts]
        periods=[("interior",times[0],times[-1])]+[(str(i+1),lo,hi) for i,(lo,hi) in enumerate(zip(times,times[1:]))]
        for label,lo,hi in periods:
            result.append(dict(source=r["path"],sha256=r["sha256"],arm=r[field],
                active_v=len(r["observed_verifier_workers"]),period=label,
                offered=r["count"],verified=r["verified"],qps=r["qps"],realized_qps=r["realized_qps"],
                **window(raw["rows"],lo,hi)))
    a.out.mkdir(parents=True,exist_ok=False)
    write_table(a.out/"host_gates.csv",result)
    setup=("Matched Native placement comparison. Model replicas may differ. " if a.counterexample
           else "One live server start. Model residency stays fixed. ")
    save(a.out/"host_gates.json",dict(scope=("MEASURED_HOST_TRACE / MATCHED_PLACEMENT"
         if a.counterexample else "MEASURED_HOST_TRACE / RESIDENCY-CONTROL"),
        limitation=setup+"A known later generator descendant is required. "
        "Incomplete event traces are conservative. Client request-seconds and overlapping host intervals are not GPU idle, GPU service demand, or a runtime-available predictor.",
        rows=result))


if __name__=="__main__":
    main()
