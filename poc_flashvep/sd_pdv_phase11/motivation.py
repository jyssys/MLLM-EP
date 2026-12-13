"""Assemble qualified physical load points and preserve all failed attempts."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.correctness import references, scan
from ..sd_pdv_phase8.serving import collect
from ..sd_pdv_phase8.summary import collect_evidence
from ..sd_pdv_phase10.motivation import (axis, covered_request_check, default_budget, get_numeric,
    load_csv, provenance, streaming_observer, trial_receipts, valid)


QPS={"CONTROLLED_2GPU":(.2,.4,.6,.7,.8,.85,1.),
     "NATURAL_3GPU":(1.,1.6,2.,3.,3.2,4.,4.8,5.,6.,6.4)}


def coverage(qual, observations):
    for note in qual:
        name=note["run"]
        paired=observations[name]
        obs=read(Path(note["remote"]["source"])).get("rows",[])
        used={r["ordinal"] for r in paired}
        for arm,group in (("all_profile_requests",obs),
                          ("paired_accounting_subset",[r for i,r in enumerate(obs) if i in used])):
            normal=[r for r in group if r["status"]=="OK"]
            yield dict(run=name,qps=note["qps"],population=arm,offered=len(group),normal=len(normal),
                       mean_input_tokens=mean(r["input_tokens"] for r in normal) if normal else None,
                       mean_output_tokens=mean(len(r["output_ids"]) for r in normal) if normal else None,
                       evidence=note["evidence"],
                       scope="Capture-window composition check. Not a correction for selection bias.")


def round_differences(qualified, by_run):
    """Decompose group-mean differences without assuming the same sampled documents."""
    for a,b in combinations(sorted(qualified,key=lambda r:r["qps"]),2):
        if (a["qps"]==b["qps"] or a.get("request_bank_sha256")!=b.get("request_bank_sha256")
                or a.get("seed")!=b.get("seed")
                or a.get("requested_n")!=b.get("requested_n")):
            continue
        x,y=(by_run[p["run"]] for p in (a,b))
        cx,cy=(p["remote_physical_cycles_mean"] for p in (a,b))
        rx,ry=(p["dv_boundary_ms_per_observed_cycle"] for p in (a,b))
        if None in (cx,cy,rx,ry):
            continue
        shared={r["document"] for r in x}&{r["document"] for r in y}
        yield dict(qps_a=a["qps"],qps_b=b["qps"],run_a=a["run"],run_b=b["run"],
            requests_a=len(x),requests_b=len(y),shared_documents=len(shared),
            cycles_a=cx,cycles_b=cy,ms_per_observed_cycle_a=rx,ms_per_observed_cycle_b=ry,
            observed_cycle_term_ms=(cy-cx)*rx,per_cycle_term_ms=cy*(ry-rx),
            actual_boundary_mean_delta_ms=b["mean_recurrent_ms"]-a["mean_recurrent_ms"],
            evidence="QUALIFIED_GROUP_ACCOUNTING_NOT_CAUSAL")


def assemble(raw, previous_phase, reference_roots, out):
    old=previous_phase/"final_release"/"motivation"
    old_curves=old/"qps_overhead_sweep.csv"
    old_rows=old/"communication_requests.csv"
    measured=collect(raw)
    refs=defaultdict(list)
    for base in (*reference_roots,previous_phase,raw):
        for k,values in references(base).items():
            refs[k].extend((cap,tok,str(base/source)) for cap,tok,source in values)
    accuracy=list(scan(raw,refs))
    physical=raw/"accounted"
    new,qual,req,_,_,_,edges,_,_,by_run=collect_evidence(raw,measured,physical,accuracy,True)
    trials=trial_receipts(raw,new)
    new_points=[provenance(r,raw)|dict(
        axis=axis(r),source_phase="XI",mean_kv_ms=get_numeric(r,"kv_exposed_ms_mean"),
        mean_recurrent_ms=get_numeric(r,"dv_remote_noncompute_boundary_ms_mean"))
        for r in new if (axis(r) and r["method"]=="dflash" and r["k"]==15
                         and default_budget(r,raw))]
    historic=[r|dict(evidence_source=str(old_curves)) for r in load_csv(old_curves)
              if r["axis"] in QPS and r["source_phase"]!="PLANNED"]
    keep={r["run"] for r in new_points}
    previous={r["run"] for r in historic if r.get("run")}
    failures=[r|dict(axis=axis(r),source_phase="XI") for r in trials if r["run"] not in keep
              and r["evidence"]=="HOLD_MEASUREMENT"]
    points=historic+new_points+failures
    for ax,grid in QPS.items():
        for q in grid:
            if not any(r["axis"]==ax and float(r["qps"])==q and valid(r) for r in points):
                tried=any(r["axis"]==ax and float(r["qps"])==q for r in points)
                points.append(dict(qps=q,axis=ax,source_phase="PLANNED",
                                   evidence="HOLD_MEASUREMENT" if tried else "UNMEASURED"))
    clean=[r|dict(evidence="CLEAN_BATCH_INVARIANT_COMPANION") for r in measured
           if r["run"] in {t["run"] for t in trials} and r["part"] in (0,2)]
    out.mkdir(parents=True)
    csv_write(out/"qps_overhead_sweep.csv",points)
    csv_write(out/"communication_requests.csv",
        [r|dict(evidence_source=str(old_rows)) for r in load_csv(old_rows) if r["run"] in previous]+
        [r|dict(source_phase="XI") for r in req])
    csv_write(out/"physical_trial_status.csv",trials)
    csv_write(out/"physical_edge_pairs.csv",edges or [{"evidence":"UNMEASURED"}])
    csv_write(out/"qps_clean_serving_companion.csv",clean or [{"evidence":"UNMEASURED"}])
    csv_write(out/"capture_coverage.csv",list(coverage(qual,by_run)) or [{"evidence":"UNMEASURED"}])
    csv_write(out/"qps_cycle_decomposition.csv",
              list(round_differences([r for r in new_points if valid(r)],by_run))
              or [{"evidence":"UNMEASURED"}])
    csv_write(out/"observer_covered_requests.csv",
              [r for f in sorted(physical.glob("physical_*.json")) for r in covered_request_check(f)]
              or [{"evidence":"UNMEASURED"}])
    csv_write(out/"streaming_observer_diagnostic.csv",
              [r for f in sorted(physical.glob("physical_*.json")) for r in streaming_observer(f)]
              or [{"evidence":"UNMEASURED"}])
    write(out/"qps_axis.json",points)
    write(out/"qps_qualification_receipts.json",dict(
        new=qual,exact_reference=accuracy,trials=trials,
        previous_csv_sha256={str(p):digest(p) for p in (old_rows,old_curves)},
        scope="Physical phase-VIII accounting; qualified clean serving is a separate result."))
    print("Qualified curves",[(r["axis"],r["source_phase"],r["qps"],r["requests"])
                              for r in points if valid(r)],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("raw","previous","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--reference",action="append",default=[],type=Path)
    a=p.parse_args()
    assemble(a.raw,a.previous,a.reference,a.out)


if __name__=="__main__":
    main()
