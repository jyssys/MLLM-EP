"""Evaluate restricted phase-cost baselines on already measured, held-out placements."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

from ..pdv_feedback_aware_placement.optimizer import calibration_descriptor, capacity_replay, triinfer_style
from .paired import EXPECTED_LAYOUTS, LAYOUT, calibration, complete_warm, metrics_by_deadline, paired_mode, paired_results, policy_key


REFERENCE={"m1":"three_m1_online_screen","m3":"three_m3_online_screen"}
REPLAYS={"m1":("three_m1_online_screen","three_m1_screen_retry"),
         "m3":("m3_screen_pair","m3_screen_split","three_m3_online_screen")}
def ref_view(row):
    nx=row["nixl"].get("d",{})
    return dict(path=row["path"],characterization=row["workload"],completed=row["complete"],
                tpot_p95_ms=row["tpot_ms"]["p95"],nixl_transfers=nx.get("transfers",0),
                nixl_seconds=(nx.get("transfers",0)*(nx.get("transfer_wall",{}).get("mean_ms") or 0)/1000))


def anchor(row, ceiling, profile, accuracy_floor):
    m=metrics_by_deadline(row,ceiling)
    quality_ok=row["accuracy"]>=accuracy_floor-1e-9
    valid=complete_warm(row) and quality_ok
    if profile=="reasoning":
        valid &= m["valid_verified"]/row["count"]>=.9
    decode=row["interactive"]["decode_pass"]/row["count"]
    return dict(layout=LAYOUT(row).replace("/",","),qps=row["qps"],path=row["path"],
                decode_rate=1. if valid and profile=="reasoning" else decode if valid else 0.,
                measured_decode_rate=decode,
                verified_gp=m["verified_completion_goodput"] if profile=="reasoning" else row["interactive"]["correct_goodput"],
                eligible=valid and (profile=="reasoning" or decode>=.95))


def evaluate(rows, calibration_names):
    known=calibration(rows,calibration_names)
    paired=paired_results(rows,known)["crossovers"]
    repo_groups=defaultdict(dict)
    out=[]
    for row in rows:
        match=re.match(r"verify_(m[1-5])_r(\d+)_(ref|tuned)_",row["experiment"])
        if match and row["count"]>=128:
            pair,repeat,mode=match.groups()
            repo_groups[pair,int(repeat),paired_mode(row,mode),row["budget"],row["trace_key"]][LAYOUT(row)]=row
    for cell in paired:
        pair=cell["pair"]
        budget=cell["gpu_budget"]
        paths=repo_groups[pair,cell["repeat"],cell["mode"],budget,cell["trace_key"]]
        arms=EXPECTED_LAYOUTS[budget]
        if pair not in REFERENCE or not arms<=paths.keys() or not cell["deadline_from_calibration"]:
            continue
        match=paths["/".join(["pdv"]*budget)]
        key=policy_key(match)
        source=[r for r in rows if r["experiment"]==REFERENCE[pair] and LAYOUT(r)=="p/d/v"
                and policy_key(r)==key and r["complete"] and r["warm"]["qualified"]]
        if not source:
            continue
        desc=calibration_descriptor(ref_view(min(source,key=lambda r:r["qps"])))
        samples=[r for r in rows if r["experiment"] in REPLAYS[pair] and r["budget"]==budget
                 and policy_key(r)==key and LAYOUT(r) in arms]
        ceiling=cell["deadline_s"]
        agg="/".join(["pdv"]*budget)
        bounds={r["qps"]:r["accuracy"]-.05 for r in samples if LAYOUT(r)==agg}
        for profile in ("reasoning","legacy"):
            baseline=[anchor(r,ceiling,profile,bounds[r["qps"]]) for r in samples if r["qps"] in bounds]
            measured=[anchor(paths[name],ceiling,profile,match["accuracy"]-.05) for name in sorted(arms)]
            scope=[{k:v for k,v in r.items() if k!="measured_decode_rate"} for r in measured]
            order=[name for _,name in triinfer_style(scope,desc)]
            shortlist,receipts=capacity_replay(scope,baseline,cell["qps"],desc,top_k=min(3,len(arms)))
            best=max((r for r in measured if r["eligible"]),key=lambda r:r["verified_gp"],default=None)
            picks=[]
            for strategy,name in (("phase_cost_only",order[0]),("limited_capacity_replay",shortlist[0])):
                selected=next(r for r in measured if r["layout"]==name)
                qualified_gp=selected["verified_gp"] if selected["eligible"] else 0.
                regret=(best["verified_gp"]-qualified_gp)/best["verified_gp"] if best and best["verified_gp"] else None
                picks.append(dict(strategy=strategy, selected=selected, regret=regret))
            out.append(dict(pair=pair,budget=budget,k=cell["interval"],qps=cell["qps"],repeat=cell["repeat"],
                            trace_key=cell["trace_key"],profile=profile,deadline_s=ceiling,empirical_best=best,
                            picks=picks,held_candidates=measured,shortlist=shortlist,calibration=receipts,
                            reference=desc,calibration_paths=sorted({r["path"] for r in baseline})))
    stats={}
    for profile in ("reasoning","legacy"):
        for strategy in ("phase_cost_only","limited_capacity_replay"):
            values=[r["regret"] for cell in out if cell["profile"]==profile for r in cell["picks"]
                    if r["strategy"]==strategy and r["regret"] is not None]
            stats[f"{profile}.{strategy}"]=dict(measured_cells=len(values),median_regret=median(values) if values else None,
                                               worst_regret=max(values) if values else None)
    return dict(scope="CALIBRATED_HOST_PROXY_OFFLINE_SELECTION_MEASURED_OUTCOMES",results=out,summary=stats,
                limitation="Reused bounded template ranking. Low-load phase costs are host proxies, not GPU demand. "
                "Calibration replay uses finite cohorts. This is not a reproduction of TriInfer and not an online optimizer. "
                "Each expected layout must have a matched held trace. Unqualified choices yield zero for regret; cells "
                "without any eligible layout have undefined regret. Reasoning uses a binary eligibility input to the "
                "legacy replay routine; measured decode rates are recorded separately.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--calibration",nargs="+",required=True)
    a=p.parse_args()
    rows=json.loads(a.runs.read_text())["runs"]
    with a.out.open("x") as f:
        json.dump(evaluate(rows,set(a.calibration)),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
