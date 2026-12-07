"""Evaluate pre-deployment demand forecasts without fitting to final traces."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from ..pdv_capacity_aware_placement.evaluate import pct
from ..pdv_capacity_aware_placement.optimizer import save, sha


KEYS=("p_input","p_initial","p_append","d_tokens","v_candidates","v_input","v_critique","v_verdict_input")


def compare(report, forecasts):
    if report["scope"]!="MEASURED_NATIVE_HELD_OUT":
        raise ValueError("Require sealed Native runs.")
    rows=[]
    for c in report["cells"]:
        reference=next((m for k,m in c["metrics"].items() if k.startswith("agg")), None)
        if reference is None:
            continue
        datum=c["dataset"].split("_")[1]
        seen=set()
        for source,fore in forecasts:
            w=fore["workload"]
            f=fore["original"]
            if (w["pair"]!=c["pair"] or w["qps"]!=c["qps"] or w["arrival"]!=c["arrivals"] or
                    w["algorithm"]!=c["algorithm"] or w["width"]!=c["width"] or
                    w["interval"]!=c["interval"] or w["bon_share"]!=c["bon_fraction"] or
                    f["physical_gpus"]!=c["gpus"] or w["deadline"]!=c["deadline"]):
                continue
            case_datum=source[1]
            if case_datum!=datum:
                continue
            variants=fore["candidate_comparisons"]
            predicted={k:v["point_demand"] for k,v in variants.items()}
            for label,level in (("D0","0"),("D1","1")):
                if label not in predicted:
                    known=[v["demand"]["work"] for v in f["methods"][level].get("predictions",[])
                           if v.get("estimate_available")]
                    if known:
                        predicted[label]=known[0]
            for variant,values in predicted.items():
                if variant in seen:
                    # Supplementary policies may use the same forecast.
                    continue
                actual=reference["work_per_offered"]
                known_keys=[k for k in KEYS if k in actual and k in values]
                errors={k:values[k]/actual[k]-1. for k in known_keys if actual[k]>0}
                rows.append(dict(family=c["family"],experiment=c["experiment"],dataset=c["dataset"],
                    reference=reference["key"],n=reference["count"],valid=reference["verified"],
                    warm_qualified=reference["qualified_warm"],model=variant,
                    source=str(source[0]),forecast_sha256=sha(source[0]),
                    measured={k:actual[k] for k in known_keys},
                    predicted={k:values[k] for k in known_keys},signed_error=errors))
                seen.add(variant)
    return rows


def summarize(rows):
    by=defaultdict(lambda:defaultdict(list))
    for s in rows:
        if not s["warm_qualified"]:
            continue
        for k,e in s["signed_error"].items():
            by[s["model"],k][s["family"]].append(e)
    out=defaultdict(dict)
    for (model,k),families in sorted(by.items()):
        a=[mean(abs(e) for e in rr) for rr in families.values()]
        steps=[e for rr in families.values() for e in rr]
        out[model][k]=dict(families=len(families),starts=len(steps),family_weighted_mape=mean(a),
                           median_abs_error=pct(list(map(abs,steps)),.5),
                           worst_under=abs(min(min(steps),0.)))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heldout",type=Path,action="append",required=True)
    p.add_argument("--study",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    forecasts=[]
    for path in a.study:
        entry=json.loads(path.read_text())
        src=Path(entry["forecast"])
        if sha(src)!=entry["forecast_sha256"]:
            raise ValueError("A registered plan's forecast changed.")
        forecasts.append(((src,entry["design"]["data"]),json.loads(src.read_text())))
    rows=[r for p in a.heldout for r in compare(json.loads(p.read_text()),forecasts)]
    save(a.out,dict(scope="FROZEN_FORECAST_ON_LOCKED_NATIVE",
                    heldout_sha256={str(p):sha(p) for p in a.heldout},
                    studies_sha256={str(p):sha(p) for p in a.study},
                    rows=rows,errors=summarize(rows),
                    caveat="The tuned Agg layout is the fixed reference; it is not selected after measuring speed. "
                    "Measured work is per offered request. Errors include load-dependent work lost to failure. "
                    "Long runs can repeat questions; starts and families are reported separately."))


if __name__=="__main__":
    main()
