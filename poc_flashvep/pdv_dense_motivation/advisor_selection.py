"""Choose reproducible AS-IS/TO-BE examples without mixing trials or budgets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from .paired import LAYOUT, complete_warm, paired_mode
from .viewer import group_key


def select(rows, paired):
    by_path={r["path"]:r for r in rows}
    accepted=defaultdict(list)
    for x in paired["comparisons"]:
        if x["budget"]==2 and x["favorable_to_agg"]:
            accepted[x["layout"]].append(x)
    favored={}
    deadlines={}
    for label,options in accepted.items():
        # Prefer more independent starts, then a fixed workload order.
        result=min(options,key=lambda x:(-len(x["pairs"]),x["pair"],x["qps"],x["interval"],x["mode"]))
        center=result["ratios"]["final_p95"]["estimate"]
        near=min(result["pairs"],key=lambda p:(abs(p["ratios"]["final_p95"]-center),p["repeat"]))
        favored[label]=group_key(by_path[near["candidate"]])
        deadlines[label]=near["deadline_s"]

    three=defaultdict(dict)
    for r in rows:
        if (r["experiment"].startswith("verify_m1_r") and r["experiment"].endswith("_tuned_3")
                and r["count"]==128 and r["qps"]==2.5 and r["verify_every"]==1
                and complete_warm(r) and paired_mode(r,"tuned")=="tuned_saturation"):
            three[group_key(r)][LAYOUT(r)]=r
    names=("pdv/pdv/pdv","p/d/v","pd/pd/v")
    comparable={key:arms["p/d/v"]["final_ms"]["p95"]/arms["pdv/pdv/pdv"]["final_ms"]["p95"]
                for key,arms in three.items() if set(arms)==set(names)
                and all(x["complete"]==128 for x in arms.values())}
    three_key=min(comparable,key=lambda k:(abs(comparable[k]-median(comparable.values())),k)) if comparable else None
    selected=set(favored.values())
    if three_key:
        selected.add(three_key)
    for r in rows:
        if r["qps"]==2.5 and r["experiment"] in ("m1_bon4_two_gpu_load","m1_beam_two_gpu_matched_load"):
            selected.add(group_key(r))
        if three_key and r["experiment"]==three[three_key]["p/d/v"]["experiment"] and r["qps"]==4.:
            selected.add(group_key(r))
    crossover=sorted({r["experiment"] for r in rows if r["experiment"].endswith(("_tuned_2","_tuned_3"))
                      and paired_mode(r,"tuned")=="tuned_saturation" and r["count"]==128})
    return dict(favorables=favored,trace_keys=sorted(selected),max_traces=10,
                two_gpu=favored.get("pd/v") or favored.get("pv/d"),
                three_gpu=three_key,two_deadline=deadlines.get("pd/v",deadlines.get("pv/d",60)),
                three_deadline=30 if three_key else 60,crossover_experiments=crossover,
                note=("Favorable examples compare with measured Agg at the same budget. "
                      "Selection uses the median paired latency effect among qualifying independent starts. "
                      "Each panel shows one actual trace. No evidence is mapped to a missing architecture."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("runs","paired","out"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    rows=json.loads(a.runs.read_text())["runs"]
    paired=json.loads(a.paired.read_text())
    with a.out.open("x") as f:
        json.dump(select(rows,paired),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
