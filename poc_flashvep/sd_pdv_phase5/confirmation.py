"""Summarize paired starts without treating one request as an independent start."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from ..sd_pdv_phase2.review import write_csv,write_json


MATCHED_FIELDS=("gpus","offered","prompt_order_sha256","arrival_schedule_sha256","arrival_seed")
TIMING_FIELDS=("goodput","ttft_ms","tpot_ms","e2e_ms","tok_s")
ONLINE={"NATIVE_ONLINE_MEASURED","CUSTOM_ONLINE_MEASURED"}


def one_receipt(rows,entry,cell):
    selection=[r for r in rows if r["run"]==entry["run"] and r["layout"]==entry["layout"]
               and r["workload"]==cell["workload"] and float(r["qps"])==cell["qps"]
               and int(r["offered"])==cell["offered"] and r["evidence"] in ONLINE]
    if len(selection)!=1:
        raise ValueError(f"{cell['name']}: expected one serving receipt for {entry}; got {len(selection)}")
    if selection[0].get("eligible_for_placement_comparison")=="False":
        raise ValueError(f"{cell['name']}: a Runtime hold excludes {entry}")
    return selection[0]


def validate_trial(rows,cell):
    for field in MATCHED_FIELDS:
        if len({r[field] for r in rows})!=1:
            raise ValueError(f"{cell['name']}: mismatched {field}")
    algorithms={(r["method"],r["k"]) for r in rows if r["method"]!="ar"}
    if len(algorithms)>1:
        raise ValueError(f"{cell['name']}: mismatched speculative configuration")
    if cell.get("sustained") and any(float(r["offered_window_s"])<180 for r in rows):
        raise ValueError(f"{cell['name']}: arrival window is shorter than 180 seconds")


def aggregate(cell,rows):
    arms=cell["arms"]
    source=[(arm,[one_receipt(rows,start,cell) for start in arm["starts"]]) for arm in arms]
    if not source or not source[0][1]:
        raise ValueError("Register at least one actual matched start.")
    trials=list(zip(*(s for _,s in source),strict=True))
    for trial in trials:
        validate_trial(trial,cell)
    if len({trial[0]["gpus"] for trial in trials})!=1:
        raise ValueError("Independent starts must use the same physical GPU group.")
    if len({trial[0]["arrival_seed"] for trial in trials})!=len(trials):
        raise ValueError("The seed is repeated within this confirmation cell.")
    sums=[]
    for arm,values in source:
        if len({(r["run"],r["layout"]) for r in values})!=len(values):
            raise ValueError("A server start appears twice in this arm.")
        eligible=sum(r["eligibility_at_least_90"]=="True" for r in values)
        item=dict(cell=cell["name"],label=arm["label"],role=arm["role"],starts=len(values),
                  eligible_starts=eligible,gpus=values[0]["gpus"],
                  offered=sum(int(r["offered"]) for r in values),
                  completed=sum(int(r["completed"]) for r in values),
                  slo_count=sum(int(r["slo_count"]) for r in values))
        for key in TIMING_FIELDS:
            observed=[float(r[key]) for r in values if r.get(key) not in (None,"")]
            if observed:
                item[key+"_median"]=median(observed)
                item[key+"_min"]=min(observed)
                item[key+"_max"]=max(observed)
        sums.append(item)
    native=[x for x in sums if x["role"]=="native"]
    if not native:
        raise ValueError("Register at least one matching Native control.")
    control=max(native,key=lambda x:(x["eligible_starts"]==len(trials),x["goodput_median"]))
    for item in sums:
        item["reference"]=control["label"]
        for metric in TIMING_FIELDS:
            key=metric+"_median"
            if item.get(key) is not None and control.get(key):
                item[metric+"_relative_to_reference"]=item[key]/control[key]-1
    detail=[dict(cell=cell["name"],label=arm["label"],role=arm["role"],**row)
            for arm,values in source for row in values]
    return sums,detail


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--cells",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with (a.analysis/"serving.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    grouped,detail=[],[]
    for cell in json.loads(a.cells.read_text()):
        summary,trials=aggregate(cell,rows)
        grouped.extend(summary)
        detail.extend(trials)
    a.out.mkdir(parents=True,exist_ok=True)
    write_csv(a.out/"matched_summary.csv",grouped)
    write_csv(a.out/"matched_trials.csv",detail)
    write_json(a.out/"matched_summary.json",grouped)
    print(f"{len(grouped)} matched arm summaries; {len(detail)} matched serving receipts")


if __name__=="__main__":
    main()
