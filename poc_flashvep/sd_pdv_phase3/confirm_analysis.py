"""Pair confirmatory arms without selecting the pipeline on evaluation data."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from ..sd_pdv_phase2.review import write_csv, write_json


FIELDS = (
    "ttft_ms_p50","ttft_ms_p95","ttft_ms_p99",
    "tpot_ms_p50","tpot_ms_p95","tpot_ms_p99",
    "inter_emission_ms_p95","inter_emission_ms_p99","e2e_ms_p95",
    "tok_s","req_s","goodput","slo_attainment",
)


def stats(values):
    return dict(median=median(values),min=min(values),max=max(values),n=len(values))


def add_extension(lock, extension):
    """Preserve the superseded receipt without counting it as a source repeat."""
    for key in ("id","gpus","workload","qps","split","warm","seqs","timeout"):
        if lock.get(key) != extension.get(key):
            raise ValueError(f"The extension changes a registered setting: {key}")
    superseded=extension["qualifies_in_place_of"]
    if sum(r["id"]==superseded for r in lock["starts"]) != 1:
        raise ValueError("Expected one superseded repeat")
    known={r["id"] for r in lock["starts"]}
    if any(r["id"] in known for r in extension["starts"]):
        raise ValueError("An extension must have new start IDs")
    original=[r | {"source_variant":r["id"]==superseded} for r in lock["starts"]]
    return lock | {"starts":[r for r in original if r["id"]!="long"]+
                             extension["starts"]+
                             [r for r in original if r["id"]=="long"]}


def by_start(online, lock):
    outcomes=[]
    summary={}
    keys=("gpus","offered","arrival_schedule_sha256","prompt_order_sha256")
    for repeat in lock["starts"]:
        arms={}
        for group in repeat["groups"]:
            run=f'{lock["id"]}_{repeat["id"]}_{group["id"]}'
            for layout in group["layouts"].split(","):
                matches=[r for r in online if r["run"]==run and r["layout"]==layout
                         and r["method"]==group["method"]]
                if len(matches)!=1:
                    continue
                arms[f'{group["id"]}:{layout}']=matches[0]
        extra = repeat["id"] == "long"
        if extra:
            found=[r for r in online if r["run"]==f'{lock["id"]}_long_ar_pd'
                   and r["method"]=="ar" and r["layout"]=="pd"]
            if len(found)==1:
                arms["ar:pd"]=found[0]
        signatures={tuple(r[k] for k in keys) for r in arms.values()}
        expected=sum(len(g["layouts"].split(",")) for g in repeat["groups"])+extra
        limits=(len(arms)==expected and len(signatures)==1 and all(
            r["gpus"]==lock["gpus"].replace(",",";") and int(r["offered"])==repeat["n"]
            and float(r["qps"])==lock["qps"] and r["workload"]==lock["workload"]
            and r["split"]==lock["split"] and int(r["arrival_seed"])==repeat["seed"]
            for r in arms.values()))
        clean={label:r for label,r in arms.items()
               if int(r["exact_ar"] or 0)==repeat["n"] and int(r["completed"])==repeat["n"]}
        baselines={label:r for label,r in clean.items() if label!="sd:dynamic"}
        strongest=max(baselines, key=lambda k:(float(baselines[k]["goodput"]),
                                              -float(baselines[k]["e2e_ms_p95"])),
                      default=None)
        selected=arms.get("sd:dynamic")
        scope=("SUSTAINED" if extra else "SOURCE_VARIANT" if repeat.get("source_variant")
               else "CONFIRMATORY")
        panel=dict(lock=lock["id"],start=repeat["id"],n=repeat["n"],seed=repeat["seed"],
                   scope=scope,expected_arms=expected,
                   observed_arms=len(arms),identical_comparison=limits,
                   correct_and_complete_arms=sorted(clean), strongest=strongest)
        if limits and selected and strongest:
            ref=baselines[strongest]
            panel["pipeline_slo_count"]=int(selected["slo_count"])
            panel["pipeline_complete"]=int(selected["completed"])
            panel["pipeline_exact_greedy"]=int(selected["exact_ar"] or 0)
            panel["strongest_slo_count"]=int(ref["slo_count"])
            panel["pipeline_goodput"]=float(selected["goodput"])
            panel["strongest_goodput"]=float(ref["goodput"])
            panel["metric_div_baseline"]={
                field:float(selected[field])/float(ref[field])
                for field in FIELDS if selected[field] and ref[field] and float(ref[field])>0
            }
        outcomes.append(panel)
        if not limits or scope!="CONFIRMATORY":
            continue
        for label,row in arms.items():
            summary.setdefault(label,[]).append(row)
    return outcomes, [
        dict(lock=lock["id"],arm=label,starts=len(rows),
             offered=sum(int(r["offered"]) for r in rows),
             completed=sum(int(r["completed"]) for r in rows),
             exact_greedy=sum(int(r["exact_ar"] or 0) for r in rows),
             slo_count=sum(int(r["slo_count"]) for r in rows),
             **{f"{field}_{s}":v for field in FIELDS if all(r[field] for r in rows)
                for s,v in stats([float(r[field]) for r in rows]).items() if s!="n"})
        for label,rows in sorted(summary.items())
    ]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online",type=Path,required=True)
    p.add_argument("--locks",type=Path,nargs="+",required=True)
    p.add_argument("--extensions",type=Path,nargs="+",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.online.open() as stream:
        online=list(csv.DictReader(stream))
    outcomes, summary=[], []
    locks=[json.loads(file.read_text()) for file in a.locks]
    for file in a.extensions:
        extension=json.loads(file.read_text())
        if sum(x["id"]==extension["id"] for x in locks)!=1:
            raise ValueError("Each extension must match one registered lock")
        locks=[add_extension(x,extension) if x["id"]==extension["id"] else x for x in locks]
    for lock in locks:
        o,s=by_start(online,lock)
        outcomes.extend(o)
        summary.extend(s)
    a.out.mkdir(exist_ok=True,parents=True)
    write_json(a.out/"matched_starts.json",outcomes)
    write_csv(a.out/"repeated_summary.csv",summary)


if __name__=="__main__":
    main()
