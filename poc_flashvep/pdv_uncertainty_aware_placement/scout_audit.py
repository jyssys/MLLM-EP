"""Price true early Native scouts and compare them with disjoint full scouts."""

import argparse
import gzip
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save, sha
from .joint import (descriptor, early_forecast, estimate_components, read,
                    row_mean, scout_update, unique_valid)
from .trace_facts import COUNTS, request


def cases(path):
    receipt=json.loads((path/"case.json").read_text())
    common=receipt["ended"]-receipt["began"]-sum(x["ended"]-x["began"] for x in receipt["clients"])
    for x in receipt["clients"]:
        p=path/(x["name"]+".json.gz")
        if x["status"]!=0 or not p.is_file():
            continue
        with gzip.open(p,"rt") as f:
            rows=json.load(f)
        own=x["ended"]-x["began"]
        info=dict(name=x["name"],source=str(p),trace_sha256=sha(p),n=len(rows["rows"]),
                  warm_resident_wall_s=own,shared_cold_and_stop_s=common,
                  scope="MEASURED_NATIVE_SCOUT_RESERVATION")
        yield info,rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cold-full","cold-early","facts","bundle","joint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--pair",choices=("m1","m3"),required=True)
    p.add_argument("--gpus",type=int,default=2)
    a=p.parse_args()
    matching=[r for r in read(a.facts) if r["meta"]["pair"]==a.pair and r["meta"]["dataset"]=="pdvu_omni_dev" and
              r["meta"]["algorithm"]=="beam" and r["meta"]["width"]==4 and r["meta"]["verify_every"]==1]
    if len(matching)!=1:
        p.error("Declare one raw, unique Omni development target trace.")
    target=matching[0]
    w=descriptor(target["meta"])
    model=json.loads(a.joint.read_text())["joint_model"]
    book=json.loads(a.bundle.read_text())["cost"]["demand"]
    predicted=estimate_components(model,book,w)
    target_rows=unique_valid(target["requests"])
    target_hashes={row["prompt_hash"] for row in target["requests"]}
    truth=row_mean(target_rows)
    out=[]
    for folder in (a.cold_full,a.cold_early):
        for billed,data in cases(folder):
            settings=data["settings"]
            if (Path(settings["manifest"]).stem!="pdvu_omni_scout" or
                    settings["algorithm"]!="beam" or settings["width"]!=4 or settings["verify_every"]!=1):
                continue
            if target_hashes&{row["prompt_sha256"] for row in data["rows"]}:
                raise ValueError("This scout shares prompts with the independent target.")
            early=settings.get("scout_rounds")
            caught=[request(r,data["zero"],expect_v=True) for r in data["rows"]
                    if r["status"]=="SCOUT_CENSORED" or (r["status"]=="OK" and r["verified"])]
            if not caught:
                continue
            if early:
                estimates=early_forecast(predicted["D4"],w,model,caught,rounds=early)
            else:
                estimates=scout_update(predicted["D4"],caught)
            out.append(dict(**billed,scout_round_limit=early,valid_or_censored=len(caught),gpus=a.gpus,
                checked_receipt=data.get("scout_receipt"),cold_equivalent_gpu_s=a.gpus*(
                    billed["shared_cold_and_stop_s"]+billed["warm_resident_wall_s"]),
                warm_resident_gpu_s=a.gpus*billed["warm_resident_wall_s"],
                predicted={k:estimates[k] for k in COUNTS},
                signed_relative_error={k:estimates[k]/truth[k]-1 for k in COUNTS if truth[k]>0}))
    save(a.out,dict(scope="NATIVE_SCOUT_PLUS_DEVELOPMENT_PREDICTION",held_apart_from_scouter=target["meta"]["path"],
        target_sha256=target["meta"]["sha256"],target_valid_n=len(target_rows),pinned_truth={k:truth[k] for k in COUNTS},
        no_scout={label:{k:vals[k] for k in COUNTS} for label,vals in predicted.items()},scout_cost_outcome=out,
        caveat="Native reservation includes this arm's warm-up and execution. The separate cold equivalent "
               "adds setup and cleanup shared by the suite. Neither is device kernel active time."))


if __name__=="__main__":
    main()
