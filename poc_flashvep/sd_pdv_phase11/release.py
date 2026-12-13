"""Inventory the completed Phase XI campaign and make an aggregate-only release."""

import argparse
import csv
from pathlib import Path
from shutil import copy2

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase10.release import collect as collect_previous


PUBLIC=("qps_overhead_sweep.csv","capture_coverage.csv","qps_cycle_decomposition.csv",
        "main_qps_sweep.csv","sustainable_capacity.csv","heldout_online_serving.csv",
        "oracle_results.csv","slo_sensitivity.csv",
        "heterogeneous_headroom.csv","method_ablation.csv","history_comparison.csv",
        "historical_capacity_model.csv","homogeneous_baseline_results.csv",
        "heterogeneous_aggregate_results.csv","external_baseline_registry.json",
        "external_baseline_reproduction.csv","external_baseline_online_results.csv",
        "tp_baseline_results.csv","gpu_reservations.csv","gpu_hours.json",
        "campaign_receipt.json","preservation_receipt.json","burner_final.json")


def add_inventory(raw,out):
    extra=[]
    wanted=("inputs","accounted","fit*","sealed*","*registry*","*correctness*","motivation*",
            "serving*","external*","figures*")
    for pattern in wanted:
        for item in sorted(raw.glob(pattern)):
            if item.is_dir():
                extra.extend(f for f in item.rglob("*") if f.is_file())
            elif item.is_file():
                extra.append(item)
    extra=sorted(set(extra))
    with (out/"phase11_raw_supplement.tsv").open("x",encoding="utf-8") as dest:
        stream=csv.writer(dest,delimiter="\t")
        stream.writerow(("path","bytes","sha256"))
        stream.writerows((str(p.relative_to(raw)),p.stat().st_size,digest(p)) for p in extra)
    return len(extra)


def publish(public, roots, figures):
    public.mkdir()
    by_name={}
    for root in roots:
        for f in sorted(root.iterdir()):
            if f.name in PUBLIC and f.is_file():
                if f.name in by_name:
                    raise ValueError(f"Do not publish two versions of {f.name}")
                by_name[f.name]=f
    for name,source in by_name.items():
        copy2(source,public/name)
    dest=public/"figures"
    dest.mkdir()
    for f in sorted(figures.iterdir()):
        if f.suffix in {".png",".pdf",".txt"}:
            copy2(f,dest/f.name)
    entries=[f for f in sorted(public.rglob("*")) if f.is_file()]
    write(public/"artifact_inventory.json",dict(
        source_roots=list(map(str,roots)),
        files={str(f.relative_to(public)):digest(f) for f in entries},
        note="Aggregate counts and evidence only. Prompt text, full token arrays and upstream code remain private."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--public",type=Path,required=True)
    p.add_argument("--figures",type=Path,required=True)
    p.add_argument("--source",type=Path,action="append",required=True)
    a=p.parse_args()
    collect_previous(a.raw,a.audit)
    burner=read(a.raw/"burner_final.json")
    if (set(burner["gpu_ids"])!=set(range(8)) or
            any(burner["fresh_token_progress"].get(str(g),{}).get("generated_tokens",0)<=0
                for g in range(8))):
        raise ValueError("All eight approved burners need fresh token evidence.")
    copy2(a.raw/"burner_final.json",a.audit/"burner_final.json")
    additional=add_inventory(a.raw,a.audit)
    q=read(a.audit/"gpu_hours.json")
    protection=read(a.audit/"preservation_receipt.json")
    summary=read(a.audit/"campaign_receipt.json")
    if (not protection["passed"] or q["active_reservation_overlaps"] or q["reservation"]>80.
            or summary["leases_completed"]!=summary["leases_total"]):
        raise ValueError("The campaign did not pass the resource and preservation checks.")
    publish(a.public,[a.audit,*a.source],a.figures)
    print("Supplemental source checksums",additional,flush=True)


if __name__=="__main__":
    main()
