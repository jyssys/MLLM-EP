"""Inventory the completed Phase XI campaign and make an aggregate-only release."""

import argparse
import csv
from pathlib import Path
from shutil import copy2

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase10.release import collect as collect_previous


PUBLIC=("qps_overhead_sweep.csv","capture_coverage.csv","qps_cycle_decomposition.csv",
        "independent_components.csv",
        "main_qps_sweep.csv","sustainable_capacity.csv","heldout_online_serving.csv",
        "oracle_results.csv","slo_sensitivity.csv",
        "heterogeneous_headroom.csv","method_ablation.csv","development_policy_comparison.csv",
        "history_comparison.csv",
        "class_worker_results.csv","class_k_comparison.csv","startup_cost.csv",
        "legacy_homogeneous_controls.csv",
        "historical_capacity_model.csv","homogeneous_baseline_results.csv",
        "heterogeneous_aggregate_results.csv","external_baseline_registry.json",
        "baseline_comparison_matrix.csv",
        "external_baseline_reproduction.csv","external_baseline_online_results.csv",
        "tp_baseline_results.csv","gpu_reservations.csv","gpu_hours.json",
        "campaign_receipt.json","preservation_receipt.json","burner_final.json",
        "phase11_selection_lock_index.json","runtime_environment.json")


def assemble(raw, destination, roots, figures):
    destination.mkdir()
    manifest={}
    names=set()
    for root in roots:
        for file in sorted(root.iterdir()):
            if not file.is_file() or file.name=="selection_lock.json":
                continue
            if file.name in names:
                raise ValueError(f"Two release inputs use the name {file.name}")
            names.add(file.name)
            copy2(file,destination/file.name)
            manifest[file.name]=dict(path=str(file),sha256=digest(file),bytes=file.stat().st_size)
    gate=[]
    early=raw/"early_registry_actual_k.json"
    if early.is_file():
        gate.extend(r|dict(registry=str(early),registry_sha256=digest(early)) for r in read(early))
    for f in sorted((raw/"decision_receipts").glob("*/worker_configuration_registry.json")):
        gate.extend(r|dict(registry=str(f),registry_sha256=digest(f)) for r in read(f))
    write(destination/"worker_configuration_registry.json",gate)
    write(destination/"correctness_receipts.json",gate)
    write(destination/"heterogeneous_correctness_receipts.json",
          [g for g in gate if len(set(g.get("worker_ks",[])))>1])
    write(destination/"tp_correctness_receipts.json",
          [g for g in gate if "_tp" in g.get("layout","")])
    q=destination/"qps_qualification_receipts.json"
    write(destination/"qualification_receipts.json",dict(
        physical_source=str(q),physical_sha256=digest(q) if q.is_file() else None,
        serving_source="serving_receipt.json",scope="Physical observer and clean serving are separate."))
    sealed=destination/"phase11_selection_lock_index.json"
    if sealed.is_file():
        copy2(sealed,destination/"selection_lock.json")
    graphics=destination/"figures"
    graphics.mkdir()
    for file in sorted(figures.iterdir()):
        if file.is_file():
            copy2(file,graphics/file.name)
            manifest["figures/"+file.name]=dict(path=str(file),sha256=digest(file),bytes=file.stat().st_size)
    write(destination/"release_sources.json",manifest)


def add_inventory(raw,out):
    extra=[]
    wanted=("inputs","accounted","fit*","sealed*","*registry*","*correctness*","motivation*",
            "serving*","external*","figures*","controllers","decision_receipts")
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
        if f.suffix in {".png",".pdf",".txt"} or f.name=="multifactor_reference_sources.json":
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
    p.add_argument("--artifacts",type=Path)
    p.add_argument("--source",type=Path,action="append",required=True)
    a=p.parse_args()
    collect_previous(a.raw,a.audit)
    burner=read(a.raw/"burner_final.json")
    if (set(burner["gpu_ids"])!=set(range(8)) or
            any(burner["fresh_token_progress"].get(str(g),{}).get("generated_tokens",0)<=0
                for g in range(8))):
        raise ValueError("All eight approved burners need fresh token evidence.")
    copy2(a.raw/"burner_final.json",a.audit/"burner_final.json")
    copy2(a.raw/"runtime_environment.json",a.audit/"runtime_environment.json")
    locks={str(p):digest(p) for p in sorted(a.raw.glob("sealed_c_*/selection_lock.json"))}
    write(a.audit/"phase11_selection_lock_index.json",dict(locks=locks,
          scope="Only registered Phase XI serving plans. Dry-run input checks are excluded."))
    additional=add_inventory(a.raw,a.audit)
    q=read(a.audit/"gpu_hours.json")
    protection=read(a.audit/"preservation_receipt.json")
    summary=read(a.audit/"campaign_receipt.json")
    if (not protection["passed"] or q["active_reservation_overlaps"] or q["reservation"]>80.
            or summary["plan_drift"]
            or summary["leases_completed"]!=summary["leases_total"]):
        raise ValueError("The campaign did not pass the resource and preservation checks.")
    if a.artifacts:
        assemble(a.raw,a.artifacts,[a.audit,*a.source],a.figures)
    publish(a.public,[a.audit,*a.source],a.figures)
    print("Supplemental source checksums",additional,flush=True)


if __name__=="__main__":
    main()
