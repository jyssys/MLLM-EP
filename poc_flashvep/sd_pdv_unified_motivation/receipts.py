"""Create transportable input and checksum receipts without changing prior runs."""

import argparse
import csv
from hashlib import file_digest
from pathlib import Path
from shutil import copy2
import subprocess
from time import time

from ..sd_pdv_phase7.common import read, write
from .assemble import OLD
from .campaign import RAW


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def record(path,root):
    return dict(path=str(path.relative_to(root)),size_bytes=path.stat().st_size,sha256=digest(path))


def inputs(raw):
    source=read(raw/"sweep_lock.json")
    directory=raw/"portable_inputs"
    directory.mkdir(exist_ok=True)
    saved={}
    for name,case in source["cases"].items():
        f=Path(case["bank"])
        if digest(f)!=case["sha256"]:
            raise ValueError(f"Frozen bank changed: {name}")
        out=directory/f.name
        if not out.exists():
            copy2(f,out)
        if digest(out)!=case["sha256"]:
            raise ValueError(f"Portable bank does not match: {name}")
        saved[name]=record(out,raw)
    old=raw/"legacy_ar"/"runs"
    for folder in (OLD/"runs").glob("ar_reference*"):
        for f in (folder/"invocation.json",*folder.glob("*/0*_0.json"),*folder.glob("*/plan.json")):
            if not f.is_file():
                continue
            dst=old/f.relative_to(OLD/"runs")
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():
                copy2(f,dst)
    write(raw/"portable_inputs_manifest.json",saved)


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def gates(raw,out):
    selected=read(out/"selection.json")
    main=selected["selected"].get("primary",{})
    arms=selected["primary"]
    scope_rows=csv_rows(out/"six_factor_sweep.csv")
    def in_panel(row, axis):
        # The K15 control is the identical 8K/512, 0.60 req/s cell used by Figure 5.
        return row["method"]=="dflash" and (row["axis"]==axis or
                                           (axis=="k" and row["case"]=="qps60"))
    panels={axis:dict(observed=sum(r.get("expanded_ms") not in ("",None)
                                   for r in scope_rows if in_panel(r,axis)),
                      qualified=sum(r["status"]=="MEASURED_QUALIFIED"
                                    for r in scope_rows if in_panel(r,axis)))
            for axis in ("input","output","qps","acceptance","k","round")}
    compare=main.get("status")=="MEASURED_QUALIFIED" and len(arms)==3
    physical=compare and all(a["counts"]["physical_experienced"] is not None for a in arms.values())
    fit_rows=csv_rows(out/"communication_model_summary.csv")
    fits=any(r.get("case")=="primary" and r.get("arm")=="a" and r.get("model_status")=="CALCULATED"
             for r in fit_rows)
    n_figs=sum((out/"figures"/f).is_file() for f in
        ("01_input_length_overhead.pdf","02_output_length_overhead.pdf","03_qps_overhead.pdf",
         "04_acceptance_rate_overhead.pdf","05_speculation_length_overhead.pdf","06_round_count_overhead.pdf",
         "07_expanded_overhead_breakdown.pdf","08_communication_volume.pdf","09_communication_count.pdf"))
    needed={"input":15,"output":15,"qps":9,"k":6,"acceptance":3,"round":3}
    complete=(compare and physical and fits and n_figs==9 and
              all(panels[a]["qualified"]>=n for a,n in needed.items()) and
              (out/"figures"/"13_measured_gpu_timeline.pdf").is_file())
    run_start=read(raw/"campaign_start.json")
    sub=[]
    if not physical:
        sub.append("HOLD_PHYSICAL_ACCOUNTING")
    if not compare and (not main.get("run_correctness") or
                        not all(r["passed"] for r in main["run_correctness"].values())):
        sub.append("HOLD_EMBEDDING_OFF_CORRECTNESS")
    if not main.get("physical_gate",False) or any(r["status"]=="DIAGNOSTIC_PROFILE" for r in scope_rows):
        sub.append("HOLD_PROFILING_QUALIFICATION")
    write(out/"gate_decision.json",dict(verdict="COMPLETE_UNIFIED_MOTIVATION" if complete else
        "PARTIAL_MOTIVATION_EVIDENCE",subverdicts=sub,three_arm_primary_qualified=compare,
        physical_copy_gate=physical,physical_count_arms=[a for a,row in arms.items()
            if row["counts"]["physical_experienced"] is not None],
        nixl_matched_startup_model_available=fits,required_figures=n_figs,
        panels=panels,primary=main,eagle_off="HOLD_RUNTIME",start_epoch=run_start["start_epoch"],
        assembled_elapsed_seconds=time()-run_start["start_epoch"],cutoff_epoch=run_start["cutoff_epoch"],
        planned_total_gpu_hours=run_start["total_GPU_bound_hours"]))


def manifest(raw,out,archive):
    printed=read(out/"selection.json")
    paths=[p for p in out.rglob("*") if p.is_file() and p.name!="artifact_manifest.json"
           and "__pycache__" not in p.parts]
    chosen={v for case in printed["selected"].values() for v in case["scopes"].values()}
    raw_meta=[]
    for s in sorted(chosen):
        for path in (raw/"runs"/s).rglob("*"):
            if path.is_file() and (path.name in ("plan.json","embedding_runtime.json",
                    "unified_invocation.json","phase6_observer.json","phase13_launch.json",
                    "cleanup.json","nsight_normalization.json","unified_packets.jsonl") or
                    path.suffixes[-2:]==[".ranges",".json"] or
                    path.match("events-*.jsonl") or (path.name.startswith("gpu") and path.suffix==".csv")):
                raw_meta.append(record(path,raw))
    check_tar=record(archive,archive.parent) if archive and archive.is_file() else None
    write(out/"artifact_manifest.json",dict(format_version=1,source_root=str(raw),
        artifacts=[record(p,out) for p in sorted(paths)],selected_raw_metadata=raw_meta,
        raw_archive=check_tar,physical_records_location="runs/<scope>/<layout>/gpu*.csv and events-*.jsonl",
        frozen_input_lock=record(raw/"sweep_lock.json",raw),publication_scope=(
        "Tables, plots and selected timestamp-only excerpts. The full trace archive is not committed.")))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("inputs","hardware","gates","manifest"))
    p.add_argument("--raw",type=Path,default=RAW)
    p.add_argument("--out",type=Path)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    if a.action=="inputs":
        inputs(a.raw)
    elif a.action=="hardware":
        data={}
        for key,args in dict(topology=["topo","-m"], gpu_table=[
                "--query-gpu=index,name,memory.total,driver_version","--format=csv,noheader"]).items():
            data[key]=subprocess.check_output(["nvidia-smi",*args],text=True)
        write(a.raw/"hardware.json",data)
    elif not a.out:
        p.error("--out is required")
    elif a.action=="gates":
        gates(a.raw,a.out)
    else:
        manifest(a.raw,a.out,a.archive)


if __name__=="__main__":
    main()
