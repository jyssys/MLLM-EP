"""Prepare compact Phase VI evidence without copying model inputs or server keys."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import copy2

from .account import read
from .evidence import csv_out, dump


def copy_if(source,out):
    if source.is_file():
        destination=out/source.name
        if destination.exists():
            raise FileExistsError(destination)
        copy2(source,destination)


def device_rows(records):
    for row in records:
        gate=row["full_gate"]
        for uuid,dev in row["devices"].items():
            yield dict(source=row["source"],scope=row["evidence"],layout=row["layout"],
                       method=row["method"],k=row["k"],workload=row["workload"],qps=row["qps"],
                       gpu=row["device_ids"].get(uuid),uuid=uuid,
                       role="Draft" if uuid in row["draft_device_ids"] else "Target",
                       kernel_active_fraction=dev["active_fraction"],
                       capture_seconds=row["window_ns"]/1e9,
                       capture_inside_arrivals_fraction=row.get("capture_inside_arrivals_fraction"),
                       window_emitted_tokens=row["window_committed_tokens"],
                       window_completed=row["window_completed"],
                       unclassified_fraction=row["unknown_stage_fraction"],
                       observer_delta_max=max(map(abs,gate.get("observer_delta",{}).values()),default=None),
                       clean_drift_max=max(gate.get("clean_delta",{}).values(),default=None),
                       mixed_pv_ranges=dev.get("pv_mixed_batch_ranges"),
                       mixed_pv_kernel_ns=dev.get("pv_mixed_batch_kernel_ns"),
                       **{stage+"_gpu_ns":value for stage,value in dev["stage_ns"].items()})


def paired_rows(cases):
    for r in cases:
        result={k:r.get(k) for k in ("case","method","k","workload","qps","observation",
                     "paired","stream_matched","identical_outputs","strict_cycles_larger",
                     "pd_slo_but_not_pv","pd_source","pv_source")}
        for k,v in r.items():
            if isinstance(v,dict) and all(name in v for name in ("p50","p95","p99")):
                result.update({k+"_"+p:v[p] for p in ("p50","p95","p99")})
        if r["paired_ratio_median_ci95"]:
            result["paired_ratio_ci_low"],result["paired_ratio_ci_high"]=r["paired_ratio_median_ci95"]
        if "observed_paired_accounting" in r:
            result["descriptive_ratio_of_signed_sums"]=r["observed_paired_accounting"]["ratio_of_signed_sums"]
        yield result


def stage_demand_rows(records):
    for row in records:
        tokens=row["window_committed_tokens"]
        request_count=row["window_completed"]
        stages={key:sum(d["stage_ns"].get(key,0) for d in row["devices"].values()) for key in ("P","D","V")}
        stages["other"]=sum(d["kernel_active_ns"] for d in row["devices"].values())-sum(stages.values())
        for stage,ns in stages.items():
            yield dict(source=row["source"],evidence=row["evidence"],layout=row["layout"],
                       method=row["method"],k=row["k"],workload=row["workload"],qps=row["qps"],
                       physical_gpus=len(row["device_ids"]),stage=stage,
                       window_s=row["window_ns"]/1e9,gpu_kernel_s=ns/1e9,
                       tokens_in_window=tokens,requests_completed_in_window=request_count,
                       gpu_ms_per_emitted_token=ns/1e6/tokens if tokens else None,
                       gpu_ms_per_window_completion=ns/1e6/request_count if request_count else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review",type=Path,required=True)
    p.add_argument("--tables",type=Path,required=True)
    p.add_argument("--inventory",type=Path,required=True)
    p.add_argument("--figures",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--metadata",type=Path,action="append",default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True)
    records=[]
    for f in sorted(a.review.glob("*_device.json")):
        raw=read(f)
        # The checked receipts and full capture remain in the raw archive.
        # Preserve the actual excerpt plus the per-device, queue and copy summaries.
        marked=Counter(x["label"] for x in raw["copies"] if x["kind"]=="DIRECTIONAL_COPY_MARK")
        compact={k:v for k,v in raw.items() if k not in {"copies","requests_fully_inside"}}
        compact.update(full_request_capture_count=len(raw["requests_fully_inside"]),
                       marked_copy_counts=dict(marked),physical_analysis_receipt=str(f))
        records.append(compact)
    pairs=read(a.review/"paired_comparisons.json")
    dump(a.out/"physical_profiles.json",records)
    csv_out(a.out/"physical_devices.csv",list(device_rows(records)))
    csv_out(a.out/"physical_stage_demand.csv",list(stage_demand_rows(records)))
    csv_out(a.out/"communication_summary.csv",list(paired_rows(pairs)))
    for name in ("paired_comparisons.json","paired_requests.csv","correctness.json",
                 "analysis_failures.json","latency_components.csv"):
        copy_if(a.review/name,a.out)
    for name in ("serving.csv","queue.csv","shared_draft_batches.csv","slo_sensitivity.csv","region_cells.json",
                 "failed_receipts.json","run_provenance.json"):
        copy_if(a.tables/name,a.out)
    for name in ("gpu_reservations.csv","executed_invocations.jsonl","registered_plans.json",
                 "campaign_counts.json","raw_receipts_sha256.tsv"):
        copy_if(a.inventory/name,a.out)
    fdir=a.out/"figures"
    fdir.mkdir()
    for f in sorted(a.figures.iterdir()):
        if f.suffix in {".png",".pdf",".txt",".html"}:
            copy_if(f,fdir)
    for f in a.metadata:
        copy_if(f,a.out)
    dump(a.out/"evidence_counts.json",dict(
         physical=Counter(p["evidence"] for p in records),
         communication=Counter(c["observation"] for c in pairs),
         physical_devices=sum(len(p["devices"]) for p in records),
         correctness_items=len(read(a.review/"correctness.json"))))


if __name__=="__main__":
    main()
