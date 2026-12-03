"""Measure same-capture kernel activity. Keep observed slack separate from safe admission."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
from statistics import mean,median
import time

from .quality import load_gzip
from .serve import sha
from ..pd_prefill_acceleration_composability.benchmark import percentile


def union(ranges,lo,hi):
    merged=[]
    for a,b in sorted((max(a,lo),min(b,hi)) for a,b in ranges if a<hi and b>lo):
        if b<=a:
            continue
        if merged and a<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:
            merged.append((a,b))
    return merged


def complement(ranges,lo,hi):
    prev=lo
    for a,b in ranges:
        if a>prev:
            yield (prev,a)
        prev=b
    if hi>prev:
        yield prev,hi


def overlap(x,y):
    i=j=0
    while i<len(x) and j<len(y):
        a,b=x[i]
        c,d=y[j]
        if min(b,d)>max(a,c):
            yield (max(a,c),min(b,d))
        if b<=d:
            i+=1
        else:
            j+=1


def length(seq):
    return sum(b-a for a,b in seq)


def gaps(ranges):
    ms=[(b-a)/1e6 for a,b in ranges]
    return dict(count=len(ms),mean=mean(ms) if ms else None,p50=percentile(ms,.5),p05=percentile(ms,.05),
                p95=percentile(ms,.95),p99=percentile(ms,.99),max=max(ms,default=None),
                window_count_ge={str(x):sum(y>=x for y in ms) for x in (1,5,10,20,50,100,250,350)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",type=Path,required=True)
    p.add_argument("--profile",type=Path,required=True)
    p.add_argument("--clean",type=Path,nargs=2,required=True)
    p.add_argument("--ready",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--role",choices=("p","d","both"),default="both")
    a=p.parse_args()
    profile=load_gzip(a.profile)
    clean=[load_gzip(x) for x in a.clean]
    if any(prof["manifest_sha256"]!=profile["manifest_sha256"] or prof["summary"]["failed"]
           for prof in [profile,*clean]):
        raise ValueError("Clean/Profile/Clean inputs differ or failed")
    ready=json.loads(a.ready.read_text())
    pid_to_role={}
    devices={uid:lane["role"] for lane in ready["lanes"] for uid in lane["uuids"]}
    for rec in ready["gpu_processes"]:
        pid_to_role[int(rec["pid"])]=devices[rec["uuid"]]
    connection=sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True)
    epoch=connection.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    offset=time.time()-time.monotonic()
    def clock(t):
        return (t+offset)*1e9-epoch
    lo,hi=clock(profile["zero"]),clock(max(r["done"] for r in profile["rows"]))
    if lo<0 or hi<=lo:
        raise ValueError("Capture does not cover the measured host interval")
    mapping=dict(connection.execute("SELECT globalPid,pid FROM PROCESSES"))
    def ranges(table,role):
        q="SELECT start,end,globalPid FROM "+table+" WHERE end>? AND start<?"
        return [(l,r) for l,r,pid in connection.execute(q,(lo,hi))
                if pid_to_role.get(mapping.get(pid))==role]
    roles=("p","d") if a.role=="both" else (a.role,)
    kernels={role:union(ranges("CUPTI_ACTIVITY_KIND_KERNEL",role),lo,hi) for role in roles}
    if not all(kernels.values()):
        raise ValueError("No in-scope CUDA kernel records for one engine")
    d_transfer=(ranges("CUPTI_ACTIVITY_KIND_MEMCPY","d")+ranges("CUPTI_ACTIVITY_KIND_MEMSET","d")
                if "d" in roles else [])
    d_active=union(kernels.get("d",[])+d_transfer,lo,hi)
    admission=[]
    for row in profile["rows"]:
        for lane in row["lanes"]:
            phase=lane["phase"]
            if "d_submit" in phase:
                admission.append((clock(phase["d_submit"]),clock(row["done"])))
    d_host=union(admission,lo,hi)
    k_gaps=list(complement(kernels["d"],lo,hi)) if "d" in roles else []
    inactive=list(complement(d_active,lo,hi)) if "d" in roles else []
    quiet=list(complement(union(d_active+d_host,lo,hi),lo,hi)) if "d" in roles else []
    span=hi-lo
    guard={}
    for metric,key in (("ttft_ms","p95"),("tpot_ms","p95"),("tbt_ms","p99")):
        nominal=mean(c["summary"][metric][key] for c in clean)
        observed=profile["summary"][metric][key]
        guard[f"{metric}_{key}"]=dict(clean_mean=nominal,profile=observed,change=observed/nominal-1)
    eligible=all(abs(v["change"])<=.05 for v in guard.values())
    result=dict(label="MEASURED_OFFLINE" if eligible else "DIAGNOSTIC",observed_roles=roles,
                gpu_process_role=pid_to_role,
                capture_epoch_ns=epoch, wall_monotonic_offset_s=offset, roi=[lo,hi],
                observer=guard, eligible=eligible, profile_sha256=sha(a.profile),
                capture_db_sha256=sha(a.db), ready_sha256=sha(a.ready),
                roi_duration_ms=span/1e6,
                p_kernel_busy=length(kernels["p"])/span if "p" in roles else None,
                d_kernel_busy=length(kernels["d"])/span if "d" in roles else None,
                d_copy_memset_union_ms=length(union(d_transfer,lo,hi))/1e6 if "d" in roles else None,
                d_submitted_enclosure_fraction=length(d_host)/span,
                d_kernel_gaps=gaps(k_gaps) if "d" in roles else None,
                d_gpu_gaps=gaps(inactive) if "d" in roles else None,
                d_no_inflight_and_gpu_idle=gaps(quiet) if "d" in roles else None,
                p_kernel_with_d_quiet_frac=(length(overlap(kernels["p"],quiet))/length(kernels["p"])
                                            if a.role=="both" else None),
                num_client_requests=len(profile["rows"]),
                limitation="Past observed quiet windows and kernel gaps are not future-safe insertion budgets. "
                           "CUDA trace cannot locate external KV waits by itself. Client wall/monotonic alignment "
                           "assumes no step during the trace. Filter all CPU and GPU data to this declared ROI.")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+"\n")
    with a.out.with_name(a.out.stem+"_intervals.csv").open("w") as f:
        csvout=csv.writer(f)
        csvout.writerow(["state","start_ms","end_ms"])
        for key,ranges in (("P_KERNEL",kernels.get("p",[])),("D_KERNEL",kernels.get("d",[])),
                           ("D_GPU_IDLE",inactive),("D_QUIET",quiet),("D_CLIENT_ENCLOSURE",d_host)):
            csvout.writerows((key,(l-lo)/1e6,(r-lo)/1e6) for l,r in ranges)
    print(result,flush=True)


if __name__=="__main__":
    main()
