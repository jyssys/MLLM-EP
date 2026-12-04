"""Recompute physical-activity bounds without discarding graph replays."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3

from ..pd_tts_salience_workload_reduction import profile_b as profile
from ..pd_tts_salience_workload_reduction.quality import load_gzip
from ..pd_tts_salience_workload_reduction.serve import sha,write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-summary",type=Path,required=True)
    p.add_argument("--profile",type=Path,required=True)
    p.add_argument("--db",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    base=json.loads(a.raw_summary.read_text())
    lo,hi=base["roi"]
    span=hi-lo
    pid_role={int(k):v for k,v in base["gpu_process_role"].items()}
    conn=sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True)
    gpid_pid=dict(conn.execute("SELECT globalPid,pid FROM PROCESSES"))
    tables={x[0] for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def events(kind,role):
        tab=f"CUPTI_ACTIVITY_KIND_{kind}"
        if tab not in tables:
            return []
        return [(l,r) for l,r,g in conn.execute(
            "SELECT start,end,globalPid FROM "+tab+" WHERE end>? AND start<?",(lo,hi)
        ) if pid_role.get(gpid_pid.get(g))==role]

    coverage={}
    series={}
    for role in ("p","d"):
        kernels=events("KERNEL",role)
        graphs=events("GRAPH_TRACE",role)
        copies=events("MEMCPY",role)+events("MEMSET",role)
        only=profile.union(kernels,lo,hi)
        upper=profile.union(kernels+graphs,lo,hi)
        active=profile.union(upper+copies,lo,hi)
        coverage[role]=dict(standalone_kernel_lower=profile.length(only)/span,
                            kernel_plus_graph_enclosure_upper=profile.length(upper)/span,
                            device_enclosure_with_copies=profile.length(active)/span,
                            kernel_count=len(kernels),graph_count=len(graphs),
                            copy_or_memset_count=len(copies))
        series.update({f"{role}_lower":only,f"{role}_upper":upper,f"{role}_all":active})

    request=load_gzip(a.profile)
    clock=lambda value:(value+base["wall_monotonic_offset_s"])*1e9-base["capture_epoch_ns"]
    submitted=[]
    for row in request["rows"]:
        for lane in row["lanes"]:
            when=lane["phase"].get("d_submit")
            if when is not None:
                submitted.append((clock(when),clock(row["done"])))
    d_host=profile.union(submitted,lo,hi)
    d_quiet=list(profile.complement(profile.union(series["d_all"]+d_host,lo,hi),lo,hi))
    d_hardware_idle=list(profile.complement(series["d_all"],lo,hi))
    common=profile.length(profile.overlap(series["p_lower"],d_quiet))
    table=dict(scope="GRAPH_ENCLOSURE_BOUNDS",
               observer_eligible=base["eligible"],observer=base["observer"],
               duration_ms=span/1e6,device=coverage,d_observed_no_inflight=profile.gaps(d_quiet),
               d_unoccupied_enclosure=profile.gaps(d_hardware_idle),
               p_kernel_overlapping_observed_d_quiet=common/profile.length(series["p_lower"]),
               source=sha(a.raw_summary),db=sha(a.db),
               limitation="Graph ranges include gaps within graphs. Bounds are not decode deadlines. "
                          "Only clean observer-qualified runs can support a device-activity claim.")
    write(a.out,table)
    with a.out.with_suffix(".csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(("state","start_ms","end_ms"))
        for k,ranges in {**series,"d_quiet":d_quiet,"d_submitted":d_host}.items():
            w.writerows((k,(l-lo)/1e6,(r-lo)/1e6) for l,r in ranges)


if __name__=="__main__":
    main()
