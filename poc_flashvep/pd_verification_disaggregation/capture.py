"""Qualify native role kernel traces with clean/profile/clean runs."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path
import sqlite3
from statistics import mean
import subprocess
import sys
from time import sleep, time, monotonic
from urllib.request import Request, urlopen

from ..pd_tts_salience_workload_reduction.profile_b import union, length
from ..pd_tts_salience_workload_reduction.serve import sha, write


def jgz(p):
    with gzip.open(p,"rt") as stream:
        return json.load(stream)


def rollup(db,root,role,offset):
    clean=[jgz(root/f"{k}.json.gz") for k in ("clean1","clean2")]
    prof=jgz(root/"profile.json.gz")
    ready=json.loads((root/"server/ready.json").read_text())
    worker=next(lane for lane in ready["lanes"] if lane["role"]==role)
    # This driver only profiles one worker per capture. The process fingerprint
    # records the PID of the CUDA owner, not the parent HTTP server.
    roles_on_gpu=[lane for lane in ready["lanes"] if lane["gpu"]==worker["gpu"]]
    if len(roles_on_gpu)!=1:
        raise ValueError("Choose a role on a separate GPU for this attribution.")
    pids={entry["pid"] for entry in ready["active_gpu_processes"] if entry["uuid"] in worker["uuids"]}
    if len(pids)!=1:
        raise ValueError("Expected one CUDA owner on the profiled GPU.")
    con=sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)
    epoch=con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    wall=lambda t: int((t+offset)*1e9)-epoch
    lo,hi=wall(prof["zero"]),wall(max(r["done"] for r in prof["rows"]))
    if lo<0 or hi<=lo:
        raise ValueError("Measurement is outside the capture clock window.")
    by_process=dict(con.execute("SELECT globalPid,pid FROM PROCESSES"))
    events=[(a,b) for a,b,p in con.execute(
        "SELECT start,end,globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end>? AND start<?",(lo,hi))
        if by_process.get(p) in pids]
    if not events:
        raise ValueError("No kernel in the declared measurement window.")
    active=union(events,lo,hi)
    criteria=[("ttft_ms","p95"),("tpot_ms","p95"),("tbt_ms","p99"),("time_to_vote_ms","p95")]
    obs={}
    for metric,tail in criteria:
        x=mean(row["summary"][metric][tail] for row in clean)
        y=prof["summary"][metric][tail]
        obs[f"{metric}.{tail}"]=dict(clean_mean=x,profile=y,observer_delta=y/x-1)
    qualify=(all(abs(x["observer_delta"])<=.05 for x in obs.values()) and
             not any(r["summary"]["failed"] for r in [*clean,prof]))
    with (root/"gpu_intervals.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(["role","start_ms","end_ms"])
        w.writerows((role,(a-lo)/1e6,(b-lo)/1e6) for a,b in active)
    write(root/"profiler_summary.json",dict(
        evidence="MEASURED_ONLINE_TRACE" if qualify else "DIAGNOSTIC",
        role=role,roi_ms=(hi-lo)/1e6,epoch_ns=epoch,wall_to_monotonic_offset_s=offset,
        kernel_records=len(events),kernel_busy=length(active)/(hi-lo),observer_check=obs,
        trace_sqlite_sha256=sha(db),offset_uncertainty_note="Wall and monotonic sampled before profiling.",
        limitation="Separate role captures are not synchronized across independent runs."))


def main():
    p=ArgumentParser(description=__doc__)
    for key in ("root","model","prm","manifest"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--layout",default="p,d,v")
    p.add_argument("--role",choices=("p","d","v","agg"),required=True)
    p.add_argument("--qps",type=float,default=1.4)
    p.add_argument("--count",type=int,default=32)
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=False)
    server=a.root/"server"
    ready=server/"ready.json"
    args=[sys.executable,"-B","-m",__package__+".launch",
          "--out",str(server),"--gpus",a.gpus,"--layout",a.layout,
          "--port",str(a.port),"--profile-role",a.role,"--gen-batch","2048",
          "--model",str(a.model),"--prm",str(a.prm)]
    with (a.root/"controller.log").open("xb") as log:
        child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=monotonic()+450
            while not ready.is_file():
                if child.poll() is not None or monotonic()>=deadline:
                    raise RuntimeError("Profile workers did not start.")
                sleep(.5)
            r=json.loads(ready.read_text())
            worker,=([lane for lane in r["lanes"] if lane["role"]==a.role])
            def rpc(name):
                with urlopen(Request(worker["url"]+"/"+name,data=b"",method="POST"),timeout=40):
                    return time()-monotonic()
            for name in ("clean1","profile","clean2"):
                cmd=[sys.executable,"-B","-m",__package__+".run","--ready",str(ready),
                     "--manifest",str(a.manifest),"--model",str(a.model),"--prm",str(a.prm),
                     "--out",str(a.root/f"{name}.json.gz"),"--count",str(a.count),
                     "--qps",str(a.qps),"--warm","0"]
                with (a.root/f"{name}.log").open("xb") as out:
                    if name=="profile":
                        offset=rpc("start_profile")
                    try:
                        subprocess.run(cmd,check=True,stdout=out,stderr=subprocess.STDOUT)
                    finally:
                        if name=="profile":
                            rpc("stop_profile")
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=55)
    rep,=server.glob(f"*_{a.role}.nsys-rep")
    db=a.root/"capture.sqlite"
    subprocess.run(["nsys","export","--type","sqlite","--output",str(db),str(rep)],check=True)
    rollup(db,a.root,a.role,offset)


if __name__=="__main__":
    main()
