"""Qualify Nsight or NVML GPM capture in a Native Clean/Profile/Clean bracket."""

import argparse
from contextlib import nullcontext
import csv
import gzip
import json
import os
from pathlib import Path
import signal
import sqlite3
from statistics import mean
import subprocess
import sys
from time import monotonic, sleep, time, time_ns
from urllib.request import Request, urlopen
from uuid import uuid4

from ..pd_tts_salience_workload_reduction.profile_b import length, union
from ..pd_tts_salience_workload_reduction.serve import sha
from ..pdv_feedback_aware_placement import feedback_metrics, launch as native
from . import gpm_counters


def read(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def observer(clean, measured):
    specs=(("ttft_ms","p95"),("tpot_ms","p95"),("tbt_ms","p99"),("time_to_vote_ms","p95"))
    criteria={}
    for field,q in specs:
        left,right=(run["summary"][field][q] for run in clean)
        prof=measured["summary"][field][q]
        if any(x is None or x<=0 for x in (left,prof,right)):
            return False, criteria
        center=mean((left,right))
        criteria[f"{field}.{q}"]=dict(clean1=left,profile=prof,clean2=right,
                                     overhead=prof/center-1,drift=right/left-1)
    passes=all(abs(x[k])<=.05 for x in criteria.values() for k in ("overhead","drift"))
    request_work=[sum(len(b["token_ids"]) for r in sample["rows"] for b in r["branches"])
                  for sample in (*clean,measured)] if all("rows" in x for x in (*clean,measured)) else []
    if request_work and min(request_work)>0:
        left,right,profile=request_work
        criteria["generator.token_count"]=dict(clean1=left,profile=profile,clean2=right,
                                                overhead=profile/mean((left,right))-1,drift=right/left-1)
        passes &= all(abs(criteria["generator.token_count"][k])<=.05 for k in ("overhead","drift"))
    fixed=[r["summary"].get("fixed_work") for r in (*clean,measured)]
    if any(fixed):
        criteria["fixed_work_exact"]=all(x==fixed[0] for x in fixed) and bool(fixed[0])
        passes &= criteria["fixed_work_exact"]
    return passes and not any(x["summary"]["failed"] for x in (*clean,measured)),criteria


def preflight_roles(root, ready):
    warm=read(root/"preflight.json.gz")
    used=set()
    for row in warm["rows"]:
        if row["status"]!="OK":
            continue
        used.update(w for g in row["generations"] for w in (g.get("p_worker"),g.get("d_worker"))
                    if w is not None)
        used.update(e["verifier_index"] for e in row["verifications"] if "verifier_index" in e)
    return {l["index"] for l in ready["lanes"]}<=used


def gpm_rollup(root, ready):
    samples=read(root/"gpm_samples.json.gz")
    me=read(root/"profile.json.gz")
    clean=[read(root/f"{k}.json.gz") for k in ("clean1","clean2")]
    passed, criteria=observer(clean,me)
    left,right=me["zero"],max(r["done"] for r in me["rows"])
    n=len(me["rows"])
    devices={role:dict(meta, **gpm_counters.integrals(samples["rows"],role,left,right,n,samples["period_s"]))
             for role,meta in samples["devices"].items()}
    warmed=preflight_roles(root,ready)
    qualified=(passed and warmed and not samples["errors"] and bool(devices)
               and all(x["qualified_coverage"] for x in devices.values()))
    fixed="CONTROLLED_REPLAY" in me.get("scope","")
    evidence=("FIXED_REPLAY_DEVICE_COUNTERS" if fixed else "MEASURED_ONLINE_DEVICE_COUNTERS")
    result=dict(evidence=evidence if qualified else "DIAGNOSTIC",
                interval_s=right-left,n=n,qualified=qualified,observer=criteria,period_s=samples["period_s"],
                preflight_used_all_roles=warmed,devices=devices,errors=samples["errors"],
                fixed_replay=fixed,
                sample_sha256=sha(root/"gpm_samples.json.gz"),
                evidence_scope="Whole-device NVML GPM deltas on exclusive phase GPUs. "
                "Whole host sampling windows only; device refresh timing is not a kernel timestamp. "
                "Not a per-request kernel interval, queue, quiet-window or overlap estimate.")
    with (root/"gpm_summary.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ("evidence","qualified","devices","errors")}),flush=True)


def rollup(root, ready, db, offset, graph_trace, eager, selected_role=None):
    me=read(root/"profile.json.gz")
    fixed="CONTROLLED_REPLAY" in me.get("scope", "")
    clean=[read(root/f"{k}.json.gz") for k in ("clean1","clean2")]
    passed, criteria=observer(clean,me)
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True) as con:
        epoch=con.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
        by_process=dict(con.execute("SELECT globalPid,pid FROM PROCESSES"))
        to_time=lambda t:round((t+offset)*1e9)-epoch
        lo,hi=to_time(me["zero"]),to_time(max(r["done"] for r in me["rows"]))
        if lo<0 or hi<=lo:
            raise ValueError("The host measurement falls outside the trace clock.")
        actual=con.execute("SELECT start,end,globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end>? AND start<?",
                           (lo,hi))
        # Each role has a dedicated GPU. The kernel process PID, not the API
        # server PID, is resolved from the ready receipt.
        pids={}
        selected=[lane for lane in ready["lanes"] if selected_role is None or lane["role"]==selected_role]
        for lane in selected:
            matches={p["pid"] for p in ready["active_gpu_processes"] if p["uuid"] in lane["uuids"]}
            if len(matches)!=1:
                raise ValueError(f"Expected one worker process for {lane['role']}: {matches}")
            pids[matches.pop()]=lane["role"]
        records={l["role"]:[] for l in selected}
        for start,end,gpid in actual:
            role=pids.get(by_process.get(gpid))
            if role in records:
                records[role].append((start,end))
    intervals={key:union(val,lo,hi) for key,val in records.items()}
    nz={key:len(val) for key,val in records.items()}
    warmed=preflight_roles(root,ready)
    qualified=passed and all(nz.values()) and warmed and graph_trace=="node"
    n=len(me["rows"])
    role_stats={key:dict(kernel_count=nz[key],active_s=length(x)/1e9,
                          active_fraction=length(x)/(hi-lo),gpu_s_per_offered=length(x)/1e9/n)
                for key,x in intervals.items()}
    total=sum(x["active_s"] for x in role_stats.values())
    for value in role_stats.values():
        value["service_demand_share"]=value["active_s"]/total if total and not selected_role else None
    pairs={}
    roles=list(intervals)
    for i,a in enumerate(roles):
        for b in roles[i+1:]:
            pairs[a+"_"+b]=(length(intervals[a])+length(intervals[b])-
                            length(union(intervals[a]+intervals[b],lo,hi)))/1e9
    gates=[]
    for row in (() if fixed else me["rows"]):
        if row["status"]!="OK":
            continue
        ancestors=feedback_metrics.generator_descendants(row["dag"])
        gates.extend((to_time(e["started"]),to_time(e["ended"])) for e in row["verifications"]
                     if e["blocking"] and e["id"] in ancestors)
    gated=union(gates,lo,hi)
    gate_s=length(gated)/1e9
    victim=("d" if "d" in intervals else "agg" if "agg" in intervals else None) if not fixed else None
    joined=length(union(gated+intervals[victim],lo,hi))/1e9 if victim else None
    no_d_during_gate=joined-length(intervals[victim])/1e9 if victim else None
    with (root/"gpu_intervals.csv").open("x",newline="") as f:
        w=csv.writer(f);w.writerow(["role","start_ms","end_ms"])
        for role,spans in intervals.items():
            w.writerows((role,(x-lo)/1e6,(y-lo)/1e6) for x,y in spans)
    result=dict(evidence=("MEASURED_GPU_TRACE_FIXED_REPLAY" if fixed else
                          "MEASURED_GPU_TRACE_PARTIAL" if selected_role else
                          "MEASURED_GPU_TRACE_EAGER_CONTROL" if eager else "MEASURED_GPU_TRACE")
                if qualified else "DIAGNOSTIC",
                qualified=qualified, n=n, model=ready["gen_snapshot"], verifier=ready["prm_snapshot"],
                run_path=str(root), interval_s=(hi-lo)/1e9, role_stats=role_stats,
                overlap_s=pairs, observer=criteria, preflight_used_all_roles=warmed,
                preflight_sha256=sha(root/"preflight.json.gz"),
                blocking_gate_union_s=gate_s if not fixed else None, gate_victim_role=victim,
                selected_role=selected_role,
                gate_without_victim_kernel_s=max(0.,no_d_during_gate) if victim else None,
                gate_with_victim_kernel_s=max(0.,gate_s-no_d_during_gate) if victim else None,
                graph_trace=graph_trace,native_eager_control=eager,fixed_replay=fixed,
                kernel_data_scope=("Device kernel union, not SM percent or runnable capacity" if graph_trace=="node"
                                   else "Recorded standalone kernels only; CUDA Graph node activity is missing"),
                db_sha256=sha(db), host_clock_offset_s=offset)
    with (root/"profile_summary.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ("evidence","qualified","role_stats")}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","model","prm","manifest","warm"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--layout",choices=("p,d,v","pd,v"),default="p,d,v")
    p.add_argument("--graph-trace",choices=("node","graph"),default="node")
    p.add_argument("--profile-role",choices=("p","d","v","agg"),
                   help="Instrument one worker. Do not compute a cross-role GPU demand share.")
    p.add_argument("--gpm",action="store_true",
                   help="Use read-only NVML GPM device counters instead of Nsight kernel tracing.")
    p.add_argument("--gpm-period-ms",type=int,choices=(150,500),default=150)
    p.add_argument("--fixed-source",type=Path,help="Use frozen forward shapes for the three measured cohorts only.")
    p.add_argument("--gen-eager",action="store_true")
    p.add_argument("--no-gen-apc",action="store_true")
    p.add_argument("--count",type=int,default=64)
    p.add_argument("--warm-count",type=int,default=16)
    p.add_argument("--qps",type=float,default=2.5)
    p.add_argument("--width",type=int,default=4)
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--seed",type=int,default=906280)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--timeout",type=float,default=240)
    p.add_argument("--verify-every",type=int,choices=(1,2,4),default=1)
    p.add_argument("--verifier",choices=("prm","think","llama"),default="prm")
    a=p.parse_args()
    allowed={"p","d","v"} if a.layout=="p,d,v" else {"agg","v"}
    if a.profile_role and (a.profile_role not in allowed or a.graph_trace!="node"):
        p.error("A targeted worker needs a matching role and CUDA Graph node tracing.")
    if a.gpm and a.profile_role:
        p.error("GPM and Nsight profiling are separate observer interventions.")
    a.root.mkdir(parents=True,exist_ok=False)
    server=a.root/"server"
    ready=server/"ready.json"
    base=[sys.executable,"-B","-m"]
    ident="PDVDense"+uuid4().hex[:10]
    vctx="8192" if a.verifier=="think" else "4096"
    launch=[*base,native.__package__+".launch","--out",str(server),
            "--gpus",a.gpus,"--layout",a.layout,"--model",str(a.model),"--prm",str(a.prm),
            "--port",str(a.port),"--gen-kv","12","--v-kv",{"think":"16","llama":"4","prm":"8"}[a.verifier],
            "--gen-seqs","48","--v-seqs","48","--v-context",vctx,"--v-batch",vctx,
            "--verifier",a.verifier,*(["--v-enforce-eager"] if a.verifier=="llama" else []),
            *(["--gen-eager"] if a.gen_eager else []),
            *(["--no-gen-apc"] if a.no_gen_apc else [])]
    if a.profile_role:
        launch += ["--profile-role",a.profile_role]
    elif not a.gpm:
        launch=["nsys","launch","--session-new="+ident,"--trace=cuda","--cuda-graph-trace="+a.graph_trace,
                "--wait=primary",*launch]
    ctl=dict(launch=launch,start_epoch=time(),session=ident if not a.profile_role and not a.gpm else None,
             device_counters=a.gpm,parts={})
    config=None
    with (a.root/"controller.log").open("xb") as f:
        launcher=subprocess.Popen(launch,stdout=f,stderr=subprocess.STDOUT)
    active=False
    try:
        deadline=monotonic()+450
        while not ready.is_file() and launcher.poll() in (None,0) and monotonic()<deadline:
            sleep(.5)
        if not ready.is_file():
            raise RuntimeError("The Nsight-instrumented Native workers did not start.")
        config=json.loads(ready.read_text())
        with (a.root/"nsys.log").open("xb") as nlog:
            def nsys(cmd,*args):
                invocation=["nsys",cmd,"--session="+ident,*args]
                ctl[cmd]=invocation
                subprocess.run(invocation,stdout=nlog,stderr=subprocess.STDOUT,check=True,timeout=110)

            def targeted_profile(action):
                lane,=(l for l in config["lanes"] if l["role"]==a.profile_role)
                endpoint=lane["url"]+f"/{action}_profile"
                ctl[action]=endpoint
                with urlopen(Request(endpoint,method="POST"),timeout=90) as r:
                    r.read()

            for part in ("preflight","clean1","profile","clean2"):
                warm=part=="preflight"
                cmd=[*base,__package__+".run","--ready",str(ready),"--model",str(a.model),
                     "--prm",str(a.prm),"--manifest",str(a.warm if warm else a.manifest),
                     "--warm","0","--count",str(a.warm_count if warm else a.count),
                     "--offset",str(0 if warm else a.offset),"--algorithm","beam","--width",str(a.width),
                     "--rounds",str(a.rounds),"--step-tokens","512","--max-tokens","1536",
                     "--verify-every",str(a.verify_every),"--verifier",a.verifier,"--v-context",vctx,
                     "--qps",str(a.qps),"--arrival-seed",str(a.seed+(1 if warm else 0)),
                     "--request-timeout",str(a.timeout),"--sticky","--semantic-steps",
                     "--out",str(a.root/(part+".json.gz")),
                     *(["--think-forced-decision","--v-max-tokens","4096"] if a.verifier=="think" else [])]
                if a.fixed_source and not warm:
                    cmd[3]=native.__package__+".replay"
                    j=cmd.index("--verify-every")
                    del cmd[j:j+2]  # The source already fixes the verification schedule.
                    cmd+=["--source",str(a.fixed_source),"--edges","blocking"]
                ctl["parts"][part]=cmd
                if part=="profile" and not a.gpm:
                    if a.profile_role:
                        targeted_profile("start")
                    else:
                        nsys("start","--sample=none","--cpuctxsw=none","--capture-range=none",
                             "--output="+str(a.root/"capture"))
                    active=True
                    epoch=time_ns()
                    offset=epoch/1e9-monotonic()
                counters=(gpm_counters.sample(config,a.root/"gpm_samples.json.gz",a.gpm_period_ms/1000.)
                          if part=="profile" and a.gpm else nullcontext())
                try:
                    with (a.root/(part+".log")).open("xb") as f:
                        with counters:
                            subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
                finally:
                    if active:
                        if a.profile_role:
                            targeted_profile("stop")
                        else:
                            nsys("stop")
                        active=False
    finally:
        if active and not a.profile_role:
            subprocess.run(["nsys","cancel","--session="+ident],timeout=30,check=False)
        if config:
            pid=config["controller"]
            proc=Path("/proc",str(pid))
            if proc.exists() and proc.stat().st_uid==os.getuid():
                args=(proc/"cmdline").read_bytes().split(b"\0")
                if native.__package__.encode()+b".launch" in args and str(server).encode() in args:
                    os.kill(pid,signal.SIGTERM)
        elif not a.profile_role and not a.gpm:
            subprocess.run(["nsys","shutdown","--session="+ident,"--kill=sigterm"],timeout=30,check=False)
        elif launcher.poll() is None:
            launcher.terminate()
        if launcher.poll() is None:
            try:
                launcher.wait(timeout=45)
            except subprocess.TimeoutExpired:
                launcher.terminate()
                launcher.wait(timeout=15)
        ctl.update(ended_epoch=time(),launch_exit=launcher.poll())
        with (a.root/"receipt.json").open("x") as f:
            json.dump(ctl,f,indent=2)
    if a.gpm:
        gpm_rollup(a.root,config)
        return
    ns,=server.glob("*.nsys-rep") if a.profile_role else a.root.glob("capture*.nsys-rep")
    db=a.root/"capture.sqlite"
    subprocess.run(["nsys","export","--type","sqlite","--output",str(db),str(ns)],check=True,timeout=180)
    rollup(a.root,config,db,offset,a.graph_trace,a.gen_eager,a.profile_role)


if __name__=="__main__":
    main()
