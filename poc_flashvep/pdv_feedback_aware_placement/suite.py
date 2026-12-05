"""Run declared native cases and preserve every startup, launch, and client receipt."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep, time

from ..pd_tts_salience_workload_reduction.serve import sha, write


def overlay(gen, ver):
    lanes = [l for l in gen["lanes"] if l["role"] != "v"] + [l for l in ver["lanes"] if l["role"] == "v"]
    uuids = {u for l in lanes for u in l["uuids"]}
    gpus = sorted({g for l in lanes for g in l["gpu"]})
    layout = ["".join(c for c in "pdv" if any(
        c in ("pd" if l["role"]=="agg" else l["role"]) for l in lanes if g in l["gpu"])) for g in gpus]
    return dict(gen, requested_gpus=gpus, verifier_snapshot=ver.get("prm_snapshot"),
                declared_budget=len(gpus), layout=layout, external_verifier_receipt=True,
                resident_reservation_gpus=sorted(set(gen["requested_gpus"]) | set(ver["requested_gpus"])),
                lanes=[dict(l,index=i) for i,l in enumerate(lanes)],
                active_gpu_processes=[p for r in (gen,ver) for p in r["active_gpu_processes"] if p["uuid"] in uuids
                                      and any(l["pid"] == p["session"] for l in lanes if p["uuid"] in l["uuids"])])


def client_call(case, ready, job, a):
    manifest=a.manifests/(job.get("manifest","math500_cal")+".json")
    extra=[str(a.manifests.parent/x.removeprefix("@runroot/")) if x.startswith("@runroot/") else x
           for x in job.get("args",[])]
    runner=job.get("runner","run")
    cli=[sys.executable,"-B","-m",__package__+"."+runner,"--ready",str(ready)]
    if runner=="judge":
        return cli+["--model",str(a.prm),"--out",str(case/(job["name"]+".json")),*extra]
    return cli+["--manifest",str(manifest),"--model",str(a.model),"--prm",str(a.prm),
                "--out",str(case/(job["name"]+".json.gz")),
                "--warm-manifest",str(a.manifests/"aime24_cal.json"),"--warm","2","--sticky",*extra]


def preflight(a):
    from .run import load_cohort, parser

    checked=0
    for case in json.loads(a.suite.read_text()):
        for job in case["arms"]:
            if job.get("runner","run")!="run":
                continue
            cli=client_call(Path(case["name"]),Path("ready.json"),job,a)
            rows,warm=load_cohort(parser().parse_args(cli[4:]))
            print(case["name"],job["name"],f"measured={len(rows)} warm={len(warm)}")
            checked+=1
    print(f"Verified live cohorts: {checked}. Replay sources require their own controls.")


def run_suite(a):
    module=__package__
    a.root.mkdir(parents=True,exist_ok=a.resume)
    cases=json.loads(a.suite.read_text())
    progress=a.root/"progress.json"
    suite_hash=sha(a.suite)
    if a.resume and progress.exists() and json.loads(progress.read_text())["suite_sha256"]!=suite_hash:
        raise ValueError("Resume with the original case definition.")
    outcomes=[]
    def checkpoint():
        pending=a.root/"progress.pending.json"
        write(pending,dict(gpus=a.gpus,suite_sha256=suite_hash,cases=outcomes))
        pending.replace(progress)
    for i,item in enumerate(cases):
        case=a.root/item["name"]
        ready=case/"server/ready.json"
        args=[sys.executable,"-B","-m",module+".launch","--gpus",a.gpus,
              "--layout",item["layout"],"--port",str(a.port+i*a.stride),
              "--model",str(a.model),"--prm",str(a.prm),"--out",str(ready.parent),
              *item.get("worker",[])]
        if a.resume and (case/"case.json").exists():
            recorded=json.loads((case/"case.json").read_text())
            if recorded["command"]!=args:
                raise ValueError(f"Resume command mismatch: {case}")
            outcomes.append(recorded)
            checkpoint()
            continue
        case.mkdir()
        current=dict(name=item["name"],layout=item["layout"],command=args,began=time(),clients=[])
        outcomes.append(current)
        with (case/"controller.log").open("xb") as log:
            child=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=monotonic()+450
            while not ready.is_file() and child.poll() is None and monotonic()<deadline:
                sleep(.5)
            if not ready.is_file():
                current["status"]="FAILED_STARTUP"
                continue
            for job in item["arms"]:
                cli=client_call(case,ready,job,a)
                t=time()
                with (case/(job["name"]+".log")).open("xb") as log:
                    status=subprocess.run(cli,stdout=log,stderr=subprocess.STDOUT).returncode
                receipt=dict(command=cli,status=status,began=t,ended=time(),name=job["name"])
                current["clients"].append(receipt)
                print(item["name"],job["name"],status,flush=True)
            current["status"]="COLLECTED"
        finally:
            if child.poll() is None:
                child.terminate()
            current.update(ended=time(),server_exit=child.wait(timeout=60))
            write(case/"case.json",current)
            checkpoint()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="mode",required=True)
    s=subs.add_parser("launch")
    for key in ("root","suite","model","prm","manifests"):
        s.add_argument("--"+key,type=Path,required=True)
    s.add_argument("--gpus",required=True)
    s.add_argument("--port",type=int,required=True)
    s.add_argument("--stride",type=int,default=160)
    s.add_argument("--resume",action="store_true")
    c=subs.add_parser("preflight")
    for key in ("suite","model","prm","manifests"):
        c.add_argument("--"+key,type=Path,required=True)
    o=subs.add_parser("overlay")
    for key in ("gen","ver","out"):
        o.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    if a.mode=="overlay":
        write(a.out,overlay(json.loads(a.gen.read_text()),json.loads(a.ver.read_text())))
        return
    if a.mode=="preflight":
        preflight(a)
        return

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    run_suite(a)


if __name__=="__main__":
    main()
