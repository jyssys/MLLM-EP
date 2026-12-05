"""Bracket native scoring-phase kernel capture with matched clean probe waves."""

import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep, time

from ..pdv_feedback_aware_placement import probe, summarize
from ..pd_tts_salience_workload_reduction.serve import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","model","prm","source"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--verifier",choices=("prm","llama"),default="prm")
    p.add_argument("--seed",type=int,default=906520)
    p.add_argument("--repeats",type=int,default=24)
    p.add_argument("--processbench",type=Path)
    a=p.parse_args()
    a.capture=True
    source=probe.load(a.source)
    pools=probe.trace_pools(source)
    a.root.mkdir(parents=True,exist_ok=False)
    server=a.root/"server"
    ready=server/"ready.json"
    cmd=[sys.executable,"-B","-m",probe.__package__+".launch","--out",str(server),
         "--gpus",str(a.gpu),"--layout","v","--model",str(a.model),"--prm",str(a.prm),
         "--verifier",a.verifier,"--port",str(a.port),"--profile-role","v",
         "--v-kv","4" if a.verifier=="llama" else "8",
         "--v-seqs","48","--v-batch","4096",
         *(["--v-enforce-eager"] if a.verifier=="llama" else [])]
    receipts=dict(command=cmd,started_epoch=time(),source_sha256=sha(a.source))
    with (a.root/"controller.log").open("xb") as f:
        engine=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
    try:
        deadline=monotonic()+450
        while not ready.is_file() and engine.poll() is None and monotonic()<deadline:
            sleep(.5)
        if not ready.is_file():
            raise RuntimeError("Native scoring worker did not start.")
        config=json.loads(ready.read_text())
        if a.processbench:
            pb=[sys.executable,"-B","-m",__package__+".processbench","--ready",str(ready),
                "--prm",str(a.prm),"--manifest",str(a.processbench),"--verifier",a.verifier,
                "--out",str(a.root/"processbench.json.gz")]
            with (a.root/"processbench.log").open("xb") as f:
                receipts["processbench_returncode"]=subprocess.run(pb,stdout=f,stderr=subprocess.STDOUT).returncode
            receipts["processbench_command"]=pb
        runs=asyncio.run(probe.batch_probe(a,config,pools))
        probe.write(a.root/"clean_profile_clean.json",dict(
            source_sha256=receipts["source_sha256"],runs=runs,ready_sha256=sha(ready)))
    finally:
        if engine.poll() is None:
            engine.terminate()
        receipts.update(engine_exit=engine.wait(timeout=60),end_epoch=time())
        probe.write(a.root/"receipt.json",receipts)
    ns,=server.glob("*.nsys-rep")
    db=a.root/"capture.sqlite"
    subprocess.run(["nsys","export","--type","sqlite","--output",str(db),str(ns)],check=True)
    physical=probe.physical(db,config,dict(runs=runs))
    for group in physical["groups"]:
        clocks=[]
        for r in (runs[0],runs[2]):
            clocks.append(summarize.stats([(x["v_ready"]-x["v_submit"])*1000 for x in r["samples"]
                                           if x["bucket"]==group["bucket"] and x["batch"]==group["batch"]]))
        group["clean_drift"]={k:clocks[1][k]/clocks[0][k]-1 for k in ("p50","p95")}
        group["qualified"] &= all(abs(x)<=.05 for x in group["clean_drift"].values())
    physical.update(verifier=a.verifier,revision=a.prm.name,evidence_scope="ISOLATED_SCORING_MICROBENCHMARK")
    probe.write(a.root/"scoring_profile.json",physical)


if __name__=="__main__":
    main()
