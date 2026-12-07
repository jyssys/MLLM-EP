"""Run the pinned SPEX coordinator against Native vLLM endpoints as a separate control."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep, time

from .optimizer import save, sha


def case(a,label,layout,offset):
    root=a.root/label
    root.mkdir()
    ready=root/"server/ready.json"
    command=[
        sys.executable,"-B","-m","poc_flashvep.pdv_feedback_aware_placement.launch",
        "--gpus",a.gpus,"--layout",layout,"--port",str(a.port+offset),"--out",str(ready.parent),
        "--model",str(a.model),"--prm",str(a.prm),"--verifier","llama",
        "--gen-kv","12","--gen-seqs","48","--v-kv","4","--v-seqs","24",
        "--gen-batch","4096","--v-batch","4096","--v-enforce-eager","--jit-monitor-verbose",
    ]
    env={**os.environ,"CUDA_VISIBLE_DEVICES":"","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "TOTAL_PARALLEL_BUDGET":"24","PYTHONPATH":str(a.spex_fork/"python")}
    trial=dict(scope="NATIVE_SERVING_WITH_ADAPTED_SPEX_CONTROLLER",layout=layout,suite=command,
               started_epoch=time(),runs=[],manifest_sha256=sha(a.manifest))
    with (root/"native_start.log").open("xb") as f:
        proc=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT)
    try:
        cutoff=monotonic()+480
        while not ready.is_file() and monotonic()<cutoff and proc.poll() is None:
            sleep(.5)
        if not ready.is_file():
            trial["status"]="FAILED_NATIVE_STARTUP"
            return
        for reverse in (a.spec_first,):
            for name,do_spec in ([("spec",True),("sync",False)] if reverse
                                 else [("sync",False),("spec",True)]):
                sec=[str(a.spex_python),"-B","-m","poc_flashvep.pdv_feedback_aware_placement.spex_native",
                     "--source",str(a.spex_source),"--ready",str(ready),"--manifest",str(a.manifest),
                     "--trace",str(root/(name+"_trace")),"--out",str(root/(name+".json.gz")),
                     "--count",str(a.count),"--warm-count",str(a.warm),
                     "--qps",str(a.qps),"--arrival-seed",str(a.seed)]
                if do_spec:
                    sec.append("--speculative")
                started=time()
                with (root/(name+".log")).open("xb") as f:
                    c=subprocess.run(sec,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
                trial["runs"].append(dict(command=sec,started_epoch=started,ended_epoch=time(),exit=c.returncode))
        trial["status"]="COLLECTED" if all(r["exit"]==0 for r in trial["runs"]) else "FAILED_ADAPTER"
    except subprocess.TimeoutExpired:
        trial["status"]="ADAPTER_TIMEOUT"
    finally:
        if proc.poll() is None:
            proc.terminate()
        trial.update(ended_epoch=time(),worker_status=proc.wait(timeout=65))
        save(root/"receipt.json",trial)
    print(label,trial["status"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("root","model","prm","manifest","spex-source","spex-fork","spex-python"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--seed",type=int,default=913471)
    p.add_argument("--qps",type=float,default=.65)
    p.add_argument("--count",type=int,default=32)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--spec-first",action="store_true")
    a=p.parse_args()
    if len(set(a.gpus.split(",")))!=4 or a.warm<4 or a.count<16:
        p.error("Use four GPUs and a disjoint representative warm-up.")
    if len(json.loads(a.manifest.read_text())["rows"])<a.count+a.warm:
        p.error("Provide distinct warm and measured rows.")
    a.root.mkdir(parents=True,exist_ok=False)
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    case(a,"hybrid_2g2v","pd,pd,v,v",0)
    case(a,"full_1p1d2v","p,d,v,v",160)


if __name__=="__main__":
    main()
