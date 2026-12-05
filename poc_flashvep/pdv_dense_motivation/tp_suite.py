"""Run fixed native serving controls with TP replicas counted separately from GPUs."""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep, time

from ..pd_tts_salience_workload_reduction.serve import sha, write
from ..pdv_feedback_aware_placement.probe import trace_pools, load
from ..pdv_feedback_aware_placement.run import load_cohort
from .run import parser
from .suite import dense_client
from .tp_native import grouped_lanes


def run_case(a, spec, port):
    root=a.root/spec["name"]
    root.mkdir()
    ready=root/"server/ready.json"
    worker=[sys.executable,"-B","-m",__package__+".tp_native","--out",str(ready.parent),
            "--gpus",a.gpus,"--port",str(port),"--model",str(a.model),"--prm",str(a.prm),
            "--layout",spec["layout"],*spec["worker"]]
    result=dict(name=spec["name"],layout=spec["layout"],command=worker,began=time(),clients=[])
    with (root/"controller.log").open("xb") as f:
        proc=subprocess.Popen(worker,stdout=f,stderr=subprocess.STDOUT)
    try:
        until=monotonic()+450
        while not ready.is_file() and proc.poll() is None and monotonic()<until:
            sleep(.5)
        if not ready.is_file():
            result["status"]="FAILED_STARTUP"
            return result
        if a.score_source:
            command=[sys.executable,"-B","-m",__package__+".tp_score_probe",
                     "--ready",str(ready),"--source",str(a.score_source),
                     "--out",str(root/"score_probe.json"),"--repeats","4"]
            with (root/"score_probe.log").open("xb") as f:
                probe=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
            result["score_probe"]=dict(command=command,returncode=probe.returncode)
        for job in spec["arms"]:
            command=dense_client(root,ready,job,a)
            start=time()
            with (root/(job["name"]+".log")).open("xb") as f:
                client=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
            result["clients"].append(dict(name=job["name"],command=command,status=client.returncode,
                                         began=start,ended=time()))
            print(root.name, job["name"],client.returncode,flush=True)
        result["status"]="COLLECTED"
    finally:
        if proc.poll() is None:
            proc.terminate()
        result.update(ended=time(),server_exit=proc.wait(timeout=70))
        write(root/"case.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","prm","manifests","suite","root"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--score-source",type=Path)
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    cases=json.loads(a.suite.read_text())
    gpus=list(map(int,a.gpus.split(",")))
    for spec in cases:
        flags=spec["worker"]+["--gen-tp","1","--v-tp","1"]
        groups=grouped_lanes(gpus,spec["layout"].split(","),
                            int(flags[flags.index("--gen-tp")+1]),int(flags[flags.index("--v-tp")+1]))
        for arm in spec["arms"]:
            cli=dense_client(Path(spec["name"]),Path("ready.json"),arm,a)
            load_cohort(parser().parse_args(cli[4:]))
        print(spec["name"], groups, f"{len(spec['arms'])} matched arms", flush=True)
    if a.score_source:
        trace_pools(load(a.score_source))
    if a.preflight:
        return

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    a.root.mkdir(parents=True,exist_ok=False)
    records=[]
    try:
        for i,spec in enumerate(cases):
            records.append(run_case(a,spec,a.port+i*160))
    finally:
        write(a.root/"progress.json",dict(cases=records,gpus=gpus,suite_sha256=sha(a.suite)))


if __name__=="__main__":
    main()
