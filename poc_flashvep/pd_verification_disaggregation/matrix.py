"""Run independent native placements without changing the user's checkout."""
from argparse import ArgumentParser
import json
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic,sleep,time

from ..pd_tts_salience_workload_reduction.serve import sha,write


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--suite",type=Path,required=True,
                   help="JSON list of cases with layout and a list of named benchmark arguments.")
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--port-stride",type=int,default=0,
                   help="Use disjoint port reservations for subsequent server starts.")
    for name in ("model","prm","manifest"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    scope=json.loads(a.suite.read_text())
    module=__package__
    a.root.mkdir(parents=True,exist_ok=False)
    running=None
    receipt=[]

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    try:
        for i,item in enumerate(scope):
            case=a.root/item["name"]
            case.mkdir()
            ready=case/"server/ready.json"
            args=[sys.executable,"-B","-m",module+".launch","--gpus",a.gpus,
                  "--layout",item["layout"],"--port",str(a.port+i*a.port_stride),"--model",str(a.model),
                  "--prm",str(a.prm),"--out",str(ready.parent),*item.get("worker_args",[])]
            current=dict(name=item["name"],layout=item["layout"],command=args,began=time(),arms=[])
            receipt.append(current)
            with (case/"controller.log").open("xb") as output:
                running=subprocess.Popen(args,stdout=output,stderr=subprocess.STDOUT)
            try:
                end=monotonic()+450
                while not ready.is_file() and running.poll() is None and monotonic()<end:
                    sleep(.6)
                if not ready.is_file():
                    current["status"]="FAILED_STARTUP"
                    print(item["name"],current["status"],flush=True)
                    continue
                for arm in item["arms"]:
                    cmd=[sys.executable,"-B","-m",module+".run","--ready",str(ready),
                         "--manifest",str(a.manifest),"--model",str(a.model),"--prm",str(a.prm),
                         "--out",str(case/(arm["name"]+".json.gz")),*arm.get("args",[])]
                    with (case/(arm["name"]+".log")).open("xb") as output:
                        status=subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT).returncode
                    current["arms"].append(dict(command=cmd,exit_code=status,name=arm["name"]))
                    print(item["name"],arm["name"],status,flush=True)
                current["status"]="COLLECTED"
            finally:
                if running.poll() is None:
                    running.send_signal(signal.SIGTERM)
                running.wait(timeout=60)
                current.update(ended=time(),server_exit=running.returncode)
                write(case/"run_receipt.json",current)
                running=None
    finally:
        write(a.root/"suite_receipt.json",
              dict(gpus=a.gpus,suite_sha256=sha(a.suite),manifest_sha256=sha(a.manifest),cases=receipt))


if __name__=="__main__":
    main()
