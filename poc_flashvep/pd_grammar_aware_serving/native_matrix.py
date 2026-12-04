"""Repeat mixed free-form and structured native serving on the same GPU pair."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
from time import monotonic,sleep

from ..pd_tts_salience_workload_reduction.serve import sha, write


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("model","manifest","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--qps",type=float,default=12.)
    p.add_argument("--count",type=int,default=128)
    p.add_argument("--starts",type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    for i in range(a.starts):
        for layout in (("pd,pd","p,d") if i%2==0 else ("p,d","pd,pd")):
            root=a.out/f"s{i}-{layout.replace(',','_')}"
            root.mkdir()
            server=root/"server"
            ready=server/"ready.json"
            placement=__package__.rsplit(".",1)[0]+".pd_verification_disaggregation.launch"
            cmd=[sys.executable,"-B","-m",placement,
                 "--gpus",a.gpus,"--port",str(a.port),"--model",str(a.model),
                 "--layout",layout,"--out",str(server),"--no-gen-apc",
                 "--gen-kv","22","--gen-batch","8192","--context","24576"]
            jobs=[]
            with (root/"controller.log").open("xb") as log:
                worker=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            try:
                until=monotonic()+450
                while not ready.is_file() and worker.poll() is None and monotonic()<until:
                    sleep(.5)
                if not ready.is_file():
                    jobs.append(dict(status="FAILED_STARTUP"))
                    continue
                modes=("plain","structured") if i%2==0 else ("structured","plain")
                for mode in modes:
                    req=[sys.executable,"-B","-m",__package__+".run","--model",str(a.model),
                         "--ready",str(ready),"--manifest",str(a.manifest),
                         "--qps",str(a.qps),"--count",str(a.count),"--mode",mode,
                         "--out",str(root/f"{mode}.json.gz")]
                    with (root/(mode+".log")).open("xb") as out:
                        status=subprocess.run(req,stdout=out,stderr=subprocess.STDOUT).returncode
                    jobs.append(dict(stage=mode,command=req,status=status))
                    print(root,mode,status,flush=True)
            finally:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait(timeout=55)
                write(root/"receipt.json",dict(layout=layout,gpus=a.gpus,worker=cmd,jobs=jobs,
                                               manifest_sha256=sha(a.manifest)))


if __name__=="__main__":
    main()
