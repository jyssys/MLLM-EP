"""Sample host and eight-GPU counters without tracing model processes."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep, time

from ..pd_prefill_acceleration_composability.nvlink import snapshot


def smi(kind,cols):
    r=subprocess.run(["nvidia-smi",f"--query-{kind}={cols}","--format=csv,noheader,nounits"],
                     capture_output=True,text=True,timeout=10)
    if r.returncode:
        return {"error":r.stderr.strip()}
    return [[x.strip() for x in row] for row in csv.reader(r.stdout.splitlines()) if row]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--until",type=Path,required=True)
    p.add_argument("--max-seconds",type=int,default=7200)
    p.add_argument("--period",type=int,default=20)
    a=p.parse_args()
    start=monotonic()
    with a.out.open("x") as f:
        while monotonic()-start<a.max_seconds and not a.until.exists():
            gpus=smi("gpu","index,uuid,memory.used,utilization.gpu,utilization.memory,power.draw")
            apps=smi("compute-apps","gpu_uuid,pid,process_name,used_gpu_memory")
            links=None
            if isinstance(gpus,list):
                try:
                    # Sample links less often than compute-apps.
                    if int((monotonic()-start)/a.period)%3==0:
                        links=snapshot([row[1] for row in gpus])
                except (subprocess.SubprocessError,OSError,ValueError) as ex:
                    links={"error":type(ex).__name__}
            record=dict(epoch=time(),gpu=gpus,compute_apps=apps,load_average=os.getloadavg(),nvlink=links)
            f.write(json.dumps(record)+"\n")
            f.flush()
            sleep(a.period)


if __name__=="__main__":
    main()
