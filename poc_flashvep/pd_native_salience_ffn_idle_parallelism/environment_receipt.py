"""Capture nonsecret host and device provenance for this run."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from time import time

from ..pd_tts_salience_workload_reduction.serve import write


COMMANDS={
    "gpus":["nvidia-smi","--query-gpu=index,uuid,name,memory.total,memory.used,driver_version,pci.bus_id",
            "--format=csv,noheader"],
    "compute_processes":["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader"],
    "topology":["nvidia-smi","topo","-m"],
    "nvlink":["nvidia-smi","nvlink","-s"],
    "cpu":["lscpu"],
    "numa":["numactl","--hardware"],
    "cuda_compiler":["nvcc","--version"],
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    logs={}
    for k,args in COMMANDS.items():
        if shutil.which(args[0]):
            run=subprocess.run(args,check=False,capture_output=True,text=True,timeout=20)
            logs[k]=dict(command=args,exit=run.returncode,out=run.stdout,error=run.stderr)
        else:
            logs[k]=dict(command=args,exit=None)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,dict(epoch=time(),loadavg=os.getloadavg(),cpus_available=len(os.sched_getaffinity(0)),logs=logs))


if __name__=="__main__":
    main()
