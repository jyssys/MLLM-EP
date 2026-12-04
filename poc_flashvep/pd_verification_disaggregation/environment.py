"""Record the benchmark host and exact runtime without reading credentials."""
from argparse import ArgumentParser
from importlib.metadata import PackageNotFoundError, distribution, version
import os
from pathlib import Path
import platform
import subprocess
from time import time

from ..pd_prefill_acceleration_composability.nvlink import snapshot
from ..pd_tts_salience_workload_reduction.serve import write


def command(*argv):
    proc=subprocess.run(argv,capture_output=True,text=True,check=False,timeout=12)
    return dict(cmd=argv,exit_code=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    gpu=command("nvidia-smi","--query-gpu=index,name,uuid,memory.total,memory.used,driver_version",
                "--format=csv,noheader")
    devices=[line.split(",")[2].strip() for line in gpu["stdout"].splitlines()]
    modules={}
    for name in ("vllm","nixl","torch","transformers","xgrammar","flashinfer-python"):
        try:
            modules[name]=dict(version=version(name))
            # Record native wheel source only when its metadata provides a commit.
            import json
            direct=json.loads(distribution(name).read_text("direct_url.json") or "{}")
            if "vcs_info" in direct:
                modules[name]["vcs"]=direct["vcs_info"]
        except PackageNotFoundError:
            modules[name]=None
    write(a.out,dict(host_epoch=time(),kernel=platform.release(),
              cpu_affinity=sorted(os.sched_getaffinity(0)),load_average=os.getloadavg(),
              gpu=gpu,topology=command("nvidia-smi","topo","-m"),cpu=command("lscpu"),
              memory=command("free","-b"),nsys=command("nsys","--version"),
              link=snapshot(devices),runtime=modules,
              source=command("git","rev-parse","HEAD")))


if __name__=="__main__":
    main()
