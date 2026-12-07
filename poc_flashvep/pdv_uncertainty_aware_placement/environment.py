"""Record the independent worktree, native runtime, and shared hardware."""

import argparse
from importlib.metadata import version
from pathlib import Path
import re
import subprocess
import sys
from time import time

from ..pdv_capacity_aware_placement.optimizer import save, sha


def command(*argv):
    p=subprocess.run(argv,check=True,text=True,stdout=subprocess.PIPE)
    return dict(command=argv,output=re.sub(r"\x1b\[[0-9;]*m","",p.stdout).strip())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","prior","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--start",type=float,required=True)
    p.add_argument("--parent",required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("Choose a new environment receipt.")
    common=["git","-C",str(a.base)]
    index=a.base/command(*common,"rev-parse","--git-path","index")["output"]
    root=Path(__file__).resolve().parents[2]
    save(a.out,dict(recorded_epoch=time(),begin_epoch=a.start,cutoff_epoch=a.start+20*3600,
        reservation_budget_gpu_hours=160,reference_commit=a.parent,
        study_checkout=str(root),python=sys.executable,
        base_head=command(*common,"rev-parse","HEAD")["output"],base_index_sha256=sha(index),
        packages={n:version(n) for n in ("vllm","torch","nixl","numpy","transformers","aiohttp")},
        runtime=command(sys.executable,"-c",
            "import vllm._version as v; print(v.__version__); print(v.__commit_id__)"),
        gpu=command("nvidia-smi","--query-gpu=index,uuid,name,memory.total,driver_version,pci.bus_id","--format=csv"),
        topology=command("nvidia-smi","topo","-m"),cpu=command("lscpu"),
        prior_archive=str(a.prior),prior_environment_sha256=sha(a.prior/"environment.json"),
        initial_resource_state="Eight approved burners before launch. The observer sampled before the first GPU reservation."))


if __name__=="__main__":
    main()
