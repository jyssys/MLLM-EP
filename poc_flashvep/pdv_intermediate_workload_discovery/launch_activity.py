"""Start a device observer only after the approved GPU scope is acquired."""

import argparse
from pathlib import Path
import subprocess
import sys

from ..pdv_capacity_aware_placement.optimizer import save, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","base","registry","native","model","prm","library","manifest","warm"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--layout",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--affinity",required=True)
    p.add_argument("--wait",type=int,default=3600)
    p.add_argument("--after",type=Path,action="append",default=[])
    p.add_argument("experiment",nargs=argparse.REMAINDER)
    a=p.parse_args()
    dest=a.root/a.name
    job=a.root/"jobs"/a.name
    lease=a.root/"leases"/(a.name+".json")
    seen=tuple(map(int,a.gpus.split(",")))
    if (not a.name.isidentifier() or seen!=tuple(sorted(set(seen))) or not set(seen)<=set(range(8)) or
            len(seen)!=len(a.layout.split(",")) or any(p.exists() for p in (job,lease,dest))):
        p.error("Declare a fresh scope and an exact physical placement.")
    worktree=Path(__file__).resolve().parents[2]
    scope=[sys.executable,"-B",str(worktree/"poc_flashvep/pdv_dense_motivation/gpu_scope.py"),
           "--registry",str(a.registry),"--base",str(a.base),"--receipt",str(lease),
           "--gpus",a.gpus,"--wait",str(a.wait),"--after-burner"]
    for earlier in a.after:
        scope.extend(("--after-receipt",str(earlier)))
    observer=[str(a.native),"-B","-m",__package__+".activity",
            "--out",str(dest),"--gpus",a.gpus,"--layout",a.layout,"--port",str(a.port)]
    for k in ("model","prm","library","manifest","warm"):
        observer.extend(("--"+k,str(getattr(a,k))))
    observer.extend(a.experiment[1:] if a.experiment[:1]==["--"] else a.experiment)
    cmd=[sys.executable,"-B","-m","poc_flashvep.pdv_dense_motivation.detach",
         "--job",str(job),"--cwd",str(worktree),"--",*scope,"--","taskset","-c",a.affinity,*observer]
    subprocess.run(cmd,cwd=worktree,check=True)
    save(job/"profile_receipt.json",dict(command=observer,library_sha256=sha(a.library),
        manifest_sha256=sha(a.manifest),warm_sha256=sha(a.warm),model_revision=a.model.name,
        verifier_revision=a.prm.name))


if __name__=="__main__":
    main()
