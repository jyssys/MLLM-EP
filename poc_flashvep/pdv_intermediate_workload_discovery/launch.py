"""Reserve the same approved H100 pool without touching earlier experiment state."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from ..pdv_capacity_aware_placement.optimizer import save, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","base","registry","native","suite","model","prm"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--gpus",type=lambda x:tuple(map(int,x.split(","))),required=True)
    p.add_argument("--affinity",required=True)
    p.add_argument("--wait",type=int,default=3600)
    p.add_argument("--after",type=Path,action="append",default=[])
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--entry",choices=("native_suite","replay_suite","api_suite"),default="native_suite")
    a=p.parse_args()
    if (not a.name.isidentifier() or tuple(sorted(set(a.gpus)))!=a.gpus or
            not set(a.gpus)<=set(range(8)) or a.wait<0):
        p.error("Choose a new scope name and distinct approved GPUs.")
    worktree=Path(__file__).resolve().parents[2]
    if not all(path.joinpath("config.json").is_file() for path in (a.model,a.prm)):
        p.error("Load only local pinned model snapshots.")
    config=json.loads(a.suite.read_text())
    if any(len(q["layout"].split(","))!=len(a.gpus) for q in config):
        p.error("The registered layout does not match the physical GPU set.")
    job=a.root/"jobs"/a.name
    lease=a.root/"leases"/(a.name+".json")
    dest=a.root/a.name
    if any(p.exists() for p in (job,lease,dest)):
        p.error("Use a new reservation and artifact path. Do not overwrite earlier results.")
    guard=[sys.executable,"-B",str(worktree/"poc_flashvep/pdv_dense_motivation/gpu_scope.py"),
           "--registry",str(a.registry),"--base",str(a.base),"--receipt",str(lease),
           "--gpus",",".join(map(str,a.gpus)),"--wait",str(a.wait),"--after-burner"]
    for earlier in a.after:
        guard.extend(("--after-receipt",str(earlier)))
    server=[str(a.native),"-B","-m",__package__+"."+a.entry]
    shared=["--suite",str(a.suite),"--model",str(a.model),"--prm",str(a.prm),
            "--manifests",str(a.root/"workloads")]
    subprocess.run([*server,"preflight",*shared],cwd=worktree,check=True)
    if a.preflight:
        return
    native=[*server,"launch",*shared,"--root",str(dest),"--gpus",",".join(map(str,a.gpus)),
            "--port",str(config[0]["suite_base_port"])]
    cmd=[sys.executable,"-B","-m","poc_flashvep.pdv_dense_motivation.detach",
         "--job",str(job),"--cwd",str(worktree),"--",*guard,"--","taskset","-c",a.affinity,*native]
    subprocess.run(cmd,cwd=worktree,check=True)
    save(job/"declared_scope.json",dict(suite=str(a.suite),sha256=sha(a.suite),native_command=native,
         device_ids=a.gpus,model_revision=a.model.name,verifier_revision=a.prm.name,
         approved_shared_registry=str(a.registry)))


if __name__=="__main__":
    main()
