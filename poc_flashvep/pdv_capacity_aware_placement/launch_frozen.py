"""Preflight and launch a recorded native suite under the approved GPU scope."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .optimizer import sha, save
from .plans import PAIRS


def expect(layouts,gpus):
    if not layouts or any(len(c["layout"].split(","))!=len(gpus) for c in layouts):
        raise ValueError("The number of physical GPUs must match each recorded placement.")
    return any(any(k in c["worker"] for k in ("--v-tp","--gen-tp","--v-utilization")) for c in layouts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--pair",choices=PAIRS,required=True)
    p.add_argument("--suite",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--shared-base",type=Path,required=True)
    p.add_argument("--native-python",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--verifier-model",type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--affinity",required=True)
    p.add_argument("--wait",type=int,default=18000)
    p.add_argument("--after",action="append",default=[])
    p.add_argument("--seal",type=Path)
    p.add_argument("--preflight-only",action="store_true")
    a=p.parse_args()
    if not a.name or not a.name.startswith(a.pair+"_") or not all(
            ch.isascii() and (ch.isalnum() or ch=="_") for ch in a.name):
        p.error("Use an alphanumeric run name that starts with the declared pair.")
    gpus=[int(x) for x in a.gpus.split(",")]
    if gpus!=sorted(set(gpus)) or not gpus or not set(gpus)<=set(range(8)):
        p.error("Use a sorted, distinct, approved GPU set.")
    cases=json.loads(a.suite.read_text())
    tp=expect(cases,gpus)
    if a.seal:
        rec=json.loads(a.seal.read_text())
        declared=rec["native_starts"].get(a.name)
        if (declared is None or declared["cases"]!=cases or rec["cell"]["gpus"]!=gpus
                or rec["cell"]["workload"]["pair"]!=a.pair or declared["tp_launcher"]!=tp):
            p.error("The requested serving launch does not match the frozen decision.")
        inputs=rec.get("input_sha256",{})
        for label,name in (("manifest",rec["cell"]["manifest"]),
                           ("warm",rec["cell"].get("warm_manifest","cap_warm"))):
            if label in inputs and sha(a.root/"workloads"/(name+".json"))!=inputs[label]:
                p.error(f"The {label} cohort changed after the frozen decision.")
        for source,digest in rec.get("code_sha256",{}).items():
            if sha(Path(__file__).with_name(source))!=digest:
                p.error(f"Source changed after the decision: {source}.")
    top=Path(__file__).resolve().parents[2]
    job=a.root/"jobs"/a.name
    if (a.root/a.name).exists() or job.exists() or (a.root/"leases"/(a.name+".json")).exists():
        p.error("Use a fresh serving experiment identifier.")
    port=cases[0]["suite_base_port"]
    base=f"{__package__}.{('tp_suite' if tp else 'suite')}"
    python=[str(a.native_python),"-B","-m",base]
    shared=["--model",str(a.model),"--prm",str(a.verifier_model),
            "--manifests",str(a.root/"workloads"),"--suite",str(a.suite)]
    placement=["--root",str(a.root/a.name),"--gpus",a.gpus,"--port",str(port)]
    if tp:
        command=[*python,*shared,*placement]
        preflight=[*command,"--preflight"]
    else:
        command=[*python,"launch",*shared,*placement]
        preflight=[*python,"preflight",*shared]
    subprocess.run(preflight,check=True,cwd=top)
    if a.preflight_only:
        return
    previous=top/"poc_flashvep/pdv_dense_motivation"
    scope=[sys.executable,"-B",str(previous/"gpu_scope.py"),"--base",str(a.shared_base),
           "--registry",str(a.root/"gpu_locks"),"--receipt",str(a.root/"leases"/(a.name+".json")),
           "--gpus",a.gpus,"--wait",str(a.wait),"--after-burner"]
    for name in a.after:
        if "/" in name or name in ("",".",".."):
            p.error("Provide a run ID for each preceding receipt.")
        scope+=["--after-receipt",str(a.root/"leases"/(name+".json"))]
    scoped=[*scope,"--","taskset","-c",a.affinity,*command]
    subprocess.run([sys.executable,"-B","-m","poc_flashvep.pdv_dense_motivation.detach",
                    "--job",str(job),"--cwd",str(top),"--",*scoped],check=True,cwd=top)
    save(job/"deployment_identity.json",dict(run=a.name,pair=a.pair,physical_gpus=gpus,
        suite=str(a.suite),suite_sha256=sha(a.suite),seal=str(a.seal) if a.seal else None,
        seal_sha256=sha(a.seal) if a.seal else None,native_command=command))


if __name__=="__main__":
    main()
