"""Run correctness-gated, pre-registered fixed deployment sweeps."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from ..sd_pdv_phase7.common import digest, read, write
from .correctness import suite
from .selection import freeze
from .study import registration


def run(raw, contract, base, python, ready=False):
    design=read(contract)
    name=design["scope"]
    until=design["cutoff_epoch"]
    paths=[raw/"leases"/(n+".json") for n in design["after"]]
    # The serving launcher owns GPU reservation and burner restoration. This
    # task only waits for the prerequisite receipts on the CPU.
    while not all(p.is_file() for p in paths):
        if time()>=until-600:
            raise TimeoutError("A prerequisite scope did not finish before the candidate freeze.")
        sleep(15)
    if not ready:
        # Import the release version at the gate boundary. This is a CPU
        # transition. No lock or GPU experiment exists at this point.
        module=__package__+".stage"
        os.execv(sys.executable,[sys.executable,"-B","-m",module,*sys.argv[1:],"--ready"])
    receipts=suite(read(Path(design["gate_pairs"])))
    root=raw/"decision_receipts"/name
    root.mkdir(parents=True)
    registry=root/"worker_configuration_registry.json"
    write(registry,receipts)
    study=root/"study.json"
    cases=registration(raw,design["gpus"],design["method"],design["systems"],
                       design["workloads"],registry,Path(design["fit"]),design.get("suffix",""))
    for case in cases:
        grid=design.get("grid",{}).get(case["workload"])
        if grid:
            if not set(grid["sustained"])<=set(grid["qps"]):
                raise ValueError("Each sustained load must belong to the registered grid.")
            case.update(qps=grid["qps"],sustained=grid["sustained"])
        subsets={}
        for system,subwork in design.get("system_qps_subset",{}).items():
            sub=subwork.get(case["workload"])
            if sub is not None:
                if system not in case["systems"] or not sub or not set(sub)<=set(case["qps"]):
                    raise ValueError("A support arm uses a subset of the matched QPS grid.")
                subsets[system]=dict(qps=sub,sustained=[v for v in sub if v in case["sustained"]])
        if subsets:
            case["system_grids"]=subsets
    write(study,cases)
    out=raw/("sealed_"+name)
    freeze(raw,study,raw/"inputs",out)
    jobs=read(out/"heldout_commands.json")
    plan=raw/"plans"/(name+".json")
    if jobs:
        write(plan,dict(track="C",gpus=",".join(map(str,design["gpus"])),
                        cutoff_epoch=until,runs=jobs))
        subprocess.run([sys.executable,"-B","-m",__package__+".launch","--root",str(raw),
                        "--base",str(base),"--scope",name,"--python",str(python),
                        "--cpus",design["cpus"],*(arg for n in design["after"]
                                                  for arg in ("--after",n))],check=True)
    write(root/"stage_receipt.json",dict(input_sha256=digest(contract),registered=len(jobs),
                prerequisite_sha256={str(p):digest(p) for p in paths},
                sealed_sha256=digest(out/"selection_lock.json"),
                state="REGISTERED" if jobs else "NO_QUALIFIED_CONFIGURATION"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","contract","base","python"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--ready",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    run(a.raw,a.contract,a.base,a.python,a.ready)


if __name__=="__main__":
    main()
