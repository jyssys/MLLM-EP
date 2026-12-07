"""Audit the existing Native probes with an irreversible Successive Halving cut."""

import argparse
import json
from pathlib import Path
from time import time

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..evaluate import adjudicate
from ..portfolio import ranking


def read(path):
    return json.loads(path.read_text())


def select(choice):
    if choice["method"]!="halving":
        raise ValueError("Use actual Native Successive Halving probes.")
    attempts=choice["attempts"]
    if not attempts:
        return dict(picked=None, rung=None, final_keys=[])
    budgeted_rung=max(a["rung"] for a in attempts)
    final=[a["result"] for a in attempts if a["rung"]==budgeted_rung]
    ranked=ranking(final, normalize=True)
    return dict(picked=next((r["key"] for r in ranked if r["feasible"]),None),
                rung=budgeted_rung,final_keys=[r["key"] for r in final])


def register(root, study_file, family):
    study=read(study_file)
    h=study["profiles"]["halving"]
    source=root/h["job"]/"choice.json"
    lease=root/"leases"/(h["job"]+".json")
    t=read(lease)
    choice=read(source)
    if sha(Path(h["plan"]))!=h["plan_sha256"] or t["status"]!="COLLECTED" or t["gpus"]!=h["physical"]:
        raise ValueError("The measured profile identity changed.")
    target=root/"design"/f"{study['design']['pair']}_final_{family}.lock.json"
    proof=dict(original_choice=choice["picked"],strict_choice=select(choice),
               before_final_lock=not target.is_file(), epoch=time(), family=family,
               actual_reserved_gpu_s=(t["experiment_ended_epoch"]-t["started_epoch"])*len(t["gpus"]),
               scout_gpu_s=choice["scout_gpu_s"],cap_gpu_s=choice["cap_gpu_s"],
               paths={str(p):sha(p) for p in (lease,source,study_file,Path(h["plan"]))})
    return proof


def evaluate(registered, heldout, lock_file):
    data=read(heldout)
    seal=read(lock_file)
    if data["scope"]!="MEASURED_NATIVE_HELD_OUT" or data["sealed_sha256"]!=sha(lock_file):
        raise ValueError("Use the actual sealed Native outcome.")
    if any(sha(Path(p))!=h for p,h in registered["paths"].items()):
        raise ValueError("A Native profiling source changed.")
    prospective=registered["before_final_lock"] and registered["epoch"]<seal["epoch"]
    cells=[]
    for c in data["cells"]:
        if c["family"]!=registered["family"]:
            continue
        if (c["choices"].get("profile_halving")!=registered["original_choice"] or
                c["profiling"]["halving"]["profile_reserved_gpu_s"]!=registered["actual_reserved_gpu_s"] or
                c["profiling"]["halving"]["budget_gpu_s"]!=registered["cap_gpu_s"]):
            raise ValueError("The registered Halving probes and frozen profile charge do not match.")
        choices={"profile_halving":registered["original_choice"],
                 "profile_halving_strict":registered["strict_choice"]["picked"]}
        targets={f"{condition}_{metric}":adjudicate(choices,c["metrics"],metric=metric,quality=condition)
                 for condition in ("eligible","sustained_eligible")
                 for metric in ("goodput","goodput_registered")}
        cells.append(dict(experiment=c["experiment"],missing_layouts=c["missing_layouts"],results=targets,
            qualified={k:v["qualified_warm"] for k,v in c["metrics"].items()}))
    return dict(scope="SUPPLEMENTAL_NATIVE_EVALUATION_OF_SAME_HALVING_PROBES",
        registered_before_final_lock=prospective, comparisons=cells, heldout_sha256=sha(heldout),
        rule="Select only among candidates profiled at the last attempted fidelity. Never "
             "resurrect an eliminated short-cohort candidate. Keep the original decision in the primary.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    make=actions.add_parser("register")
    for k in ("root","study","out"):
        make.add_argument("--"+k,type=Path,required=True)
    make.add_argument("--family",required=True)
    score=actions.add_parser("evaluate")
    for k in ("registration","heldout","lock","out"):
        score.add_argument("--"+k,type=Path,required=True)
    args=parser.parse_args()
    r=(register(args.root,args.study,args.family) if args.action=="register" else
       evaluate(read(args.registration),args.heldout,args.lock))
    save(args.out,r)


if __name__=="__main__":
    main()
