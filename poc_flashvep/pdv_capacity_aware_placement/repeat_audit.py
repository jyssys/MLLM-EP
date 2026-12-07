"""Audit an exact Native qualification repeat without revising original regret."""

import argparse
import json
from pathlib import Path

from . import baselines, demand
from .evaluate import execution_ratio, latency_ratio, match_frozen, normalize, paired_results, problem_pairs
from .optimizer import save, sha


def layout_map(rows):
    result={}
    for r in rows:
        key,_=normalize(r)
        if key in result:
            raise ValueError(f"Repeated placement in one launch: {key}.")
        result[key]=r
    return result


def pair(arms,selected,reference,work):
    if selected not in arms or reference not in arms:
        return None
    r,b=arms[selected],arms[reference]
    c,t=(baselines.truth(x,work,b["accuracy"]) for x in (r,b))
    return dict(seed=r["seed"],startup=[r["startup_epoch"],b["startup_epoch"]],
        candidate_source=r["path"],reference_source=b["path"],
        candidate_eligible=c["eligible"],reference_eligible=t["eligible"],
        warm_pair_qualified=c["qualified_warm"] and t["qualified_warm"],
        same_layout=False,verified_counts=[r["verified"],b["verified"]],
        correct_counts=[r["correct"],b["correct"]],p95_ratio=latency_ratio(r,b,"final_ms","p95"),
        tpot_p95_ratio=latency_ratio(r,b,"tpot_ms","p95"),tbt_p99_ratio=latency_ratio(r,b,"tbt_ms","p99"),
        goodput_ratio=c["goodput"]/t["goodput"] if t["goodput"] else None,
        actual_work_ratios=execution_ratio(r,b),quality_pairs=problem_pairs(r,b))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","registered","original","repeat","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    reg=json.loads(a.registered.read_text())
    initial=reg["original_scope"]
    expected=a.registered.stem
    dest=a.root/"freeze"/initial.rsplit("_",1)[0]
    seal_path=dest/"frozen_receipt.json"
    suite_path=dest/(initial+".json")
    if (sha(seal_path)!=reg["original_seal_sha256"] or sha(suite_path)!=reg["original_suite_sha256"]
            or reg["retry_limit"]!=1 or reg["changed_settings"]):
        raise ValueError("The repeat must retain its single preregistered source and settings.")
    receipt=json.loads(seal_path.read_text())
    lease=json.loads((a.root/"leases"/(expected+".json")).read_text())
    command=lease["command"]
    if command[command.index("--suite")+1]!=str(suite_path) or lease["gpus"]!=reg["gpus"]:
        raise ValueError("The actual launch used a different suite or GPU set.")
    index=list(receipt["native_starts"]).index(initial)
    work=demand.Workload(**receipt["workload"])
    original=json.loads(a.original.read_text())["runs"]
    original={name:layout_map(r for r in original if r["experiment"]==name)
              for name in receipt["native_starts"]}
    repeat=layout_map(json.loads(a.repeat.read_text())["runs"])
    original_keys=set(original[initial])
    if not set(repeat)<=original_keys:
        raise ValueError("The repeat introduced a different layout.")
    fields=("settings","engine_limits","trace_key","manifest_sha256","generator_rev","verifier_rev")
    for k,r in repeat.items():
        if r["experiment"]!=expected or r["seed"]!=reg["seed"]:
            raise ValueError("The repeat used an unregistered experiment or seed.")
        match_frozen(r,receipt,index,str(seal_path))
        if any(r[f]!=original[initial][k][f] for f in fields):
            raise ValueError(f"The original and repeated inputs or runtime differ: {r['path']}.")
        if r["startup_epoch"]==original[initial][k]["startup_epoch"]:
            raise ValueError("Reused server start is not an independent restart.")
    selected,ref="pd/v:g1v1","pdv/pdv:g1v1"
    diagnostic=pair(original[initial],selected,ref,work)
    redo=pair(repeat,selected,ref,work)
    chosen={**original,initial:repeat}
    comparisons={(receipt["cell"]["name"],selected,ref):
        [x for x in (pair(arms,selected,ref,work) for arms in chosen.values()) if x]}
    # The original score still applies. A conditional comparison of qualified
    # starts does not retroactively make a failed deployment eligible.
    save(a.out,dict(scope="EXACT_QUALIFICATION_REPEAT_NOT_A_NEW_PLACEMENT_DECISION",
        registered_sha256=sha(a.registered),original_sha256=sha(a.original),repeat_sha256=sha(a.repeat),
        original_r2=diagnostic,repeated_r2=redo,missing_repeat_layouts=sorted(original_keys-set(repeat)),
        conditional_warm_qualified_pairs=paired_results(comparisons,warm_only=True),
        original_result_unchanged=reg["original_evaluation"]))


if __name__=="__main__":
    main()
