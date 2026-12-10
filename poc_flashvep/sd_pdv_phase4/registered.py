"""Translate registered GPU plans into explicit region comparison cohorts."""

import argparse
import json
from pathlib import Path

from ..sd_pdv_phase2.review import write_json


def field(args, name, default=None):
    return args[args.index(name)+1] if name in args else default


def declared(plans):
    entries={}
    for f in sorted(plans.glob("*.json")):
        plan=json.loads(f.read_text())
        for run in plan["runs"]:
            a=run["args"]
            objective=field(a,"--method")
            layouts=field(a,"--layouts")
            if (not layouts or not objective or objective=="ar" or
                    field(a,"--profile","none")!="none" or int(field(a,"--cap",0))
                    or "--correctness-only" in a):
                continue
            ids=layouts.split(",")
            if {"agg","pd","pv_d","pd_v"}<=set(ids):
                ids=[x for x in ids if x not in {"dynamic","fixed","pv_d2"}]
            name=run["name"]
            repeat=None
            if name.startswith(("confirm_dflash_s","confirm_eagle_long_s","eagle_long_pair45_s",
                                "dflash_ratio_holdout_s","dflash_pdv_ratio_target_s2",
                                "dflash_pdv_ratio_target_s3")):
                repeat=name.rsplit("_s",1)[0]
            elif name.startswith("dflash_recovery_repeat_s"):
                repeat="dflash_recovery_sustained"
            entries[name]=dict(name=name,runs=[name],layouts=ids,gpus=plan["gpus"],
                               plan=str(f),repeat_group=repeat,data_role=plan["data_role"])
    return entries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plans",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--admissions",type=Path)
    p.add_argument("--combine",type=Path)
    a=p.parse_args()
    entries=declared(a.plans)
    # Only repair an infrastructure arm that had no result. A duplicate
    # matched architecture would be rejected by the region assembler.
    repair="eagle_long_pair45_s3_pd_v_repair"
    if repair in entries:
        original=entries["eagle_long_pair45_s3"]
        item=entries.pop(repair)
        if original["gpus"]!=item["gpus"] or item["layouts"]!=["pd_v"]:
            raise ValueError("Repair changed the frozen held-out design")
        original["runs"].append(repair)
        original["repair_plan"]=item["plan"]
    combined=json.loads(a.combine.read_text()) if a.combine else []
    for cell in combined:
        members=[entries[member] for member in cell["runs"]]
        if len({m["gpus"] for m in members})!=1:
            raise ValueError("Cannot combine architecture arms from different physical devices")
        subset=cell.get("run_layouts",{})
        if set(subset)-set(cell["runs"]) or any(
                set(subset.get(g["name"],()))-set(g["layouts"]) for g in members):
            raise ValueError("Combined arm was not registered in its source run")
        layouts=[x for group in members for x in subset.get(group["name"],group["layouts"])]
        if len(layouts)!=len(set(layouts)):
            raise ValueError("A combined comparison must not include duplicate layouts")
        entries[cell["name"]]=dict(cell,layouts=layouts,gpus=members[0]["gpus"])
    if a.admissions:
        evidence=json.loads(a.admissions.read_text())
        for k,v in evidence.items():
            entries[k]["admitted"]=v["layouts"]
            entries[k]["correctness_source"]=v["source"]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write_json(a.out,list(entries.values()))


if __name__=="__main__":
    main()
