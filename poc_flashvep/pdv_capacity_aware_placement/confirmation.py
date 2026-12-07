"""Repeat two sealed deployment choices and their aggregate control without refitting."""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean, median
from time import time

from . import baselines, demand
from .evaluate import interval, normalize, problem_pairs, quality_pairs
from .optimizer import save, sha


def read(path):
    return json.loads(path.read_text())


def seed_case(case,seed):
    out=deepcopy(case)
    for arm in out["arms"]:
        args=arm["args"]
        args[args.index("--arrival-seed")+1]=str(seed)
    return out


def freeze(source,out,path_prefix,supersedes=None):
    original=read(source)
    cell=original["cell"]
    first=next(iter(original["native_starts"]))
    if len(original["native_starts"])!=1 or cell["top_k"]<3:
        raise ValueError("Use a frozen first start with a matched three-budget replay.")
    choices=original["decisions"]["3"]
    level=str(original["primary_level"])
    selected=choices["replayed_methods"][level]
    b6=choices["baselines"]["B6_TriInferStyle"]
    if not all(x["replay_used"] for x in (selected,b6)):
        raise ValueError("Both selected policies must have used measured short trials.")
    base=("/".join("pdv" for _ in cell["gpus"]))+":g1v1"
    layouts={"aggregate":base,"primary":selected["choice"],"triinfer":b6["choice"]}
    names={key:key.replace("/","_").replace(":","_") for key in layouts.values()}
    main=original["native_starts"][first]
    templates={x["name"]:x for x in main["cases"]}
    if any(name not in templates for name in names.values()):
        raise ValueError("A selected layout is missing from the initial comparison.")
    sources={}
    for i,order in enumerate((("primary","triinfer","aggregate"),("triinfer","aggregate","primary")),2):
        seed=cell["seeds"][0]+(i-1)*187
        config=[seed_case(templates[names[k]],seed) for k in dict.fromkeys(layouts[x] for x in order)]
        # The suite launcher reads the single port declaration from the first arm.
        for case in config:
            case.pop("suite_base_port",None)
        config[0]["suite_base_port"]=main["cases"][0]["suite_base_port"]
        name=f"{path_prefix}_r{i}"
        sources[name]=dict(main,cases=config,seed=seed)
    result=dict(scope="PROSPECTIVE_FROZEN_CHOICE_CONFIRMATION_NOT_ALTERNATE_ORACLE",
                original=str(source),original_sha256=sha(source),first_start=first,cell=cell,
                native_starts=sources,workload=original["workload"],input_sha256=original["input_sha256"],
                code_sha256=original["code_sha256"],layouts=layouts,sealed_epoch=time(),
                limit="Reuse sealed choices. Independent server starts, one pair of fresh arrival seeds, "
                      "same question cohort. Only three layouts repeat. Do not add these to restricted oracle regret.")
    if supersedes is not None:
        previous=read(supersedes)
        if previous["original_sha256"]!=result["original_sha256"] or previous["layouts"]!=layouts or (
                previous["native_starts"].keys()!=sources.keys()):
            raise ValueError("The confirmation correction must retain the original design and layout choices.")
        result["supersedes"]=dict(path=str(supersedes),sha256=sha(supersedes),
            reason="Preflight correction before GPU reservation: attach the unchanged port to the reordered first arm.")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"confirmation.json",result)
    for name,config in sources.items():
        save(out/(name+".json"),config["cases"])


def warm_recheck(source,out,name):
    """Change only disjoint warm-up on two previously chosen 8-GPU layouts."""
    original=read(source)
    cell=deepcopy(original["cell"])
    if len(cell["gpus"])!=8 or len(original["native_starts"])!=1 or cell["warm_open_loop"]:
        raise ValueError("Use the single original 8-GPU validation with closed warm-up.")
    if cell.get("warm_manifest")!="cap_warm_load64":
        raise ValueError("The original disjoint 64-row warm cohort must be available.")
    if not name.startswith(cell["workload"]["pair"]+"_"):
        raise ValueError("The diagnostic needs a new name with the same model-pair prefix.")
    original_name,original_plan=next(iter(original["native_starts"].items()))
    plan=deepcopy(original_plan)
    plan["cases"]=[]
    decision=original["decisions"]["3"]
    a=decision["methods"][str(original["primary_level"])]["choice"]
    b=decision["baselines"]["B6_TriInferStyle"]["choice"]
    b7=decision["baselines"]["B7_Empirical"]
    if not (a and b and a!=b and b==b7.get("choice",b7.get("key"))):
        raise ValueError("The source must name two distinct choices with B6/B7 agreement.")
    for layout in (a,b):
        key=layout.replace("/","_").replace(":","_")
        case=deepcopy(next(r for r in original_plan["cases"] if r["name"]==key))
        case.pop("suite_base_port",None)
        for arm in case["arms"]:
            args=arm["args"]
            if arm["name"]!="matched_online" or "--warm-open-loop" in args:
                raise ValueError("Expected one native held-out arm with the original closed warm-up.")
            args[args.index("--warm")+1]="64"
            args[args.index("--warm-wave")+1]="8"
            args.append("--warm-open-loop")
        plan["cases"].append(case)
    plan["cases"][0]["suite_base_port"]=original_plan["cases"][0]["suite_base_port"]
    cell.update(warm=64,warm_open_loop=True)
    result=dict(scope="DIAGNOSTIC_WARM_PROTOCOL_RECHECK_NOT_PRIMARY",original=str(source),
                original_sha256=sha(source),original_start=original_name,cell=cell,
                input_sha256=original["input_sha256"],code_sha256=original["code_sha256"],
                native_starts={name:plan},choices={"a0":a,"b6_b7":b},sealed_epoch=time(),
                limit="A second warm protocol for both previously chosen layouts. Warm prompts are "
                      "disjoint from scored prompts. Same scored trace, policy, runtime and physical GPUs. "
                      "Does not replace original "
                      "eligibility, establish a clean 8-GPU oracle, or add an independent problem set.")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"confirmation.json",result)
    save(out/(name+".json"),plan["cases"])


def audit(chosen,root,reports,out):
    plan=read(chosen)
    source=Path(plan["original"])
    if sha(source)!=plan["original_sha256"]:
        raise ValueError("The primary held-out seal changed.")
    first=plan["first_start"]
    names=plan["native_starts"]
    work=demand.Workload(**plan["workload"])
    controls=plan["layouts"]
    by_start={}
    for f in reports:
        for row in read(f)["runs"]:
            name=row["experiment"]
            key,_=normalize(row)
            if (name==first or name in names) and key in controls.values():
                if row["expect_v"] is not True or row["manifest_sha256"]!=plan["input_sha256"]["manifest"]:
                    raise ValueError("A repeated native run changed verification or the held-out data.")
                if row["gpus"]!=plan["cell"]["gpus"] or demand.from_run(row,work.deadline)!=work:
                    raise ValueError("A repeated native run changed the workload or GPU scope.")
                by_start.setdefault(name,{})[key]=row
    quality_updates=[]
    records=[]
    missing=[]
    for name in (first,*names):
        got=by_start.get(name,{})
        if name in names:
            lease=root/"leases"/(name+".json")
            if not lease.is_file():
                missing.append(name)
                continue
            record=read(lease)
            if not record.get("started_epoch"):
                missing.append(name)
                continue
            receipt=read(root/"jobs"/name/"deployment_identity.json")
            if receipt["seal_sha256"]!=sha(chosen) or record["started_epoch"]<=plan["sealed_epoch"]:
                raise ValueError("The reservation does not match the prospective confirmation.")
            if any(row["seed"]!=names[name]["seed"] for row in got.values()):
                raise ValueError("The same registered arrival seed did not reach the Native clients.")
        if not set(controls.values())<=got.keys() or len({r["trace_key"] for r in got.values()})!=1:
            missing.append(name)
            continue
        agg=got[controls["aggregate"]]
        truth={k:baselines.truth(got[key],work,agg["accuracy"]) for k,key in controls.items()}
        records.append(dict(start=name,trace=agg["trace_key"],seed=agg["seed"],status=truth,
                            sources={k:got[key]["path"] for k,key in controls.items()}))
        for label in ("aggregate","triinfer"):
            a,b=got[controls["primary"]],got[controls[label]]
            x,y=truth["primary"],truth[label]
            if not (x["qualified_warm"] and y["qualified_warm"]):
                continue
            quality_updates.append(dict(control=label,case=label,experiment=name,
                eligible=x["eligible"] and y["eligible"],candidate_layout=controls["primary"],
                baseline_layout=controls[label],
                p95_ratio=x["p95_ms"]/y["p95_ms"] if x["p95_ms"] is not None and y["p95_ms"] else None,
                goodput_ratio=x["goodput"]/y["goodput"] if y["goodput"] else None,
                quality_pairs=problem_pairs(a,b)))
    totals={}
    for label in ("aggregate","triinfer"):
        rows=[x for x in quality_updates if x["control"]==label]
        if rows:
            ratios=[r["p95_ratio"] for r in rows if r["p95_ratio"] is not None]
            values=[r["goodput_ratio"] for r in rows if r["goodput_ratio"] is not None]
            by_problem=defaultdict(list)
            for row in rows:
                for key,delta in row["quality_pairs"].items():
                    by_problem[key].append(delta)
            totals[label]=dict(warm_pairs=len(rows),both_eligible=sum(x["eligible"] for x in rows),
                p95_ratios=ratios,goodput_ratios=values,
                p95_ratio_median=median(ratios) if ratios else None,
                goodput_ratio_median=median(values) if values else None,
                p95_ratio_ci95=interval(ratios,stat=median) if len(ratios)>1 else None,
                goodput_ratio_ci95=interval(values,stat=median) if len(values)>1 else None,
                quality=quality_pairs({key:mean(vals) for key,vals in by_problem.items()}))
    save(out,dict(scope=plan["scope"],seal_sha256=sha(chosen),records=records,missing=missing,paired=totals,
                  limit=plan["limit"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    ds=p.add_subparsers(dest="task",required=True)
    q=ds.add_parser("freeze")
    q.add_argument("--original",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True)
    q.add_argument("--prefix",required=True)
    q.add_argument("--supersedes",type=Path)
    q=ds.add_parser("warm-recheck")
    q.add_argument("--original",type=Path,required=True)
    q.add_argument("--out",type=Path,required=True)
    q.add_argument("--name",required=True)
    q=ds.add_parser("audit")
    for k in ("confirmation","root","out"):
        q.add_argument("--"+k,type=Path,required=True)
    q.add_argument("--runs",type=Path,action="append",required=True)
    a=p.parse_args()
    if a.task=="freeze":
        freeze(a.original,a.out,a.prefix,a.supersedes)
    elif a.task=="warm-recheck":
        warm_recheck(a.original,a.out,a.name)
    else:
        audit(a.confirmation,a.root,a.runs,a.out)


if __name__=="__main__":
    main()
