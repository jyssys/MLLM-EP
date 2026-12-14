"""Record upstream execution separately from performance comparison."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import subprocess

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase10.external_eval import discover_failure, external, full_pair, replay_records


SYSTEMS={
    "MineDraft":("https://proceedings.mlr.press/v306/tang26w.html",
        "https://github.com/electron-shaders/MineDraft","HOLD_CORRECTNESS"),
    "StarSD":("https://arxiv.org/abs/2601.21622",
        "https://github.com/NICE-HKU/StarSD","HOLD_CORRECTNESS"),
    "SwiftSpec":("https://arxiv.org/abs/2506.11309",
        "https://github.com/ByteDance-Seed/SwiftSpec","HOLD_ENVIRONMENT"),
    "SPECTRE":("https://arxiv.org/abs/2605.08151",
        "https://github.com/sgl-project/sglang/pull/22272","HOLD_CORRECTNESS"),
}


def star_reference(raw, record):
    """Score the Phase XI StarSD arm without rewriting its registered name."""
    name=record["name"]
    root=raw/"runs"/name
    out=dict(run=name,system="StarSD",scope=record["scope"],raw=str(root),
             seq_mode="OFFICIAL_RUNTIME_REFERENCE",same_platform=False,
             exit_status=record.get("exit_status"))
    file=root/"reference_result.json"
    if not file.is_file():
        status="NOT_RUN" if "exit_status" not in record else "HOLD_ENVIRONMENT"
        return out|dict(evidence=status,failure=discover_failure(root)),None
    y=read(file)
    keys=("ar_exact","ar_checked","ar_contract","profile_window","offered",
          "completed","actual_gpus")
    exact=y.get("ar_exact")==y.get("ar_checked",0)>0 and y.get("ar_contract")=="same-target"
    status="OFFICIAL_CORRECTNESS_QUALIFIED" if exact else "REFERENCE_ONLY"
    out|={k:y.get(k) for k in keys}|dict(
        artifact_sha256=digest(file),evidence=status,
        correctness_status="OFFICIAL_CORRECTNESS_QUALIFIED" if exact else "HOLD_CORRECTNESS")
    return out,out|y|dict(evidence=status)


def revisions(previous):
    from hashlib import sha256
    for name,(paper,url,prior) in SYSTEMS.items():
        tree=previous/"upstream"/name
        def git(*args):
            return subprocess.check_output(["git","--no-optional-locks","-C",str(tree),*args])
        yield dict(system=name,paper=paper,official_source=url,
                   existing_environment=str(tree),
                   revision=git("rev-parse","HEAD").decode().strip(),
                   existing_patch_sha256=sha256(git("diff","--binary","HEAD")).hexdigest(),
                   license_filenames=sorted(p.name for p in tree.glob("LICENSE*")),
                   phase_x_status=prior,common_platform=False)


def official_scope_status(runs):
    """Do not count a time-reserve skip as an executed reference."""
    states={r["evidence"] for r in runs}-{"NOT_RUN"}
    if not states:
        return "NOT_RUN"
    if all(s.startswith("HOLD_") for s in states):
        return "HOLD_CORRECTNESS" if "HOLD_CORRECTNESS" in states else (
            next(iter(states)) if len(states)==1 else "HOLD_RUNTIME_OR_MEASUREMENT")
    return "REFERENCE_SCOPE_ONLY"


def matrix(raw, refs, serving, out):
    observed=defaultdict(list)
    for r in refs:
        if not r.get("scope") or r.get("role")=="ar":
            continue
        plan=raw/"plans"/(r["scope"]+".json")
        if plan.is_file():
            budget=len(read(plan)["gpus"].split(","))
            observed[r["system"],budget].append(dict(run=r["run"],evidence=r["evidence"]))
    matched=defaultdict(list)
    if serving:
        with (serving/"heldout_online_serving.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("evidence") in {"SCREENING_HELDOUT","SUSTAINED_HELDOUT"}:
                    matched[r["system"],int(r["budget"])].append(r["run"])
    keys={"Agg + TP":{2:"TP_AGG2",4:"TP_AGG4",8:"TP_AGG8"},
          "PV/D + TP":{3:"TP_PVD2",5:"TP_PVD4"},
          "Homogeneous P/DV":{n:"HOM" for n in (2,3,4,5,8)},
          "HSWA":{n:"H9" for n in (3,4,5,8)}}
    results=[]
    for system in (*SYSTEMS,*keys):
        for n in (2,3,4,5,8):
            if system in SYSTEMS:
                runs=observed[system,n]
                results.append(dict(system=system,gpus=n,evidence=official_scope_status(runs),
                                    same_contract=False,attempts=runs))
                continue
            supported=keys[system].get(n)
            runs=sorted(set(matched[supported,n]))
            if system=="Agg + TP" and n in {3,5}:
                scope="UNSUPPORTED"
            elif system=="HSWA" and n==2:
                scope="UNSUPPORTED_HETEROGENEOUS_K"
            elif not supported:
                scope="NOT_REQUESTED"
            else:
                scope="COMMON_PLATFORM_QUALIFIED" if runs else "NOT_RUN_OR_HELD"
            results.append(dict(system=system,gpus=n,evidence=scope,same_contract=bool(runs),attempts=runs))
    csv_write(out/"baseline_comparison_matrix.csv",results)


def analyze(raw,previous,out,serving=None):
    out.mkdir()
    receipts, refs=external(raw)
    launches={r["name"]:r for r in replay_records(raw)}
    for run in launches.values():
        if run["name"]=="official_xi_starsd":
            result, online=star_reference(raw,run)
            receipts.append(result)
            if online:
                refs.append(online)
    meta=list(revisions(previous))
    tests=raw/"runs"
    ar=[tests/name/"engine"/"result.json" for name in
        ("official_mine_xi_ar_eager_a","official_mine_xi_ar_eager_b")]
    control=None
    if all(p.is_file() for p in ar):
        control=full_pair(*(read(p)["rows"] for p in ar),
                          lambda r:(r["id"],r["prompt_sha256"])) | dict(
                              source_sha256={str(p):digest(p) for p in ar})
    for item in receipts:
        item.update(compare_to_native=False,
                    launch_state=launches.get(item["run"],{}).get("status"))
        if item["system"]=="MineDraft" and item.get("role")!="ar" and item.get("independent_ar_checks"):
            prior=item["evidence"]
            independent=[x for x in item["independent_ar_checks"] if x["same_graph_mode"]]
            if (len(independent)<2 or control is None
                    or control["status"]!="OFFICIAL_CORRECTNESS_QUALIFIED"
                    or any(x["status"]!="OFFICIAL_CORRECTNESS_QUALIFIED" for x in independent)):
                item["evidence"]="HOLD_CORRECTNESS" if independent else "REFERENCE_ONLY"
                item["original_reference_status"]=prior
    by_run={r["run"]:r for r in receipts}
    for row in refs:
        r=by_run[row["run"]]
        # Independent AR gates apply to the treatment, not the AR arms.
        if row["system"]=="MineDraft":
            row["evidence"]=r["evidence"]
        row["compare_to_native"]=False
    for r in meta:
        stage=[x for x in receipts if x["system"]==r["system"]]
        r["phase_xi_runs"]=[dict(run=x["run"],evidence=x["evidence"]) for x in stage]
        r["scope"]="Official or diagnostic reference; not a comparable Native Qwen3-8B serving arm."
        if not stage:
            receipts.append(dict(system=r["system"],evidence="NOT_RUN",prior_evidence=r["phase_x_status"]))
    write(out/"external_baseline_registry.json",dict(systems=meta,minedraft_ar_repeat=control))
    csv_write(out/"external_baseline_reproduction.csv",receipts)
    csv_write(out/"external_baseline_online_results.csv",refs or [{"evidence":"UNMEASURED"}])
    matrix(raw,receipts,serving,out)
    print("External reference attempts",len(by_run),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","previous","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--serving",type=Path)
    a=p.parse_args()
    analyze(a.raw,a.previous,a.out,a.serving)


if __name__=="__main__":
    main()
