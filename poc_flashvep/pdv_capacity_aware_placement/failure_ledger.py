"""Keep unstarted, failed, and diagnostic observations separate from Native policy losses."""

import argparse
import csv
import json
from pathlib import Path

from .budget import collect_leases
from .optimizer import save, sha


def book(root,runs):
    data=collect_leases(root)
    leases={r["scope"]:r for r in data["scopes"]}
    issues=[]
    for name,r in sorted(leases.items()):
        if r["status"]!="COLLECTED":
            issues.append(dict(origin="GPU_SCOPE",scope=name,state=r["status"],
                source=r["source"],reservation_s=r["reservation_s"],gpus=r["gpus"]))
    for file in sorted((root/"jobs").glob("*/spawn.json")):
        name=file.parent.name
        if name not in leases:
            issues.append(dict(origin="GPU_SCOPE",scope=name,state="NO_CLOSED_RESERVATION_RECEIPT",
                source=str(file.relative_to(root))))
    for file in sorted((root/"orchestration").glob("*/wait_spawn.json")):
        closed=file.with_name("wait_closed.json")
        if not closed.is_file():
            issues.append(dict(origin="PREREQUISITE_WATCHER",scope=file.parent.name,
                state="NO_TERMINAL_RECEIPT",source=str(file.relative_to(root))))
        elif (m:=json.loads(closed.read_text()))["status"]!=0:
            issues.append(dict(origin="PREREQUISITE_WATCHER",scope=file.parent.name,
                state="WATCHER_EXIT_NONZERO",returncode=m["status"],source=str(closed.relative_to(root)),
                transcript=str(closed.with_name("wait_transcript.log").relative_to(root))))
    for row in runs:
        scope=row["experiment"]
        warm=row["warm"]
        reasons=[]
        if not warm["qualified"]:
            reasons.append("WARM_COVERAGE_FAILED")
        if warm["jit_in_measurement"]:
            reasons.append("MEASUREMENT_SHAPE_JIT")
        elif not warm["shape_jit_qualified"]:
            reasons.append("MEASUREMENT_JIT_UNOBSERVED")
        if row["failed"]:
            reasons.append("FAILED_REQUESTS_INCLUDED")
        label=row["sustained"]["label"]
        if row["count"]>=512 and label!="STABLE_OBSERVED":
            reasons.append(label)
        for item in reasons:
            issues.append(dict(origin="INDEXED_NATIVE_ARM",scope=scope,case=row["case"],
                arm=row["arm"],state=item,source=row["path"],source_sha256=row["sha256"],
                offered=row["count"],failed=row["failed"],verified=row["verified"],
                warm_qualified=warm["qualified"] and warm["shape_jit_qualified"],
                jit_count=len(warm["jit_in_measurement"]),
                order=row["run_purpose"],gpus=row["gpus"]))
    return issues


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--runs",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows={}
    indices={}
    for file in a.runs:
        indices[str(file)]=sha(file)
        rows.update((r["path"],r) for r in json.loads(file.read_text())["runs"])
    entries=book(a.root,list(rows.values()))
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/"failure_ledger.json",dict(input_sha256=indices,entries=entries,
        limit="A scope without an ended receipt is never an observed failure. An ineligible or diagnostic Native "
              "observation is not silently promoted to a test of the research hypothesis."))
    with (a.out/"failure_ledger.csv").open("x",newline="") as f:
        fields=list(dict.fromkeys(k for r in entries for k in r))
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


if __name__=="__main__":
    main()
