"""Produce a raw evidence index and actual GPU reservations."""

import argparse
from collections import Counter
import csv
from pathlib import Path

from ..sd_pdv_phase2.ledgers import leases, sha
from ..sd_pdv_phase2.review import read, write_csv, write_json


RUNTIME_FILES=("serve.py","runtime.py","scheduler.py","mailbox.py","thread_context.py",
               "draft_graph.py")


def source_receipts(root, pairs):
    current={name:sha(Path(__file__).with_name(name)) for name in RUNTIME_FILES}
    for row in pairs:
        path=root/"runs"/f'{row["lock"]}_{row["start"]}_sd'/"invocation.json"
        captured=read(path).get("source_sha256",{}) if path.is_file() else {}
        yield dict(lock=row["lock"],start=row["start"],scope=row["scope"],
                   source=str(path), matches_current_runtime=all(
                       captured.get(name)==digest for name,digest in current.items()),
                   mismatches={name:{"captured":captured.get(name),"published":digest}
                               for name,digest in current.items() if captured.get(name)!=digest})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    ledger=list(leases(a.root))
    write_csv(a.out/"reservations.csv",ledger)
    index=[]
    for name in ("heldout","runs","leases"):
        for file in sorted((a.root/name).rglob("*")):
            if file.is_file() and file.suffix in (".csv",".json",".jsonl",".log",".nsys-rep",".sqlite",".prom"):
                index.append(dict(path=str(file.relative_to(a.root)),
                                  bytes=file.stat().st_size,sha256=sha(file)))
    for path in sorted(a.root.glob("nsys_api_*")):
        if path.is_file():
            index.append(dict(path=path.name,bytes=path.stat().st_size,sha256=sha(path)))
    write_json(a.out/"raw_index.json",dict(root=str(a.root),files=index))

    receipts=Counter()
    for file in (a.root/"runs").glob("*/*/0*.json"):
        summary=read(file).get("summary")
        if summary:
            receipts["cohorts"]+=1
            receipts["offered"]+=summary["offered"]
            receipts["completed"]+=summary["completed"]
    with (a.analysis/"online.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    versions=list(source_receipts(a.root,read(a.analysis/"matched_starts.json")))
    write_json(a.out/"confirmatory_sources.json",versions)
    if any(not item["matches_current_runtime"] for item in versions
           if item["scope"] in ("CONFIRMATORY","SUSTAINED")):
        raise ValueError("A registered comparison does not match the published runtime")
    qualifier=Counter(row["evidence"] for row in read(a.analysis/"physical.json")["captures"])
    write_json(a.out/"campaign_counts.json",dict(
        startup_attempts=len(list((a.root/"runs").glob("*/*/plan.json"))),
        measured_primary_cohorts=len(rows),
        primary_offered=sum(int(r["offered"]) for r in rows),
        primary_completed=sum(int(r["completed"]) for r in rows),
        all_replay_receipts=dict(receipts),
        trace_evidence=dict(qualifier),
        lease_receipts=len(ledger),
        actual_reserved_GPU_hours=sum(row["reserved_gpu_hours"] or 0 for row in ledger),
        definition="Reservation ends with the experiment process. Burner time is excluded.",
    ))


if __name__=="__main__":
    main()
