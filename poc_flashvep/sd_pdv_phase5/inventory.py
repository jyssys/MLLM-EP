"""Record reservation costs and immutable result locations."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--analysis",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    leases=[]
    for f in sorted((a.root/"leases").glob("*.json")):
        receipt=load(f)
        start=receipt.get("started_epoch")
        end=receipt.get("ended_epoch")
        wall=end-start if start is not None and end is not None else 0
        leases.append(dict(scope=f.stem,gpus=",".join(map(str,receipt["gpus"])),
             physical_gpu_count=len(receipt["gpus"]),scope_status=receipt["status"],
             start_epoch=start,experiment_end_epoch=receipt.get("experiment_ended_epoch"),
             end_epoch=end,reserved_wall_s=wall,gpu_hours=wall*len(receipt["gpus"])/3600,
             recorded_exit_status=receipt.get("exit_status"),receipt=str(f)))
    if leases:
        with (a.out/"gpu_reservations.csv").open("x",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(leases[0]))
            writer.writeheader()
            writer.writerows(leases)
    with (a.out/"raw_receipts_sha256.tsv").open("x") as out:
        out.write("sha256\tbytes\tpath_relative_to_campaign_root\n")
        for folder in ("runs","plans","jobs","leases"):
            for f in sorted((a.root/folder).rglob("*")):
                if f.is_file() and not f.is_symlink():
                    out.write(f"{hash_file(f)}\t{f.stat().st_size}\t{f.relative_to(a.root)}\n")
    table=(a.analysis/"serving.csv")
    rows=[]
    if table.is_file():
        with table.open(newline="") as stream:
            rows=list(csv.DictReader(stream))
    gated=load(a.analysis/"correctness.json")
    physical=load(a.analysis/"physical.json")
    scopes={
        "reserved_gpu_hours":sum(x["gpu_hours"] for x in leases),
        "reservation_receipts":len(leases),
        "started_reservations":sum(row["start_epoch"] is not None for row in leases),
        "online_arms_with_receipts":len({(r["run"],r["layout"]) for r in rows}),
        "cohorts_including_correctness_and_observer":len(rows),
        "offered_generation_requests_excluding_warmup":sum(int(r["offered"]) for r in rows),
        "normal_completions_excluding_warmup":sum(int(r["completed"]) for r in rows),
        "paired_greedy_gates_passed":sum(x["passed"] for x in gated),
        "paired_greedy_gates_total":len(gated),
        "physical_profiles_qualified":sum(x["evidence"]=="QUALIFIED_PHYSICAL_PROFILE" for x in physical),
        "physical_profiles_with_analyzable_records":len(physical),
        "sum_of_gpu_seconds_excludes_approved_burner":True,
        "notes":"Lease cost includes startup, warm-up, runs, scoped drain and burner restart. "
                "Online receipt counts exclude upstream references and fixed-work replay.",
    }
    with (a.out/"evidence_counts.json").open("x") as stream:
        json.dump(scopes,stream,indent=2)
    print(json.dumps(scopes))


if __name__=="__main__":
    main()
