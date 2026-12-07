"""Archive exact native receipts; hash any evidence too large for the Git payload."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import shutil

from ..pdv_dense_motivation.publish import RECEIPTS, manifests
from ..pdv_feedback_aware_placement.archive import verify
from .optimizer import sha, save


ALLOWED=RECEIPTS|{"capacity_client_sources.json","resource_watch_receipt.json",
                  "resource_watch_closed.json","resource_counters.jsonl","cohort_split_receipt.json","solver_receipt.json",
                  "replay_receipt.json","replay_suite.json","frozen_receipt.json",
                  "physical_control.json","physical.json","scoring_profile.json","think_kernel_probe.json",
                  "observer_brackets.csv","deployment_identity.json","snapshot_map.json",
                  "wait_spawn.json","wait_closed.json","supersedes_v14.json","native_burst_summary.json"}
MODEL_DIRS={"auto_core_solver","auto_broad_solver"}
MODEL_FILES={"development_bundle.json","development_evaluation.json","deployment_bundle.json",
             "solver_receipt.json","tuning.json"}
DIAGNOSTIC_FILES={"capacity_loadoff_ablation.json","capacity_loadoff_producer_counter.json",
                  "fasttts_official_diagnostic.json"}
FILE_LIMIT=30*2**20


def split_type(path):
    if path.suffix in (".sqlite",".nsys-rep"):
        return "PROFILER_RAW"
    if path.suffix in (".log",".jsonl"):
        return "LOG"
    if path.name.endswith(".json.gz"):
        return "RAW_TRACE"
    if path.name in ALLOWED or path.parts[0] in ("jobs","leases","freeze","design"):
        return "RECEIPT"
    return None


def archive(root,out,*,max_bytes,source_csv,derived=()):
    index=set()
    for table in source_csv:
        with table.open(newline="") as f:
            for rec in csv.DictReader(f):
                index.update(v for k,v in rec.items() if v and
                             k in ("source","source_a","source_b","trace","receipt","measured_source","path"))
    files=[]
    selected=set()
    for table in derived:
        resolved=table.resolve(strict=True)
        rel=resolved.relative_to(root.resolve())
        if rel.parts[0]!="review" or not resolved.is_file() or not (
                resolved.suffix in (".csv",".json") or resolved.name.endswith(".json.gz")):
            raise ValueError("A derived artifact must be a named local review table or JSON receipt.")
        selected.add(rel)
    def paths():
        for directory,subs,filenames in os.walk(root):
            current=Path(directory)
            if current==root:
                subs[:]=[x for x in subs if x not in {"gpu_locks","prior_fasttts"}]
            for name in filenames:
                yield current/name

    for src in paths():
        if not src.is_file() or src.is_symlink():
            continue
        rel=src.relative_to(root)
        if rel in selected:
            files.append(("DERIVED",rel,src.stat().st_size))
            continue
        if rel.parts[0]=="review":
            if ((len(rel.parts)==3 and rel.parts[1] in MODEL_DIRS and rel.name in MODEL_FILES) or
                    (len(rel.parts)==2 and rel.name in DIAGNOSTIC_FILES)):
                files.append(("RECEIPT",rel,src.stat().st_size))
            continue
        if rel.parts[0]=="gpu_locks" or (rel.parts[0]=="workloads" and rel.name not in ALLOWED):
            continue
        kind=split_type(rel)
        if kind:
            files.append((kind,rel,src.stat().st_size))
    def priority(item):
        kind,rel,size=item
        return (kind=="PROFILER_RAW",kind not in ("RECEIPT","DERIVED"),str(rel) not in index,
                not (rel.parts[0] in ("jobs","leases","review") or "_final_" in rel.parts[0]),
                kind=="LOG",str(rel))
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    copied=0
    for kind,rel,size in sorted(files,key=priority):
        src=root/rel
        published=None
        if src.suffix!=".sqlite" and size<=FILE_LIMIT and copied+size<=max_bytes:
            gz=src.suffix==".log"
            result=out/(str(rel)+(".gz" if gz else ""))
            result.parent.mkdir(parents=True,exist_ok=True)
            if gz:
                with src.open("rb") as a,gzip.open(result,"xb") as b:
                    shutil.copyfileobj(a,b)
            else:
                shutil.copy2(src,result)
            published=str(result.relative_to(out))
            copied+=result.stat().st_size
        records.append(dict(path=str(rel),kind=kind,bytes=size,sha256=sha(src),published=published))
    return records,copied


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--figure-csv",type=Path,action="append",default=[])
    p.add_argument("--derived",type=Path,action="append",default=[])
    p.add_argument("--max-mib",type=int,default=590)
    a=p.parse_args()
    records,spent=archive(a.root,a.out,max_bytes=a.max_mib*2**20,source_csv=a.figure_csv,derived=a.derived)
    report=verify(a.out,records)
    save(a.out/"raw_receipts.json",records)
    save(a.out/"dataset_manifests.json",manifests(a.root/"workloads"))
    save(a.out/"archive_verification.json",report)
    print(f"{spent:,} bytes in Git payload; {sum(x['published'] is not None for x in records)}/{len(records)} files.")


if __name__=="__main__":
    main()
