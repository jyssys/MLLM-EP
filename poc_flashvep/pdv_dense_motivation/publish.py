"""Publish exact receipts under a conservative Git payload budget."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil

from ..pdv_feedback_aware_placement.archive import verify
from ..pd_tts_salience_workload_reduction.serve import sha


RECEIPTS={"ready.json","closed.json","case.json","progress.json","client_sources.json",
          "environment.json","environment_final.json","receipt.json","interference.json",
          "profile_summary.json","scoring_profile.json","gpu_intervals.csv","clean_profile_clean.json",
          "physical.json","think_kernel_probe.json","gpm_summary.json","commands.json","score_probe.json","score_correctness.json","stdout.json",
          "runtime_identity.json","resource_watch.jsonl",
          "restore_ready.json","tuning.json","tuning_60.json","warm_jit.json",
          "frozen_suite.json","resume_suite.json"}
TOP={"workloads","review","gpu_locks","browser_cache"}


def eligible(root,src):
    rel=src.relative_to(root)
    return (rel.parts[0] not in TOP and not src.is_symlink() and
            (src.name in RECEIPTS or src.name.endswith(".json.gz")
            or src.suffix in {".log",".sqlite",".nsys-rep"}
            or (rel.parts[0] in ("leases","jobs") and src.suffix==".json")))


def order(path):
    group=path.parts[0]
    if group in ("leases","jobs") or len(path.parts)==1:
        return 0
    if group.startswith(("verify_","controlled_","control_vroute_","interference_",
                         "feedback_release_control_","m1_load512_","m1_scale","m5_four_gpu",
                         "m5_replica_resident_confirm","m5_full_two_v_held")):
        return 1
    if group.startswith(("profile_","physical_")):
        return 3
    return 2


def manifests(*dirs):
    results={}
    for root in dirs:
        for path in sorted(root.rglob("*.json")):
            d=json.loads(path.read_text())
            if "rows" not in d:
                continue
            results[root.parent.name+"/"+root.name+"/"+str(path.relative_to(root))]=dict(
                {k:v for k,v in d.items() if k!="rows"}, manifest_sha256=sha(path),
                rows=[{k:r[k] for k in ("id","question_sha256","source_row","seed","task","difficulty") if k in r}
                      for r in d["rows"]])
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest-dir",type=Path,action="append",default=[])
    p.add_argument("--figure-sources",type=Path,action="append",default=[],
                   help="Give raw sources in the final Figure CSV priority in the Git archive.")
    p.add_argument("--max-mib",type=int,default=620)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    root=a.root
    ledger=[]
    budget=a.max_mib*(2**20)
    spent=0
    figure_paths=set()
    for source in a.figure_sources:
        with source.open(newline="") as f:
            for row in csv.DictReader(f):
                figure_paths.update(row[k] for k in ("measured_source","trace","source","agg_trace","hybrid_trace")
                                    if row.get(k))

    def sort_key(src):
        rel=src.relative_to(root)
        small_receipt=src.name in RECEIPTS and src.stat().st_size<=2**20
        return (src.suffix in (".nsys-rep",".sqlite"),not small_receipt,
                str(rel) not in figure_paths,order(rel),str(rel))

    sources=sorted((x for x in root.rglob("*") if x.is_file() and eligible(root,x)),
                   key=sort_key)
    for src in sources:
        rel=src.relative_to(root)
        size=src.stat().st_size
        publish=None
        if src.suffix!=".sqlite" and size<=30*(2**20) and spent+size<=budget:
            output=a.out/(str(rel)+(".gz" if src.suffix==".log" else ""))
            output.parent.mkdir(parents=True,exist_ok=True)
            if src.suffix==".log":
                with src.open("rb") as fi,gzip.open(output,"xb") as fo:
                    shutil.copyfileobj(fi,fo)
            else:
                shutil.copy2(src,output)
            spent+=output.stat().st_size
            publish=str(output.relative_to(a.out))
        ledger.append(dict(path=str(rel),bytes=size,sha256=sha(src),published=publish))
    for name,value in (("raw_receipts",ledger),("dataset_manifests",manifests(*a.manifest_dir)),
                       ("archive_verification",verify(a.out,ledger))):
        (a.out/(name+".json")).write_text(json.dumps(value,ensure_ascii=False,indent=1))
    print(f"{spent:,} archive bytes; {sum(x['published'] is not None for x in ledger):,}/{len(ledger):,} files copied.")


if __name__=="__main__":
    main()
