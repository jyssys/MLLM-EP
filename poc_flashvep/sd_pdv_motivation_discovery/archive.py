"""Seal summaries and hash the full raw evidence at its original location."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import statistics


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--review",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    review=a.review or a.root/"review"
    files=set(a.root.glob("runs/**/*"))|set(a.root.glob("leases/*.json"))|set(
        a.root.glob("manifests/*.json"))|set(a.root.glob("mine*_probe.json"))|set(a.root.glob("sd_activity*.so"))
    with (a.out/"raw_evidence_manifest.csv").open("w") as stream:
        w=csv.writer(stream,lineterminator="\n")
        w.writerow(["path_under_raw_root","bytes","sha256"])
        for f in sorted(files):
            if f.is_file():
                w.writerow([f.relative_to(a.root),f.stat().st_size,sha(f)])
    for name in ("analysis.json","online.csv"):
        shutil.copy2(review/name,a.out/name)
    manifests=[]
    for path in sorted(((a.root/"manifests").glob("*.json"))):
        blob=json.loads(path.read_text())
        manifests.append({**{k:v for k,v in blob.items() if k!="rows"},
                          "file":path.name,"sha256":sha(path),"rows":[
                              {k:v for k,v in row.items() if k!="prompt"} for row in blob["rows"]]})
    (a.out/"prompt_fingerprints.json").write_text(json.dumps(manifests,indent=2)+"\n")
    leases=[]
    for path in sorted(a.root.glob("leases/*.json")):
        x=json.loads(path.read_text())
        start=x.get("started_epoch")
        end=x.get("experiment_ended_epoch")
        leases.append(dict(scope=path.stem,status=x["status"],gpus=x["gpus"],
                           reserved_gpu_s=None if None in (start,end) else (end-start)*len(x["gpus"]),
                           command=x["command"],receipt=x))
    (a.out/"leases.json").write_text(json.dumps(leases,indent=2)+"\n")
    traces=json.loads((review/"analysis.json").read_text())
    keys=("ttft_ms","tpot_ms","e2e_ms","burst_p99_ms","tok_s","goodput","slo_count")
    pairs=[]
    for w in ("w1","w4"):
        runs={}
        for r in traces["performance"]:
            if r["workload"]==w and r["arm"].startswith("eagle3_confirm_s"):
                runs.setdefault(r["arm"],{})[r["layout"]]=r
        complete=[(arm,x["agg"],x["pd"]) for arm,x in sorted(runs.items()) if set(x)=={"agg","pd"}]
        if complete:
            pairs.append(dict(workload=w,starts=len(complete),
                              medians={k:[statistics.median([x[i][k] for x in complete]) for i in (1,2)]
                                       for k in keys},
                              paired_changes={k:[x[2][k]/x[1][k]-1 for x in complete] for k in keys
                                              if all(x[1][k] for x in complete)}))
    (a.out/"paired_confirmation.json").write_text(json.dumps(pairs,indent=2)+"\n")
    for rel,name in (("runs/pd_interference/result.json","pd_interference_replay.json"),
                     ("mine_offline_probe.json","mine_offline_probe.json"),
                     ("burner_restoration.json","burner_restoration.json")):
        source=a.root/rel
        if source.exists():
            shutil.copy2(source,a.out/name)
    print(f"{len(leases)} closed reservations, {sum(r['reserved_gpu_s'] or 0 for r in leases)/3600:.3f} GPU-hours")


if __name__=="__main__":
    main()
