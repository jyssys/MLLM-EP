"""Sum experiment reservations and preserve sources without uploading model weights."""

import argparse
from hashlib import file_digest
from pathlib import Path

from ..sd_pdv_motivation_discovery.analyze import read
from .review import write_csv,write_json


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def leases(root):
    for path in sorted((root/"leases").glob("*.json")):
        value=read(path)
        end=value.get("experiment_ended_epoch")
        start=value.get("started_epoch")
        seconds=end-start if end and start else None
        yield dict(name=path.stem,gpus=",".join(map(str,value["gpus"])),
                   reservation_start_epoch=start, experiment_end_epoch=end,
                   burner_restored_epoch=value.get("ended_epoch"),elapsed_s=seconds,
                   reserved_gpu_hours=seconds*len(value["gpus"])/3600 if seconds is not None else None,
                   exit_status=value.get("exit_status"),status=value["status"],raw=str(path),
                   command=value.get("command"))


def evidence_index(root):
    selected=[]
    for dirname in ("manifests","holdout","transfer","p32_retry","high_dev","locks","runs","leases"):
        for path in sorted((root/dirname).rglob("*")):
            if not path.is_file() or path.suffix not in (".json",".jsonl",".csv",".log"):
                continue
            selected.append(dict(path=str(path.relative_to(root)),bytes=path.stat().st_size,
                                 sha256=sha(path)))
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--index",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=list(leases(a.root))
    write_csv(a.out/"reservations.csv",rows)
    write_json(a.out/"reservation_total.json",dict(
        experiment_gpu_hours=sum(x["reserved_gpu_hours"] or 0 for x in rows),
        measured_leases=sum(x["reserved_gpu_hours"] is not None for x in rows),
        receipts=len(rows),definition="From lease start to experiment end. Excludes burner restoration."))
    if a.index:
        write_json(a.out/"raw_index.json",dict(root=str(a.root),files=evidence_index(a.root)))


if __name__=="__main__":
    main()
