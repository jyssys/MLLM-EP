"""Archive derived evidence and real run receipts without model or cache data."""
from argparse import ArgumentParser
import csv
from hashlib import file_digest
import json
from pathlib import Path
import shutil


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def keep(path):
    if path.suffix in {".log",".csv",".gz",".json",".jsonl",".nsys-rep"}:
        return not path.is_symlink()
    return False


def main():
    p=ArgumentParser(description=__doc__)
    for arg in ("source","root"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=False)
    entries=[]
    paths=[*a.source.joinpath("pdv").rglob("*"),*a.source.joinpath("grammar").rglob("*")]
    host=a.source/"environment.json"
    if host.is_file():
        paths.append(host)
    for path in sorted(paths):
        if not path.is_file() or not keep(path):
            continue
        relative=path.relative_to(a.source)
        goal=a.root/relative
        size=path.stat().st_size
        cap=(50 if path.suffix==".nsys-rep" else 20)*2**20
        duplicate=path.suffix==".csv" and path.with_name(path.name+".gz").is_file()
        value=dict(path=relative.as_posix(),bytes=size,sha256=checksum(path),
                   archived=size<=cap and not duplicate)
        if value["archived"]:
            goal.parent.mkdir(exist_ok=True,parents=True)
            shutil.copy2(path,goal)
            if checksum(goal)!=value["sha256"]:
                raise ValueError(f"Source was still being written: {path}")
        entries.append(value)
    with (a.root/"index.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=("path","bytes","sha256","archived"))
        w.writeheader()
        w.writerows(entries)
    with (a.root/"collection.json").open("x") as f:
        json.dump(dict(copied=sum(e["archived"] for e in entries),
                       local_only=[e for e in entries if not e["archived"]]),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
