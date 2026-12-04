"""Record sizes and digests of large retained evidence without copying it."""
import argparse
import fnmatch
from pathlib import Path

from ..pd_tts_salience_workload_reduction.serve import sha,write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--include",action="append",required=True)
    a=p.parse_args()
    records=[]
    for file in sorted(a.root.rglob("*")):
        if file.is_file() and any(fnmatch.fnmatch(file.name,pattern) for pattern in a.include):
            records.append(dict(path=str(file.relative_to(a.root)),bytes=file.stat().st_size,sha256=sha(file)))
    write(a.out,dict(root=str(a.root.resolve()),artifacts=records))


if __name__=="__main__":
    main()
