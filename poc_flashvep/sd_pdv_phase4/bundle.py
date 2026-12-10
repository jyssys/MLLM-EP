"""Preserve compact results in Git and index full raw evidence by SHA-256."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def copy_files(files, out):
    out.mkdir(parents=True,exist_ok=True)
    for source in sorted(files):
        if not source.is_file():
            raise FileNotFoundError(source)
        with (out/source.name).open("xb") as dest, source.open("rb") as src:
            shutil.copyfileobj(src,dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","review","physical","figures","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--receipt",type=Path,action="append",default=[],
                   help="Include an additional compact campaign receipt")
    args=p.parse_args()
    raw, out=args.raw.resolve(),args.out.resolve()
    if out==raw or raw in out.parents:
        p.error("The Git bundle must be separate from the raw archive")
    out.mkdir(parents=True)
    copy_files(args.review.glob("*.csv"),out/"tables")
    copy_files(args.review.glob("*.json"),out/"tables")
    copy_files(args.physical.glob("*.csv"),out/"physical")
    copy_files(args.physical.glob("*.json"),out/"physical")
    copy_files((f for f in args.figures.iterdir() if f.suffix in (".png",".pdf",".html")),
               out/"figures")
    copy_files((raw/"environment.json",raw/"manifest_audit.json",raw/"comparison_assembly.json",
                raw/"runtime_gates.json",*args.receipt),
               out/"receipts")
    copy_files((raw/"plans").glob("*.json"),out/"plans")
    copy_files((raw/"leases").glob("*.json"),out/"leases")
    paths=[]
    # Do not bundle model caches, raw prompts, or vLLM text responses.
    # Keep their raw-root paths available to the authorized operator.
    for directory in ("plans","leases","jobs","runs","heldout","development","pressure","pressure_long"):
        paths.extend(f for f in (raw/directory).rglob("*") if f.is_file() and not f.is_symlink())
    with (out/"raw_index.jsonl").open("x") as target:
        for path in sorted(paths):
            target.write(json.dumps(dict(path=str(path.relative_to(raw)),
                                         bytes=path.stat().st_size,sha256=sha(path)))+"\n")
    print(f"Indexed {len(paths)} files under {raw}")


if __name__=="__main__":
    main()
