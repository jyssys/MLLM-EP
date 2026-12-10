"""Check source-level separation of Phase III confirmatory prompt pools."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ..sd_pdv_phase2.ledgers import sha
from ..sd_pdv_phase2.review import read,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heldout",type=Path,required=True)
    p.add_argument("--previous",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    previous=set()
    for folder in a.previous:
        for file in folder.glob("*.json"):
            previous.update(r["id"] for r in read(file).get("rows",[]))
    if not previous:
        raise ValueError("Cannot audit an empty development registry")
    results=[]
    sources={}
    for path in sorted(a.heldout.glob("*.confirm.json")):
        data=read(path)
        rows=data["rows"]
        ids={r["id"] for r in rows}
        tokens={r["prompt_sha256"] for r in rows}
        sources[path.stem]=ids
        results.append(dict(manifest=str(path),sha256=sha(path),offered_rows=len(rows),
                            unique_sources=len(ids),unique_prompt_hashes=len(tokens),
                            overlaps_with_previous_source_count=len(ids & previous),
                            domains=Counter(r["domain"] for r in rows),
                            previous_source_count=len(previous)))
    data=dict(manifests=results,source_overlap_between_phase_iii_workloads={
        x+" × "+y:len(xs & ys) for x,xs in sources.items() for y,ys in sources.items() if x<y
    })
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write_json(a.out,data)
    if not results or any(r["overlaps_with_previous_source_count"] for r in results):
        raise SystemExit("Prior development source found in a Phase III confirmation pool")


if __name__=="__main__":
    main()
