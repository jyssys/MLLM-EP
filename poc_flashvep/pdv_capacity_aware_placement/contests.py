"""Prepare small contest generalization cohorts and label historical overlap."""

import argparse
import json
from pathlib import Path

from ..pdv_feedback_aware_placement.workloads import convert, key, read
from .cohorts import load_rows, revised
from .optimizer import save, sha


REPO="math-ai/aime26"
REV="79037aebdb6580008fb960d17cb21fd3099083e3"
FILE="aime2026.jsonl"


def permitted_rows(files):
    for p in files:
        data=json.loads(p.read_text())
        rows=data.get("rows",[])
        if isinstance(rows,list):
            yield from (r for r in rows if r.get("question"))


def historical(name,files,out,k,seed):
    seen={}
    for r in permitted_rows(files):
        if r.get("answer") is not None:
            seen.setdefault(key(r["question"]),r)
    if not seen:
        return
    rows=revised(list(seen.values()),name,seed)
    save(out,dict(task=name,split="historical_diagnostic_only",independent_problems=len(rows),
                  source_manifests={str(p):sha(p) for p in files},rows=load_rows(rows,k,seed+1)))


def new_aime(source,previous,current,out):
    seen={key(x["question"]) for x in permitted_rows(previous+current)}
    rows=[]
    for i,r in enumerate(read(source)):
        q=key(r["problem"])
        if q in seen:
            continue
        seen.add(q)
        code=str(r["answer"])
        if not code.isdigit() or not 0<=int(code)<=999:
            raise ValueError("Unexpected AIME answer format.")
        rows.append(convert("aime26",r,i))
    if len(rows)<24:
        raise ValueError("Too few independently reserved questions after overlap screening.")
    rows=revised(rows,"aime26_hold",917723)
    meta=dict(task="aime26",split="final_reserved",repo=REPO,revision=REV,source_name=FILE,
              source_sha256=sha(source),independent_problems=len(rows),
              known_history_manifests={str(p):sha(p) for p in previous})
    save(out/"aime26_hold.json",dict(meta,rows=rows))
    save(out/"aime26_hold_load128.json",dict(meta,split="final_reserved_repeated_load",rows=load_rows(rows,128,917751)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--previous",type=Path,action="append",required=True)
    p.add_argument("--cache",type=Path,required=True)
    a=p.parse_args()
    from huggingface_hub import hf_hub_download
    path=Path(hf_hub_download(REPO,FILE,repo_type="dataset",revision=REV,cache_dir=a.cache))
    tree=sorted({p for directory in a.previous for p in directory.rglob("*.json")})
    new_aime(path,tree,sorted(a.out.glob("*.json")),a.out)
    patterns={"aime24_history":("aime24",),"aime25_history":("aime25i","aime25ii"),"amc23_history":("amc23",)}
    for j,(name,prefixes) in enumerate(patterns.items()):
        files=[d for d in tree if d.name.startswith(prefixes)]
        historical(name,files,a.out/(name+".json"),64,917800+j)


if __name__=="__main__":
    main()
