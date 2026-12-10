"""Reject overlap with known prior prompt banks before a confirmatory run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def fingerprints(path):
    data=path.read_bytes()
    rows=json.loads(data)["rows"]
    return (len(rows),{r.get("source") or r["id"] for r in rows},
            {r["prompt_sha256"] for r in rows},sha256(data).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--prior-root",type=Path,required=True,action="append")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--filter-to",type=Path,
                   help="Before any serving, write a new pool without matching origins or token hashes.")
    a=p.parse_args()
    prior_sources,prior_prompts=set(),set()
    catalog=[]
    for root in a.prior_root:
        for f in sorted(root.glob("*/*.json")):
            if f.name.split(".")[-2] not in ("screen","holdout","confirm"):
                continue
            n,origins,prompts,digest=fingerprints(f)
            catalog.append(dict(path=str(f),n=n,sha256=digest))
            prior_sources.update(origins)
            prior_prompts.update(prompts)
    files=list(sorted(a.candidate.glob("*.confirm.json")))
    if not files or not catalog:
        raise ValueError("A holdout and a nonempty prior catalog are required.")
    if a.filter_to:
        a.filter_to.mkdir()
        filtered=[]
        for f in files:
            text=f.read_bytes()
            data=json.loads(text)
            kept=[]
            used_sources,used_prompts=set(prior_sources),set(prior_prompts)
            for r in data["rows"]:
                source,prompt=r.get("source") or r["id"],r["prompt_sha256"]
                if source in used_sources or prompt in used_prompts:
                    continue
                kept.append(r)
                used_sources.add(source)
                used_prompts.add(prompt)
            if len(kept)<144:
                raise RuntimeError("Need 16 warm and at least 128 measured independent prompts.")
            destination=a.filter_to/f.name
            with destination.open("x") as out:
                json.dump(data|dict(rows=kept,source_filter_manifest_sha256=sha256(text).hexdigest(),
                                  source_filter_removed=len(data["rows"])-len(kept)),
                          out,separators=(",",":"))
            filtered.append(destination)
        files=filtered
    report=[]
    pts=[]
    for f in files:
        n,origins,prompts,digest=fingerprints(f)
        pts.append((f.name,origins))
        report.append(dict(path=str(f),sha256=digest,n=n,distinct_sources=len(origins),
                           distinct_prompts=len(prompts),prior_source_overlap=len(origins&prior_sources),
                           prior_prompt_overlap=len(prompts&prior_prompts)))
    passed=all(r["n"]==r["distinct_sources"]==r["distinct_prompts"] and
               not r["prior_source_overlap"] and not r["prior_prompt_overlap"] for r in report)
    changes=[dict(a=left,b=right,shared_sources=len(x&y))
             for i,(left,x) in enumerate(pts) for right,y in pts[i+1:]]
    with a.out.open("x") as stream:
        json.dump(dict(passed=passed,previous=catalog,holdout=report,
                       cross_workload=changes),stream,indent=2)
    print("Holdout source and prompt audit:",passed,"previous banks:",len(catalog),
          "holdout banks:",len(report))
    if not passed:
        raise SystemExit(1)


if __name__=="__main__":
    main()
