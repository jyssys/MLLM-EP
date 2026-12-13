"""Reserve new held-out source documents before any deployment decisions."""

import argparse
from pathlib import Path

from transformers import AutoTokenizer

from ..sd_pdv_motivation_discovery.config import TARGET_REPO, snapshot
from ..sd_pdv_motivation_discovery.prepare import LONG, load_sources, pools
from ..sd_pdv_phase7.common import digest, fingerprint, origin, read, stable_rank, write
from ..sd_pdv_phase7.history_builder import frozen_bank
from ..sd_pdv_phase9.inputs import stratified


def reserved(history, banks, splits=()):
    sources, prompts = set(), set()
    for p in history:
        r = read(p)
        sources.update(r["source_ids"])
        prompts.update(r["prompt_sha256"])
    for p in banks:
        for r in read(p)["rows"]:
            sources.add(origin(r))
            prompts.add(r["prompt_sha256"])
    for p in splits:
        for r in read(p)["entries"]:
            sources.update(r["sources"])
            prompts.update(r["prompt_sha256"])
    return sources, prompts


def reserve_bank(tok, records, workload, reference, blocked, hashes, warm, maximum, seed):
    eligible = [r for r in records if r[0] not in blocked]
    eligible.sort(key=lambda r:stable_rank(seed,r[0]))
    need = warm+maximum
    limit = min(len(eligible), max(3*need,100))
    while limit >= need:
        try:
            rows = pools(tok,eligible,limit,[workload])[workload]
            break
        except ValueError:
            limit = max(need, int(limit*.75)) if limit>need else need-1
    else:
        raise ValueError(f"Too few disjoint held-out sources for {workload}.")
    rows = [r for r in rows if r["prompt_sha256"] not in hashes]
    if len(rows)<need:
        raise ValueError(f"Too few disjoint prompt hashes for {workload}.")
    if workload=="w6":
        chosen = stratified(rows,[r for r in reference],need,seed)
    else:
        chosen=sorted(rows,key=lambda r:stable_rank(seed+1,origin(r)))[:need]
    for r in chosen:
        r["document_group"]=origin(r)
    return chosen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history",type=Path,action="append",required=True)
    p.add_argument("--bank",type=Path,action="append",default=[])
    p.add_argument("--split",type=Path,action="append",default=[])
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--workload",action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--documents",type=int,default=48)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--n",type=int,default=2304)
    p.add_argument("--seed",type=int,default=916633)
    a=p.parse_args()
    s,h=reserved(a.history,a.bank,a.split)
    history_count=len(s)
    store={}
    ref=list({origin(r):r for r in read(a.reference)["rows"]}.values())
    records=load_sources("holdout")+load_sources("screen")
    tok=AutoTokenizer.from_pretrained(snapshot(TARGET_REPO),local_files_only=True)
    for i,w in enumerate(a.workload or ["w6","w4"]):
        selected=reserve_bank(tok,records,w,ref,s,h,a.warm,a.documents,a.seed+i*1013)
        source=a.out/"unique"/f"{w}.confirm.json"
        dest=a.out/"banks"/f"{w}.confirm.json"
        write(source,dict(dataset=LONG,tokenizer=TARGET_REPO,workload=w,split="confirm",rows=selected),
              compact=True)
        frozen_bank(source,dest,a.n,a.warm,a.seed+i*3997)
        store[w]=dict(bank=str(dest),sha256=digest(dest),n=a.n,warm=a.warm,
                      evaluation_documents=len(selected)-a.warm,source_groups=[
                          fingerprint(origin(r)) for r in selected[a.warm:]])
        s.update(origin(r) for r in selected)
        h.update(r["prompt_sha256"] for r in selected)
    write(a.out/"bank_manifest.json",dict(banks=store,excluded_source_groups=history_count,
        input_sources={str(path):digest(path) for path in {*a.history,*a.bank,*a.split}},
        notes="This input-only receipt contains no output tokens, acceptance, or latency labels."))
    print({w:r["evaluation_documents"] for w,r in store.items()},flush=True)


if __name__=="__main__":
    main()
