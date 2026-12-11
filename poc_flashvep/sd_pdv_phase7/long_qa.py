"""Add grouped 16K/128 and 32K/64 inputs from a separate pinned source."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
from time import time

from .common import digest, origin, read, stable_rank, write
from .history_builder import assign, text_group


DATASET=("zai-org/LongBench-v2","2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9")
DATA_SHA="15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"


def build(source,base,out,seed):
    from transformers import AutoTokenizer
    from ..pd_prefill_acceleration_composability.benchmark import prompt_hash
    from ..sd_pdv_motivation_discovery.config import TARGET_REPO,snapshot
    from ..sd_pdv_motivation_discovery.prepare import load_sources

    if digest(source)!=DATA_SHA:
        raise ValueError("LongBench v2 data does not match the pinned receipt.")
    tok=AutoTokenizer.from_pretrained(snapshot(TARGET_REPO),local_files_only=True)
    old=load_sources("screen")+load_sources("holdout")
    reserved={text_group(item[3]) for item in old}
    records=defaultdict(list)
    marker="SDPDVPHASE7DOCUMENT"
    for row in read(source):
        ident="longbench_v2/"+row["_id"]
        body=re.sub(r"\A[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\n","",row["context"])
        group=text_group(body)
        if group not in reserved:
            records[group].append((ident,row,body))
    by_group={key:min(values,key=lambda x:stable_rank(seed,x[0])) for key,values in records.items()}
    side=assign([(g,r["domain"]+":"+r["length"]) for g,(_,r,_) in by_group.items()],seed)
    registered=[]
    notes={}
    for group,(ident,row,body) in sorted(by_group.items(),key=lambda x:stable_rank(seed+1,x[0])):
        question=row["question"]+"\n"+"\n".join(l+". "+row["choice_"+l] for l in "ABCD")
        request=("Answer the multiple-choice question using the document excerpt. "
                 "Give the choice letter and explain your choice briefly.\nDocument:\n"
                 +marker+"\nQuestion:\n"+question)
        rendered=tok.apply_chat_template([{"role":"user","content":request}],tokenize=False,
                                        add_generation_prompt=True,enable_thinking=False)
        left,right=(tok.encode(x,add_special_tokens=False) for x in rendered.split(marker))
        # Real text from both ends. This caps tokenization work on multi-MB
        # documents. It is a crop, not an exact accuracy reproduction.
        context=body if len(body)<=500000 else body[:250000]+body[-250000:]
        tokens=tok.encode(context,add_special_tokens=False)
        for name,length,cap,natural in (("w1",16384,128,False),("p32_short",32768,64,True)):
            keep=length-len(left)-len(right)
            if len(tokens)<keep or keep<2:
                continue
            cut=keep//2
            prompt=left+tokens[:cut]+tokens[-(keep-cut):]+right
            registered.append((side[group],name,dict(id=ident,source=ident,domain="long_qa",
                prompt=prompt,prompt_sha256=prompt_hash(prompt),document_group=group,
                output_tokens=cap,natural=natural,source_input_tokens=None)))
    pool=defaultdict(list)
    for s,name,row in registered:
        pool[s,name].append(row)
    prior=read(base)
    all_entries=prior["entries"].copy()
    previous={h for e in all_entries for h in e["prompt_sha256"]}
    for (s,name),rows in sorted(pool.items()):
        split="screen" if s=="fit" else "confirm"
        selected=[r for r in rows if r["prompt_sha256"] not in previous][:240]
        path=out/s/f"{name}.{split}.json"
        write(path,dict(dataset=DATASET,workload=name,split=split,rows=selected,
                        construction="Real source document head/tail crop. Question and options retained."),compact=True)
        all_entries.append(dict(tier=s,workload=name,file=str(path),sha256=digest(path),
                                count=len(selected), sources=[origin(r) for r in selected],
                                documents=[r["document_group"] for r in selected],
                                prompt_sha256=[r["prompt_sha256"] for r in selected]))
        notes[s+"/"+name]=len(selected)
    for key in ("sources","documents","prompt_sha256"):
        a={v for e in all_entries if e["tier"]=="fit" for v in e[key]}
        b={v for e in all_entries if e["tier"]=="test" for v in e[key]}
        if a&b:
            raise ValueError(f"Cross-split {key} overlap in the long workload.")
    n=sum(s=="test" for s in side.values())
    write(out/"split_manifest.json",prior | dict(
        entries=all_entries, epoch=time(),base_split_sha256=digest(base),
        long_qa=dict(dataset=DATASET,source_sha256=DATA_SHA, groups_fit=len(side)-n,
                     groups_test=n,bank_counts=notes,split_seed=seed)))
    print("Extended held-out input banks:",notes,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=774188)
    a=p.parse_args()
    build(a.source,a.base,a.out,a.seed)


if __name__=="__main__":
    main()
