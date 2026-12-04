"""Freeze distinct exact-length prompts and reproducible open-loop arrivals."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def hash_prompt(ids):
    return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def make(length,output,n,rate,seed,arrival_seed):
    if not 16<=length<=131072 or not 2<=n<=512 or rate<=0:
        raise ValueError("Invalid fixed workload geometry.")
    prompts=random.Random(seed)
    arrivals=random.Random(arrival_seed)
    t=0.0
    rows=[]
    for i in range(n):
        ids=prompts.choices(range(1024,31536),k=length)
        if i:
            t+=arrivals.expovariate(rate)
        rows.append(dict(id=f"fixed-{seed}-{length}-{i:04d}",task="uniform_token_stress",
                         prompt=ids,prompt_sha256=hash_prompt(ids),input_tokens=length,
                         context_span=[32,length-32],output_tokens=output,
                         at_s=t,branch_seed=prompts.randrange(2**31)))
    if len({r["prompt_sha256"] for r in rows})!=n:
        raise ValueError("Duplicate prompt.")
    return dict(scope="synthetic exact-length capacity test; no task quality labels",
                source="Python Random.choices on fixed vocabulary interval",
                input_length=length,output_length=output,n=n,nominal_req_s=rate,
                seed=seed,arrival_seed=arrival_seed,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--length",type=int,required=True)
    p.add_argument("--output-tokens",type=int,default=16)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--rate",type=float,default=4.)
    p.add_argument("--seed",type=int,default=221307)
    p.add_argument("--arrival-seed",type=int,default=862793)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--receipt",type=Path)
    a=p.parse_args()
    manifest=make(a.length,a.output_tokens,a.n,a.rate,a.seed,a.arrival_seed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        json.dump(manifest,f,separators=(",",":"))
    if a.receipt:
        with a.out.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        override={**manifest,"manifest_sha256":digest}
        override["rows"]=[{k:v for k,v in row.items() if k!="prompt"} for row in manifest["rows"]]
        a.receipt.parent.mkdir(parents=True,exist_ok=True)
        with a.receipt.open("x") as f:
            json.dump(override,f,indent=2)
            f.write("\n")


if __name__=="__main__":
    main()
