"""Freeze disjoint reasoning prompts and keep the source IDs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import random

from ..pd_tts_salience_workload_reduction.serve import sha, write


def read_rows(gsm,math,aime):
    import pyarrow.parquet as parquet
    gsm_rows=parquet.read_table(gsm).to_pylist()
    aime_rows=parquet.read_table(aime).to_pylist()
    math_rows=[json.loads(line) for line in math.read_text().splitlines() if line]
    return {
        "gsm8k":[dict(id=f"gsm8k_{i}",task="gsm8k",question=x["question"],
                      answer=x["answer"].rsplit("####",1)[-1].strip(),reference=x["answer"])
                 for i,x in enumerate(gsm_rows)],
        "math500":[dict(id=f"math500_{i}",task="math500",question=x["problem"],answer=x["answer"],
                        reference=x["solution"],source_id=x.get("unique_id"))
                   for i,x in enumerate(math_rows)],
        "aime2024":[dict(id=f"aime2024_{x['id']}",task="aime2024",question=x["problem"],
                         answer=str(x["answer"]),reference=x["solution"])
                    for x in aime_rows],
    }


def freeze(pools, counts, offset, seed):
    rng=random.Random(seed)
    cohort=[]
    for task,count in zip(("gsm8k","math500","aime2024"),counts,strict=True):
        pool=pools[task].copy()
        rng.shuffle(pool)
        cohort.extend(pool[offset:offset+count])
        if len(pool[offset:offset+count])!=count:
            raise ValueError(f"Not enough prompts for {task}.")
    rng.shuffle(cohort)
    for r in cohort:
        r["seed"]=rng.randrange(100000,10**8)
    return cohort


def main():
    p=ArgumentParser(description=__doc__)
    for flag in ("gsm","math","aime","out"):
        p.add_argument("--"+flag,required=True,type=Path)
    p.add_argument("--counts",nargs=3,type=int,default=[16,12,4])
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--seed",type=int,default=701033)
    a=p.parse_args()
    rows=freeze(read_rows(a.gsm,a.math,a.aime),a.counts,a.offset,a.seed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,dict(seed=a.seed,offset=a.offset,counts=a.counts,rows=rows,
                     sources={
                         "gsm8k":{"sha256":sha(a.gsm),"revision":"740312add88f781978c0658806c59bc2815b9866"},
                         "math500":{"sha256":sha(a.math),"revision":"6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"},
                         "aime2024":{"sha256":sha(a.aime),"revision":"2fe88a2f1091d5048c0f36abc874fb997b3dd99a"},
                     }))


if __name__=="__main__":
    main()
