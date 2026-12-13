"""Build balanced mixed-length banks without using output observations."""

import argparse
from pathlib import Path

from ..sd_pdv_phase7.common import digest, fingerprint, origin, read, stable_rank, write


def mix(left,right,n,warm,seed):
    rows=[]
    seen=set()
    for prefix,b in enumerate((left,right)):
        items={origin(r):r for r in b if origin(r) not in seen}
        seen.update(items)
        ordered=sorted(items.values(),key=lambda r:stable_rank(seed+prefix,origin(r)))
        if len(ordered)<warm//2+8:
            raise ValueError("Each length class needs independent warm and measured documents.")
        rows.append(ordered)
    ready=[]
    available=[]
    for i,g in enumerate(rows):
        size=warm//2+(warm%2 if i==0 else 0)
        ready.extend(g[:size])
        available.append(g[size:])
    measured=[]
    block=0
    while len(measured)<n:
        pair=[sorted(g,key=lambda r:stable_rank(seed+101*(i+1)+block,origin(r)))
              for i,g in enumerate(available)]
        size=min(map(len,pair))
        for i in range(size):
            for j in range(2):
                r=pair[j][i]
                measured.append(r|dict(id=f"{r['id']}/x-mix-{block}",document_group=origin(r)))
        block+=1
    return ready+measured[:n], len({origin(r) for r in measured[:n]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("left","right","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--split",required=True,choices=("screen","confirm"))
    p.add_argument("--n",type=int,default=384)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--seed",type=int,default=871452)
    a=p.parse_args()
    source=[read(r) for r in (a.left,a.right)]
    rows,count=mix(*(r["rows"] for r in source),a.n,a.warm,a.seed)
    a.out.mkdir()
    dest=a.out/f"mix.{a.split}.json"
    write(dest,dict(dataset="LongBench controlled input/output classes",
        workload="mix",tokenizer=source[0]["tokenizer"],split=a.split,rows=rows),compact=True)
    write(a.out/"bank_manifest.json",dict(banks={"mix":dict(bank=str(dest),sha256=digest(dest),
        n=a.n,warm=a.warm,evaluation_documents=count,
        source_groups=sorted({fingerprint(origin(r)) for r in rows[a.warm:]}))},
        source_sha256={str(r):digest(r) for r in (a.left,a.right)},
        notes="Two input/output classes. No future serving outcome is used."))
    print("Mixed-bank evaluation documents:",count,flush=True)


if __name__=="__main__":
    main()
