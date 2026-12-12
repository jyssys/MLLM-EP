"""Build an interleaved workload from two existing length controls."""

import argparse
from pathlib import Path

from ..sd_pdv_phase7.common import digest, origin, read, stable_rank, write
from ..sd_pdv_phase7.history_builder import frozen_bank


def make(paths, split, excluded, out, n, warm, seed):
    blocked = {origin(r) for f in excluded for r in read(f)["rows"]}
    hashes={r["prompt_sha256"] for f in excluded for r in read(f)["rows"]}
    groups=[[r for r in read(path)["rows"] if origin(r) not in blocked and r["prompt_sha256"] not in hashes]
            for path in paths]
    for g in groups:
        g.sort(key=lambda r:stable_rank(seed,origin(r)))
    unique=[]
    for _ in range(2*min(map(len,groups))):
        group=groups[len(unique)%2]
        while group and (origin(group[-1]) in blocked or group[-1]["prompt_sha256"] in hashes):
            group.pop()
        if not group:
            break
        row=group.pop()
        unique.append(row | dict(document_group=origin(row)))
        blocked.add(origin(row))
        hashes.add(row["prompt_sha256"])
    if len(unique)<warm+16:
        raise ValueError("Too few unique documents remain after source and prompt deduplication.")
    intermediate=out/"unique"/f"w6.{split}.json"
    bank=out/f"w6.{split}.json"
    write(intermediate,dict(workload="w6",split=split,rows=unique,
          construction="Alternate two fixed output contracts. Reuse the original tokens.",
          dataset="Pinned Phase VIII controlled LongBench inputs"),compact=True)
    frozen_bank(intermediate,bank,n,warm,seed)
    write(out/"input_receipt.json",dict(bank=str(bank),bank_sha256=digest(bank),
        unique=len(unique),warm=warm,n=n,split=split,source_checksums={str(f):digest(f) for f in [*paths,*excluded]}))


def single(path, excluded, out, n, warm, seed):
    """Keep the controlled test's warm documents out of its measured rows."""
    bank=read(path)
    sources={origin(r) for f in excluded for r in read(f)["rows"]}
    hashes={r["prompt_sha256"] for f in excluded for r in read(f)["rows"]}
    unique={}
    for row in bank["rows"]:
        k=origin(row)
        if k not in sources and row["prompt_sha256"] not in hashes:
            unique.setdefault(k,row | dict(document_group=k))
    rows=sorted(unique.values(),key=lambda r:stable_rank(seed,r["document_group"]))
    if len(rows)<warm+16:
        raise ValueError("Too few unseen documents for independent warm and measured subsets.")
    parent=out/"unique"/f"{bank['workload']}.confirm.json"
    write(parent,bank | dict(rows=rows,construction="Reused held-out documents; no warm/test overlap."),
          compact=True)
    target=out/parent.name
    frozen_bank(parent,target,n,warm,seed)
    write(out/"input_receipt.json",dict(bank=str(target),bank_sha256=digest(target),warm=warm,n=n,
          unique_measured=len(rows)-warm,split="confirm",
          source_checksums={str(f):digest(f) for f in [path,*excluded]}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left",type=Path)
    p.add_argument("--right",type=Path)
    p.add_argument("--single",type=Path)
    p.add_argument("--replay-parent",type=Path)
    p.add_argument("--exclude",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=("screen","confirm"),required=True)
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--seed",type=int,default=654960)
    a=p.parse_args()
    if a.replay_parent and not (a.single or a.left or a.right or a.exclude) and a.split=="confirm":
        data=read(a.replay_parent)
        rows=data["rows"]
        if len({r["document_group"] for r in rows})!=len(rows):
            p.error("A replay parent must contain only unique documents.")
        target=a.out/f"{data['workload']}.confirm.json"
        frozen_bank(a.replay_parent,target,a.n,a.warm,a.seed)
        write(a.out/"input_receipt.json",dict(bank=str(target),bank_sha256=digest(target),
            parent_sha256=digest(a.replay_parent), n=a.n,warm=a.warm,seed=a.seed,
            distinct_measured_documents=len(rows)-a.warm,reuses_registered_test_documents=True))
    elif a.single and not (a.left or a.right or a.replay_parent) and a.split=="confirm":
        single(a.single,a.exclude,a.out,a.n,a.warm,a.seed)
    elif a.left and a.right and not (a.single or a.replay_parent):
        make([a.left,a.right],a.split,a.exclude,a.out,a.n,a.warm,a.seed)
    else:
        p.error("Use both mixed inputs or one previously held-out controlled bank.")


if __name__=="__main__":
    main()
