"""Freeze input-only LongBench banks before collecting Phase XI outputs."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from unittest.mock import patch

from transformers import AutoTokenizer

from ..sd_pdv_motivation_discovery import prepare
from ..sd_pdv_motivation_discovery.config import TARGET_REPO, snapshot
from ..sd_pdv_phase7.common import digest, fingerprint, origin, read, stable_rank, write
from ..sd_pdv_phase7.history_builder import text_group
from ..sd_pdv_phase10.inputs import reserve_bank, reserved
from .routing import class_of


SHAPES = ("w1","w2","context512","w5","w4","w6")
MIX = ("context512","w2","w1","w5")


def repeated(groups, n, warm, seed, shift=False):
    """Use unique source documents for warm-up. Cycle measured sources only."""
    warm_rows = []
    stacks = {}
    for i, (name, rows) in enumerate(groups.items()):
        w = warm//len(groups) + int(i < warm % len(groups))
        warm_rows.extend(rows[:w])
        stacks[name] = rows[w:]
        if len(stacks[name])<8:
            raise ValueError("Too few independent measured source documents.")
    rng = Random(seed)
    positions = Counter()
    result = []
    labels = list(groups)
    for j in range(n):
        if len(groups)==1:
            cls = labels[0]
        elif shift and rng.random()<.72:
            cls = labels[min(3,4*j//n)]
        else:
            cls = rng.choice(labels)
        pool = stacks[cls]
        block, idx = divmod(positions[cls],len(pool))
        if idx==0:
            pool.sort(key=lambda r:stable_rank(seed+block,r["document_group"]))
        r = pool[idx]
        positions[cls] += 1
        result.append(r|dict(id=f"{r['id']}/xi-repeat-{j}",source=origin(r),
                             workload_class=class_of(r)))
    return warm_rows+result


def build(output, prior):
    old_banks=[*(prior/"new_inputs"/"banks").glob("*.json"),
               *(prior/"new_mixed_inputs"/"banks").glob("*.json"),
               prior/"dev_mix"/"mix.screen.json"]
    histories=[x for x in sorted(prior.glob("history*/history_receipt.json"))
               if "source_ids" in read(x)]
    blocked, known_hashes=reserved(histories,old_banks)
    histories_src=set(blocked)
    records=prepare.load_sources("holdout")+prepare.load_sources("screen")
    context={r[0]:text_group(r[3]) for r in records}
    exclude_text={context[s] for s in blocked if s in context}
    available=[r for r in records if context[r[0]] not in exclude_text]
    if len(available)<400:
        raise ValueError("Too few source documents outside the historical split.")
    tok=AutoTokenizer.from_pretrained(snapshot(TARGET_REPO),local_files_only=True)
    base_reference=read(prior/"new_inputs"/"banks"/"w6.confirm.json")
    reference=list({origin(r):r for r in base_reference["rows"]}.values())
    receipt={}
    seen_test={}
    with patch.dict(prepare.WORKLOADS,{"context512":(4096,512,3.5)}):
        for split,seed,total,warm in (("confirm",850641,3800,16),("screen",402831,256,16)):
            groups={}
            seen_text=set(exclude_text if split=="confirm" else seen_test.values())
            rowsource=available if split=="confirm" else records
            for i, shape in enumerate(SHAPES):
                candidates=list({context[r[0]]:r for r in reversed(rowsource)
                                 if context[r[0]] not in seen_text}.values())
                count=46 if split=="confirm" else 32
                chosen=reserve_bank(tok,candidates,shape,reference,set(),
                                    known_hashes if split=="confirm" else set(),
                                    warm,count,seed+i*401)
                for row in chosen:
                    # Preserve source IDs and detect duplicated source content.
                    row["document_group"]=context[origin(row)]
                    seen_text.add(row["document_group"])
                    if split=="confirm":
                        seen_test[origin(row)]=row["document_group"]
                groups[shape]=chosen
            folder=output/split
            for i,w in enumerate((*SHAPES,"mix","shift")):
                parts={k:groups[k] for k in MIX} if w in {"mix","shift"} else {w:groups[w]}
                n=total if w in {"w6","w2","mix"} else min(total,1560)
                rows=repeated(parts,n,warm,seed+i*997,shift=w=="shift")
                path=folder/f"{w}.{split}.json"
                write(path,dict(dataset=prepare.LONG,tokenizer=TARGET_REPO,workload=w,
                                split=split,rows=rows),compact=True)
                receipt[f"{split}:{w}"]=dict(bank=str(path),sha256=digest(path),n=n,warm=warm,
                    document_groups=sorted({r["document_group"] for r in rows[warm:]}),
                    sources=sorted({origin(r) for r in rows}),
                    class_mix=dict(Counter(class_of(r) for r in rows[warm:])))
    dev={s for key,row in receipt.items() if key.startswith("screen:") for s in row["sources"]}
    if set(seen_test)&(dev|histories_src):
        raise ValueError("A held-out source overlaps development or fitting.")
    write(output/"manifest.json",dict(banks=receipt,excluded_historical_sources=len(histories_src),
             test_source_content_fingerprints=seen_test,
             input_only=True, source_sha256=digest(Path(__file__)),
             history_sha256={str(path):digest(path) for path in histories}))
    print("Registered test documents",len(seen_test),"development documents",len(dev),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    cfg=p.parse_args()
    build(cfg.out,cfg.prior)


if __name__=="__main__":
    main()
