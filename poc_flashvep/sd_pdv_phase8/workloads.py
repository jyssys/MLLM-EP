"""Build matched, length-controlled banks from pinned tokenized documents."""

import argparse
from pathlib import Path

from ..sd_pdv_phase6.workloads import hash_tokens
from ..sd_pdv_phase7.common import digest, origin, read, stable_rank, write


CELLS = {(i,512) for i in (1,4,8,16,32)} | {
    (8,o) for o in (64,128,256,1024)
} | {
    (i,o) for i in (16,32) for o in (64,256,1024)
} | {(1,1024),(4,64),(4,256),(4,1024)}


def document(row):
    return row.get("document_group") or origin(row)


def crop(row, tokens, output):
    full = row["prompt"]
    if len(full) < tokens:
        raise ValueError("Source document is shorter than the input contract.")
    keep = min(tokens//2, 512)
    prompt = full if len(full)==tokens else full[:tokens-keep]+full[-keep:]
    return dict(row, prompt=prompt, prompt_sha256=hash_tokens(prompt),
                source_prompt_sha256=hash_tokens(full), output_tokens=output,
                natural=False)


def bank_order(rows, split, seed):
    unique = {document(row):row for row in rows}
    ordered = sorted(unique.values(),key=lambda r:stable_rank(seed,document(r)))
    # Reserve distinct warm-up documents. Repeat only the evaluation documents
    # when the confirmation source has fewer than 128 distinct documents.
    warm = 12 if split=="screen" else 8
    if len(ordered) <= warm:
        raise ValueError("Source does not leave evaluation documents after warm-up.")
    test = ordered[warm:]
    n = max(len(test),160)
    return ordered[:warm]+[test[i%len(test)] for i in range(n)],warm


def build(disc, held, out, seed):
    sources = {"screen":disc,"confirm":held}
    data={key:read(path) for key,path in sources.items()}
    group={k:{document(r) for r in bank["rows"]} for k,bank in data.items()}
    ids={k:{origin(r) for r in bank["rows"]} for k,bank in data.items()}
    if group["screen"] & group["confirm"] or ids["screen"] & ids["confirm"]:
        raise ValueError("Discovery and confirmation source documents overlap.")
    notes=[]
    for tier,bank in data.items():
        order,warm = bank_order(bank["rows"],tier,seed)
        for i,o in sorted(CELLS):
            name=f"i{i}k_o{o}"
            dest=out/f"{name}.{tier}.json"
            rows=[crop(r,i*1024,o) for r in order]
            write(dest,dict(dataset=bank["dataset"],workload=name,split=tier,rows=rows,
                            construction="Fixed output. Keep input head and original last 512 token IDs. No padding."),compact=True)
            notes.append(dict(workload=name,split=tier,path=str(dest),sha256=digest(dest),
                              input_tokens=i*1024,output_tokens=o,warm_reserved=warm,
                              rows=len(rows),unique_eval_documents=len({document(r) for r in rows[warm:]})))
    receipt=dict(scope="SOURCE_GROUP_DISJOINT_PHASE8",seed=seed,
                 sources={t:dict(path=str(path),sha256=digest(path),groups=len(group[t]))
                          for t,path in sources.items()},entries=notes)
    write(out/"bank_receipt.json",receipt)
    print("Registered cells", len(notes), "source groups", {k:len(v) for k,v in group.items()},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("discovery","heldout","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--seed",type=int,default=881432)
    a=p.parse_args()
    if a.out.exists():
        p.error("Use a new bank directory.")
    build(a.discovery,a.heldout,a.out,a.seed)


if __name__=="__main__":
    main()
