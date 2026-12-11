"""Freeze length-controlled variants of the previous LongBench tokens."""

import argparse
import hashlib
import json
from pathlib import Path


def hash_tokens(tokens):
    return hashlib.sha256(json.dumps(tokens,separators=(",", ":")).encode()).hexdigest()


def make_cell(src, name, lengths, split="screen"):
    rows=[]
    for i,row in enumerate(src["rows"]):
        n,m=lengths(i)
        tokens=row["prompt"]
        if len(tokens) < n:
            raise ValueError(f"{name}: {row['id']} is shorter than the input contract.")
        # Retain the original template/question suffix. Do not add padding.
        keep = min(128,n)
        prefix = tokens if len(tokens)==n else tokens[:n-keep]+tokens[-keep:]
        rows.append(dict(row,prompt=prefix,prompt_sha256=hash_tokens(prefix),
                         source_prompt_sha256=hash_tokens(tokens),output_tokens=m,natural=False))
    return dict(dataset=src["dataset"],workload=name,split=split,rows=rows,
                construction="Prefix plus final 128 original IDs. Fixed output. No text padding.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("bank16","bank32","out"):
        p.add_argument("--"+flag,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    main=json.loads(a.bank16.read_bytes())
    long=json.loads(a.bank32.read_bytes())
    cells={}
    for n,m in [(1024,x) for x in (16,64,128,256,512,1024)]+[(x,64) for x in (4096,8192,16384)]:
        name=f"i{n//1024}k_o{m}"
        cells[name]=make_cell(main,name,lambda _,n=n,m=m:(n,m))
    cells["i32k_o64"]=make_cell(long,"i32k_o64",lambda _:(32768,64))
    cells["i16k_o16"]=make_cell(main,"i16k_o16",lambda _:(16384,16))
    cells["mixed"]=make_cell(main,"mixed",lambda i:((1024,64),(16384,128),
                                                     (1024,512),(16384,64))[i%4])
    index={}
    for name,value in cells.items():
        path=a.out/f"{name}.screen.json"
        data=json.dumps(value,separators=(",", ":")).encode()+b"\n"
        with path.open("xb") as stream:
            stream.write(data)
        index[name]=dict(sha256=hashlib.sha256(data).hexdigest(),
                         rows=len(value["rows"]),unique_sources=len({r["id"] for r in value["rows"]}),
                         shape=sorted({(len(r["prompt"]),r["output_tokens"]) for r in value["rows"]}))
    with (a.out/"fingerprints.json").open("x") as stream:
        json.dump(dict(cells=index,
                       sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (a.bank16,a.bank32)}),stream,indent=2)


if __name__=="__main__":
    main()
