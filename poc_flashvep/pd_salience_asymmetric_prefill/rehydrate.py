"""Recreate Held80 byte-for-byte from the pinned public LongBench archive."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from ..pd_tts_salience_workload_reduction.serve import sha,write
from ..pd_tts_salience_workload_reduction.workloads import TEMPLATES, add_sample, vocab_set


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seal",type=Path,help="Write a compact receipt from a previously frozen raw manifest.")
    ap.add_argument("--archive",type=Path)
    ap.add_argument("--model",type=Path)
    ap.add_argument("--receipt",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.seal:
        raw=json.loads(a.seal.read_text())
        compact={**raw,"manifest_sha256":sha(a.seal)}
        compact["rows"]=[{k:v for k,v in r.items() if k not in ("prompt","answer","query_chunk_scores")}
                         for r in raw["rows"]]
        a.out.parent.mkdir(parents=True,exist_ok=True)
        write(a.out,compact)
        return
    if not (a.archive and a.model and a.receipt):
        ap.error("--archive --model --receipt are required for rehydration.")
    receipt=json.loads(a.receipt.read_text())
    if a.model.name!=receipt["model_revision"] or sha(a.model/"tokenizer.json")!=receipt["tokenizer_sha256"]:
        raise ValueError("Wrong checkpoint or tokenizer.")
    if sha(a.archive)!=receipt["sources"]["LongBench"]["sha256"]:
        raise ValueError("Wrong LongBench archive.")
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    docs={}
    with ZipFile(a.archive) as z:
        for task in sorted({r["task"] for r in receipt["rows"]}):
            with z.open(f"data/{task}.jsonl") as file:
                docs[task]=[json.loads(line) for line in file]
    rows=[]
    for meta in receipt["rows"]:
        task,index=meta["task"],meta["source_line"]
        raw=docs[task][index]
        context,query=raw["context"],raw["input"]
        if hashlib.sha256(context.encode()).hexdigest()!=meta["context_sha256"]:
            raise ValueError("Context provenance mismatch.")
        user=TEMPLATES[task].format(context=context,input=query)
        text=tok.apply_chat_template([dict(role="user",content=user)],tokenize=False,
                                     add_generation_prompt=True,enable_thinking=False)
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
        ids=enc["input_ids"]
        left=text.index(context)
        right=left+len(context)
        editable=[i for i,(s,e) in enumerate(enc["offset_mapping"]) if left<=s<e<=right]
        lo,hi=min(editable),max(editable)+1
        if [lo,hi]!=meta["context_span"]:
            raise ValueError("Chat boundary mismatch.")
        words=vocab_set(query)
        score=[len(vocab_set(tok.decode(ids[i:min(i+64,hi)]))&words) for i in range(lo,hi,64)]
        row=add_sample(dict(answer=raw["answers"]),ids,index,meta["output_tokens"],task,meta["source_id"])
        row.update(context_span=[lo,hi],context_sha256=meta["context_sha256"],query_chunk_scores=score,
                   source_line=index,at_s=meta["at_s"])
        if any(row[k]!=v for k,v in meta.items()):
            raise ValueError("Reconstruction differs from the frozen row.")
        rows.append(row)
    manifest={key:receipt[key] for key in ("scope","model_revision","tokenizer_sha256","sources",
                                          "seed","arrival_seed","nominal_req_s")}
    manifest["rows"]=rows
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,manifest)
    if sha(a.out)!=receipt["manifest_sha256"]:
        raise ValueError("The reconstructed JSON is not byte-identical.")
    print("MANIFEST_BYTE_IDENTICAL",sha(a.out),len(rows))


if __name__=="__main__":
    main()
