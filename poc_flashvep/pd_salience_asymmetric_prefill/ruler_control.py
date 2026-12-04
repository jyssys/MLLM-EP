"""Prepare and evaluate the official RULER niah_single_1 length control."""
import argparse
import gzip
import json
import os
from pathlib import Path
import random
import statistics
import time

from ..pd_prefill_acceleration_composability.benchmark import prompt_hash
from ..pd_tts_salience_workload_reduction.serve import available, sha, write

RULER_REVISION = "db43f92ff634bbce1c33d1fb15858aec4bba509a"


def build(tokenizer, folder, lengths):
    rng = random.Random(862793)
    rows, files = [], {}
    for n in lengths:
        path = folder/str(n)/"niah_single_1/validation.jsonl"
        files[str(n)]=sha(path)
        samples=[json.loads(x) for x in path.read_text().splitlines()]
        if len(samples)!=16:
            raise ValueError("Missing a stock RULER case.")
        for sample in samples:
            text=sample["input"]+sample["answer_prefix"]
            left=text.index("\n")+1
            right=text.rindex("\nWhat is the special magic number")
            enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
            ids=enc["input_ids"]
            context=[i for i,(l,h) in enumerate(enc["offset_mapping"]) if l>=left and h<=right and h>l]
            rows.append(dict(id=f"niah_single_1_{n}_{sample['index']}",task="niah_single_1",
                             prompt=ids,input_tokens=len(ids),prompt_sha256=prompt_hash(ids),
                             answer=sample["outputs"],context_span=[min(context),max(context)+1],
                             output_tokens=128,nominal_length=n,branch_seed=rng.randrange(2**31),
                             source_index=sample["index"]))
    rng.shuffle(rows)
    at=0
    for i,row in enumerate(rows):
        if i:
            at+=rng.expovariate(2.)
        row["at_s"]=at
    return dict(source="NVIDIA RULER niah_single_1, official base template",revision=RULER_REVISION,
                generation_seed=226301,arrival_seed=862793,nominal_arrival_qps=2,
                input_sha256=files,rows=rows)


def evaluate(a,manifest):
    import torch
    from transformers import AutoTokenizer
    from .model import Dense, now, sync
    from .measure import scheduled_layers
    from .selectors import choose_spans
    from ..pd_tts_salience_workload_reduction.salience import Drafter, choose
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    m=Dense(a.model,"cuda:0")
    draft=Drafter(a.draft)
    records=[]
    for row in manifest["rows"]:
        if row["nominal_length"] not in a.lengths:
            continue
        t=now()
        raw=draft.score(row,8,0)
        cost=now()-t
        compressed=choose(row,.70,"span",raw["score"])
        non,_=choose_spans(row,128,.50,"bm25",tok)
        low=[j for lo,hi in non for j in range(lo,hi)]
        for arm,ids,pos,skip in (
            ("full", row["prompt"], None, False),
            ("late25", row["prompt"], None, True),
            ("sp70_compact",compressed["prompt"],None,False),
            ("sp70_positional",compressed["prompt"],compressed["kept_original_positions"],False),
        ):
            with torch.inference_mode(), torch.cuda.device(m.device):
                t=now()
                logits,kv=m.prefill(ids,row["output_tokens"],positions=pos,
                                    skip=set(scheduled_layers(36,.25,"late")) if skip else None,
                                    low_rows=low if skip else None)
                sync(m.device)
                prefill=now()-t
                out,_,finish=m.generate(logits,kv,len(ids),row["output_tokens"],first_position=len(row["prompt"]) if pos is not None else None)
                del logits,kv
            text=tok.decode(out,skip_special_tokens=True)
            score=statistics.mean(float(ref.lower() in text.lower()) for ref in row["answer"])
            records.append(dict(id=row["id"],arm=arm,nominal_length=row["nominal_length"],
                                full_tokens=len(row["prompt"]),target_tokens=len(ids),prefill_ms=prefill,
                                draft_ms=cost if arm.startswith("sp") else 0,ret=score,answer=text,
                                gold=row["answer"],stop=finish,output_ids=out))
        print(row["id"],[r["ret"] for r in records[-4:]],flush=True)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","evaluate"))
    p.add_argument("--model",required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--draft")
    p.add_argument("--gpu",type=int)
    p.add_argument("--lengths",type=int,nargs="+",default=[4096,8192,16384,32768])
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.mode=="prepare":
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
        value=build(tok,a.source,a.lengths)
        a.manifest.parent.mkdir(parents=True,exist_ok=True)
        write(a.manifest,value)
        print([(n,min(x["input_tokens"] for x in value["rows"] if x["nominal_length"]==n),
                max(x["input_tokens"] for x in value["rows"] if x["nominal_length"]==n)) for n in a.lengths])
        return
    uuid=available([a.gpu])[0]
    os.environ["CUDA_VISIBLE_DEVICES"]=uuid
    frozen=json.loads(a.manifest.read_text())
    t=time.time()
    records=evaluate(a,frozen)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.out,"xt",encoding="utf8") as f:
        json.dump(dict(scope="MEASURED_OFFLINE",model_revision=Path(a.model).name,
                       draft_revision=Path(a.draft).name,gpu_uuid=uuid,manifest_sha256=sha(a.manifest),
                       start_epoch=t,end_epoch=time.time(),records=records),f)


if __name__=="__main__":
    main()
