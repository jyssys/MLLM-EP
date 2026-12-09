"""Build Phase II prompts without padding and record the source split."""

import argparse
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

from ..pd_prefill_acceleration_composability.benchmark import prompt_hash
from ..sd_pdv_motivation_discovery import prepare as previous
from ..sd_pdv_motivation_discovery.config import TARGET_REPO, snapshot

ADDITIONAL = {
    "short_long": (512,1024,.45), "p16": (16384,64,.55), "p32": (32768,64,.38),
    "long_dv": (16384,512,.35), "medium_dv": (8192,512,.65),
    "balanced8": (8192,64,.85), "p32_qa": (32768,64,.38),
    "p32_short": (32768,64,.38),
}
SHARE = ("anon8231489123/ShareGPT_Vicuna_unfiltered", "192ab2185289094fc556ec8ce5ce1e8e587154ca")
MATH = ("DigitalLearningGmbH/MATH-lighteval", "0530c78699ea5e8eb5530600900e1f328b48acad")
SEED = 82307


def draw_natural(tok, n, excluded):
    import pyarrow.parquet as pq
    job = []
    path = snapshot(MATH, "datasets")/"data/test-00000-of-00001.parquet"
    rows = pq.read_table(path, columns=["problem"]).to_pylist()
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    for i in order:
        question = rows[i]["problem"]+"\nSolve the problem and show your reasoning."
        job.append((f"math-lighteval/test/{i}", "math", question, 384))
    path = snapshot(SHARE, "datasets")/"ShareGPT_V3_unfiltered_cleaned_split.json"
    with path.open() as stream:
        chat = json.load(stream)
    order = list(range(len(chat)))
    random.Random(SEED+1).shuffle(order)
    for i in order:
        first = chat[i].get("conversations", [{}])
        if not first or first[0].get("from") not in ("human", "user"):
            continue
        question = first[0].get("value")
        if question:
            job.append((f"sharegpt/{i}", "chat", question, 384))
    counts = {"math":0,"chat":0}
    result=[]
    for id_, family, question, cap in job:
        if id_ in excluded or counts[family] >= n:
            continue
        ids = tok.apply_chat_template([{"role":"user","content":question}], tokenize=True,
                                      add_generation_prompt=True, enable_thinking=False,
                                      return_dict=False)
        if not 80 <= len(ids) <= 3072:
            continue
        counts[family] += 1
        result.append(dict(id=id_,domain=family,source=id_,prompt=ids,source_input_tokens=len(ids),
                           prompt_sha256=prompt_hash(ids),output_tokens=cap,natural=True))
        if all(x>=n for x in counts.values()):
            break
    if not all(x>=n for x in counts.values()):
        raise ValueError(f"Not enough natural inputs: {counts}")
    random.Random(SEED+2).shuffle(result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--n",type=int,required=True)
    p.add_argument("--workloads",required=True)
    p.add_argument("--split",choices=("screen","holdout","confirm"),required=True)
    p.add_argument("--exclude",type=Path,action="append",default=[])
    p.add_argument("--domain-bands",action="store_true",
                   help="Build new fixed-length 1K/512 low and high calibration-domain cohorts")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    excluded=set()
    for path in a.exclude:
        for file in sorted(path.glob("*.json")):
            excluded.update(x["id"] for x in json.loads(file.read_text()).get("rows",()))
    tok=AutoTokenizer.from_pretrained(snapshot(TARGET_REPO),local_files_only=True)
    workloads=[name for name in a.workloads.split(",") if name]
    previous.WORKLOADS.update(ADDITIONAL)
    fixed=[name for name in workloads if name!="natural"]

    def emit(name, rows, sources):
        with (a.out/f"{name}.{a.split}.json").open("x") as stream:
            json.dump(dict(workload=name,split=a.split,dataset=sources,tokenizer=TARGET_REPO,
                           prompt_selection_seed=SEED,excluded_source_count=len(excluded),
                           rows=rows),stream,separators=(",",":"))
        print(name,len(rows),a.split,flush=True)

    if fixed or a.domain_bands:
        records=previous.load_sources("holdout")+previous.load_sources("screen")
        records=[r for r in records if r[0] not in excluded]
        random.Random(SEED).shuffle(records)
        standard=[name for name in fixed if name not in ("p32_qa","p32_short")]
        if standard:
            for name,rows in previous.pools(tok,records,a.n,standard).items():
                emit(name,rows,previous.LONG)
        if "p32_qa" in fixed:
            qa=previous.pools(tok,[r for r in records if r[1]=="long_qa"],a.n,["p32_qa"])
            emit("p32_qa",[row|{"natural":True} for row in qa["p32_qa"]],previous.LONG)
        if "p32_short" in fixed:
            qa=[(rid,family,"Give a short answer phrase without explanation.\n"+request,context)
                for rid,family,request,context in records if family=="long_qa"]
            prompts=previous.pools(tok,qa,a.n,["p32_short"])
            emit("p32_short",[row|{"natural":True} for row in prompts["p32_short"]],previous.LONG)
        if a.domain_bands:
            definitions=(("band_low",{"long_summary","code_completion"}),
                         ("band_high",{"long_qa","conversation_summary"}))
            for name,domains in definitions:
                band=previous.pools(tok,[r for r in records if r[1] in domains],a.n,["w4"])
                emit(name,band["w4"],previous.LONG)
    if "natural" in workloads:
        emit("natural",draw_natural(tok,(a.n+1)//2,excluded)[:a.n],[MATH,SHARE])


if __name__=="__main__":
    main()
