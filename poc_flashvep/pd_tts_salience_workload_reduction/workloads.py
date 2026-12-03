"""Freeze public benchmark prompts, labels and arrival traces."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import zipfile

from transformers import AutoTokenizer

from .serve import sha, write
from ..pd_prefill_acceleration_composability.benchmark import prompt_hash


SEED = 402610
ARRIVAL_SEED = 20717
TASKS = ("hotpotqa", "musique", "qasper", "2wikimqa")
TEMPLATES = {
    "hotpotqa": "Answer the question based on the given passages. Only give the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "qasper": 'You are given a scientific article and a question. Answer the question as concisely as you can. If the question cannot be answered based on the information in the article, write "unanswerable". If the question is a yes/no question, answer "yes" or "no". Do not output other words.\n\nArticle: {context}\n\nAnswer the question based on the above article.\n\nQuestion: {input}\nAnswer:',
}


def offsets(rows, rate, seed):
    rng = random.Random(seed)
    t = 0.0
    for i,row in enumerate(rows):
        if i and rate:
            t += rng.expovariate(rate)
        yield dict(row, at_s=t)


def manifest(args, rows, inputs, scope):
    return dict(scope=scope, model_revision=args.model.name, tokenizer_sha256=sha(args.model/"tokenizer.json"),
                sources=inputs, seed=SEED, arrival_seed=args.arrival_seed, nominal_req_s=args.qps,
                rows=list(offsets(rows, args.qps, args.arrival_seed)))


def add_sample(row, prompt, i, cap, task, source_id):
    digest = hashlib.sha256(f"{task}:{source_id}".encode()).hexdigest()
    return dict(id=f"{task}_{i:03}", source_id=source_id, task=task, prompt=prompt, prompt_sha256=prompt_hash(prompt),
                answer=row["answer"], input_tokens=len(prompt), output_tokens=cap,
                branch_seed=1 + int(digest[:12],16) % 900000000)


def reasoning(args, tok):
    math = [json.loads(line) for line in args.math.read_text().splitlines() if line.strip()]
    code = "import json,pyarrow.parquet as p,sys; print(json.dumps(p.read_table(sys.argv[1]).to_pylist()))"
    aime = json.loads(subprocess.check_output([args.parquet_python,"-B","-c",code,str(args.aime)],text=True))
    rng = random.Random(SEED)
    math_groups = {}
    for i,row in enumerate(math):
        row["source_id"] = str(row.get("unique_id", i))
        math_groups.setdefault(str(row["level"]),[]).append(row)
    for group in math_groups.values():
        rng.shuffle(group)
    ordered = []
    while any(math_groups.values()):
        for level in sorted(math_groups):
            if math_groups[level]:
                ordered.append(math_groups[level].pop())
    rng.shuffle(aime)
    a_per = args.count // 4
    m_per = args.count - a_per
    index = 1 if args.heldout else 0
    result = []
    for j,(task, pool, n) in enumerate((("math500",ordered,m_per),("aime24",aime,a_per))):
        for i,row in enumerate(pool[index*n:(index+1)*n], start=index*n):
            content = row["problem"] + "\n\nShow your reasoning. Put the final answer in \\boxed{}."
            prompt = tok.apply_chat_template([{"role":"user","content":content}], tokenize=True,
                                             add_generation_prompt=True, enable_thinking=True)
            if hasattr(prompt,"input_ids"):
                prompt = prompt.input_ids
            result.append(add_sample(row, prompt, i, args.cap, task,
                                     str(row.get("source_id",row.get("id",i)))))
    if len(result)!=args.count:
        raise ValueError("Requested cohort cannot be sampled without reuse.")
    rng.shuffle(result)
    inputs = {p.name:{"revision":rev,"sha256":sha(p)} for p,rev in (
        (args.math,args.math.parent.name), (args.aime,args.aime.parent.parent.name))}
    return manifest(args,result,inputs,"Natural-EOS reasoning. Length-capped observations are censored.")


def reasoning_control(args, tok):
    """Add real, unrelated QA document tokens before the original math question."""
    reason=json.loads(args.reason_source.read_text())
    docs=json.loads(args.document_source.read_text())
    if reason["tokenizer_sha256"]!=docs["tokenizer_sha256"] or reason["model_revision"]!=docs["model_revision"]:
        raise ValueError("The reasoning and document manifests must use the same tokenizer and model.")
    start=tok.encode("Background document (not required for the math problem):\n",add_special_tokens=False)
    end=tok.encode("\n\nSolve the following math problem independently:\n",add_special_tokens=False)
    header=tok.encode("<|im_start|>user\n",add_special_tokens=False)
    baseline=reason["rows"][args.skip:args.skip+args.count]
    documents=sorted(docs["rows"],key=lambda r:-int(r["context_span"][1]-r["context_span"][0]))
    documents=documents[args.skip:]
    if len(documents)<len(baseline) or not baseline:
        raise ValueError("The exact-length control needs a distinct eligible source document per request.")
    rows=[]
    for original,doc in zip(baseline,documents):
        lo,hi=doc["context_span"]
        original_prompt=original["prompt"]
        if original_prompt[:len(header)]!=header:
            raise ValueError("Unexpected chat boundary before the original user message.")
        fill=args.exact_length-len(original_prompt)-len(start)-len(end)
        if not 0<=fill<=hi-lo:
            raise ValueError("The selected document cannot fill the requested input length.")
        prompt=header+start+doc["prompt"][lo:lo+fill]+end+original_prompt[len(header):]
        rows.append({**original,"prompt":prompt,"prompt_sha256":prompt_hash(prompt),"input_tokens":len(prompt),
                     "output_tokens":args.cap,"source_document":doc["id"],"inserted_document_tokens":fill})
    return manifest(args,rows,{"reason_sha256":sha(args.reason_source),"document_sha256":sha(args.document_source)},
                    "CONTROLLED fixed output. An unrelated source document prefix expands a reasoning request. "
                    "Not natural reasoning quality or natural EOS evidence.")


def vocab_set(text):
    import re
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def qa(args, tok):
    ds = {}
    rng = random.Random(SEED)
    templates = json.loads(args.templates.read_text()) if args.templates else TEMPLATES
    seen_contexts=set()
    seen_ids=set()
    for path in args.exclude:
        old=json.loads(path.read_text())["rows"]
        seen_contexts.update(r["context_sha256"] for r in old)
        seen_ids.update(r["id"] for r in old)
    explicitly_held=bool(args.exclude)
    required=args.per_task if explicitly_held else args.per_task*2
    with zipfile.ZipFile(args.archive) as bundle:
        for task in TASKS:
            with bundle.open("data/"+task+".jsonl") as member:
                items = list(enumerate(json.loads(line) for line in member))
            rng.shuffle(items)
            selected = []
            for num,row in items:
                context, question = row["context"], row["input"]
                if not len(context)>args.min_input*2 or not question.strip():
                    continue
                context_sha=hashlib.sha256(context.encode()).hexdigest()
                if context_sha in seen_contexts or f"{task}_{num:03}" in seen_ids:
                    continue
                template = templates[task]
                content = template.format(context=context,input=question)
                raw = tok.apply_chat_template([{"role":"user","content":content}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                left = raw.index(context)
                right = left + len(context)
                enc = tok(raw, add_special_tokens=False, return_offsets_mapping=True)
                prompt = enc["input_ids"]
                if not args.min_input<=len(prompt)<=args.max_input:
                    continue
                editable = [idx for idx,(start,end) in enumerate(enc["offset_mapping"])
                            if left<=start<end<=right]
                if not editable or editable[-1]+1-editable[0]!=len(editable):
                    raise ValueError("Editable context must be contiguous.")
                l,r = editable[0],editable[-1]+1
                qwords = vocab_set(question)
                contain = [len(vocab_set(tok.decode(prompt[i:min(i+64,r)])) & qwords) for i in range(l,r,64)]
                identity = str(row.get("_id") or num)
                selected.append(dict(add_sample({"answer":row["answers"]},prompt,num,args.cap,task,identity),
                                     context_span=[l,r], context_sha256=context_sha,
                                     query_chunk_scores=contain, source_line=num))
                if explicitly_held:
                    seen_contexts.add(context_sha)
                if len(selected)==required:
                    break
            if len(selected)<required:
                raise ValueError(f"{task}: {len(selected)} eligible, need {required}.")
            ds[task]=selected
    result = []
    i = args.per_task if args.heldout and not explicitly_held else 0
    for group in ds.values():
        result.extend(group[i:i+args.per_task])
    rng.shuffle(result)
    inputs = {"LongBench":{"revision":args.archive.parent.name,"sha256":sha(args.archive)},
              "prompt_templates":{"source":str(args.templates) if args.templates else "embedded templates",
                                  "sha256":sha(args.templates) if args.templates else None},
              "excluded_prompt_and_context_manifests":[sha(p) for p in args.exclude]}
    return manifest(args,result,inputs,"Distinct real QA prompts. No repeats, padding, or context truncation. "
                    "Only token positions entirely inside the context are eligible for removal.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("reason","qa","reason-control"))
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--receipt",type=Path)
    parser.add_argument("--qps",type=float,required=True)
    parser.add_argument("--arrival-seed",type=int,default=ARRIVAL_SEED)
    parser.add_argument("--count",type=int,default=32)
    parser.add_argument("--skip",type=int,default=0)
    parser.add_argument("--cap",type=int,required=True)
    parser.add_argument("--heldout",action="store_true")
    parser.add_argument("--parquet-python",default="python3")
    parser.add_argument("--math",type=Path)
    parser.add_argument("--aime",type=Path)
    parser.add_argument("--reason-source",type=Path)
    parser.add_argument("--document-source",type=Path)
    parser.add_argument("--exact-length",type=int)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--exclude",type=Path,action="append",default=[])
    parser.add_argument("--templates",type=Path)
    parser.add_argument("--per-task",type=int,default=12)
    parser.add_argument("--min-input",type=int,default=4096)
    parser.add_argument("--max-input",type=int,default=32768)
    args=parser.parse_args()
    if args.qps<0 or args.cap<=0 or args.count<=0 or args.per_task<=0 or args.skip<0:
        parser.error("Invalid input, count or arrival settings.")
    tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    work = {"reason":reasoning,"qa":qa,"reason-control":reasoning_control}[args.kind](args,tok)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write(args.output,work)
    if args.receipt:
        args.receipt.parent.mkdir(parents=True,exist_ok=True)
        work["manifest_sha256"]=sha(args.output)
        for row in work["rows"]:
            for key in ("prompt","answer","query_chunk_scores"):
                row.pop(key,None)
        write(args.receipt,work)
    print(args.output,len(work["rows"]),flush=True)


if __name__=="__main__":
    main()
