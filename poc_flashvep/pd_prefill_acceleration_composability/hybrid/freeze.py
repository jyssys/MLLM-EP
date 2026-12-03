"""Freeze exact token arrays from pinned LongBench documents."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from zipfile import ZipFile


REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"


def digest(value):
    return hashlib.sha256(value).hexdigest()


def freeze(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    kinds = ("gov_report", "narrativeqa") if args.member == "mixed" else (args.member,)
    leads = {kind: tokenizer.encode("Summarize the following " +
             ("government report" if kind == "gov_report" else "narrative excerpt") + ".\n\n",
             add_special_tokens=False) for kind in kinds}
    docs, sources = [], {}
    with ZipFile(args.source) as archive:
        for kind in kinds:
            member = f"data/{kind}.jsonl"
            data = archive.read(member)
            docs.extend((kind, i, json.loads(line)) for i, line in enumerate(data.splitlines()))
            sources[member] = digest(data)
    order = list(range(len(docs)))
    random.Random(args.seed).shuffle(order)
    rows = []
    seen = set()
    for index in order:
        kind, src_index, doc = docs[index]
        tokens = leads[kind] + tokenizer.encode(doc["context"], add_special_tokens=False)
        if len(tokens) < args.length:
            continue
        tokens = tokens[:args.length]
        prompt_hash = digest(json.dumps(tokens, separators=(",", ":")).encode())
        if prompt_hash in seen:
            continue
        seen.add(prompt_hash)
        rows.append(dict(id=f"{kind}_{src_index}", prompt=tokens, output_tokens=args.output_tokens,
                         prompt_sha256=prompt_hash, source_context_sha256=digest(doc["context"].encode()),
                         source_doc_id=doc.get("_id"), source_index=src_index))
        if len(rows) == args.requests + args.warmups:
            break
    if len(rows) != args.requests + args.warmups:
        raise ValueError(f"Only {len(rows)} distinct documents fit length {args.length}")
    warmups, rows = rows[:args.warmups], rows[args.warmups:]
    rng = random.Random(args.seed + 1)
    elapsed = 0.0
    for row in rows:
        row["at_s"] = elapsed
        elapsed += rng.expovariate(args.rate)
    provenance = dict(source_members=sources)
    if len(sources) == 1:
        (member, sha256), = sources.items()
        provenance = dict(source_member=member, source_member_sha256=sha256)
    artifact = dict(schema="track-a-longbench-v1", source="THUDM/LongBench", source_revision=REVISION,
                    **provenance, tokenizer_snapshot=str(args.model),
                    context_policy="Contiguous document excerpt after a fixed summarization instruction; no padding.",
                    shuffling_seed=args.seed, arrival_seed=args.seed + 1, offered_rps=args.rate,
                    prompt_tokens=args.length, output_tokens=args.output_tokens, rows=rows, warmups=warmups)
    with args.output.open("x") as handle:
        json.dump(artifact, handle, separators=(",", ":"))
        handle.write("\n")
    print(f"frozen {args.output}: sha256={digest(args.output.read_bytes())}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--member", default="gov_report", choices=("gov_report", "narrativeqa", "mixed"))
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if args.output_tokens < 16 or min(args.length, args.rate, args.requests) <= 0 or args.warmups < 0:
        parser.error("Check lengths, request counts, and positive offered rate")
    freeze(args)


if __name__ == "__main__":
    main()
