"""Freeze real-text LongBench deliveries without padding or publishing source text."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
import zipfile

from .benchmark import prompt_hash


MODEL = "Qwen/Qwen3-8B"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DATASET = "THUDM/LongBench"
DATASET_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
MEMBERS = ("gov_report", "narrativeqa", "qasper", "qmsum")
HEAD = "Read the source material before responding.\n\n"


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024**2):
            digest.update(block)
    return digest.hexdigest()


def source_rows(archive, members):
    with zipfile.ZipFile(archive) as bundle:
        for member in members:
            with bundle.open(f"data/{member}.jsonl") as source:
                for number, line in enumerate(source):
                    doc = json.loads(line)
                    yield {
                        "member": member, "line": number, "source_id": doc.get("_id"),
                        "context": doc["context"], "input": doc["input"],
                    }


def choose_docs(archive, encode, count, limit, shared_length, rng, members):
    options = [row for row in source_rows(archive, members) if len(row["context"]) > (limit - shared_length) * 2]
    rng.shuffle(options)
    result = deque()
    for row in options:
        prefix = encode(row["context"])
        query = encode("\n\nQuestion or task: " + (row["input"] or "Summarize this report.") + "\nAnswer:")
        if len(prefix) >= limit and len(query) + shared_length < limit:
            result.append((row, prefix, query))
        if len(result) == count:
            return result
    raise ValueError(f"Need {count} qualifying distinct documents, found {len(result)}")


def generate(args, model_path, archive):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    header = encode(HEAD)
    measured_count = args.count
    warmup_count = args.replicas
    fraction = args.shared_fraction
    prefix_size = int(args.input_tokens * fraction) // args.block * args.block if fraction else 0
    if prefix_size and prefix_size <= len(header):
        raise ValueError("Shared prefix must extend beyond the static instructions")
    corpus = choose_docs(archive, encode, measured_count + warmup_count + (1 if fraction else 0),
                         args.input_tokens, prefix_size, random.Random(args.seed), args.members.split(","))
    shared_source = None
    shared = header
    if fraction:
        row, ids, _ = corpus.popleft()
        shared_source = {key: row[key] for key in ("member", "line", "source_id")}
        shared = header + ids[:prefix_size - len(header)]

    def make_row(index, key):
        doc, ids, query = corpus.popleft()
        context_length = args.input_tokens - len(shared) - len(query)
        prompt = shared + ids[:context_length] + query
        if len(prompt) != args.input_tokens or context_length <= 0:
            raise ValueError("Actual text does not fit the specified length")
        return {
            "id": f"{key}{index:04d}", "prompt": prompt, "prompt_sha256": prompt_hash(prompt),
            "output_tokens": args.output_tokens, "natural": args.natural,
            "cache_salt": f"prefill-poc-{args.seed}-{args.arrival_seed}-{args.rate}-{prefix_size}-{args.output_tokens}",
            "source": {k: doc[k] for k in ("member", "line", "source_id")},
            "source_context_tokens_used": context_length,
        }

    warmups = [make_row(index, "w") for index in range(warmup_count)]
    arrival_rng = random.Random(args.arrival_seed)
    offset = 0.0
    rows = []
    for index in range(measured_count):
        row = make_row(index, "r")
        if index and args.rate > 0:
            offset += arrival_rng.expovariate(args.rate)
        row.update(at_s=offset)
        rows.append(row)
    return {
        "dataset": DATASET, "dataset_revision": DATASET_REVISION, "dataset_archive_sha256": sha_file(archive),
        "model": args.model_id, "model_revision": args.model_revision, "tokenizer_file_sha256": sha_file(model_path / "tokenizer.json"),
        "source_members": args.members, "content_seed": args.seed, "arrival_seed": args.arrival_seed,
        "nominal_req_s": args.rate if args.rate > 0 else None, "shared_prefix_tokens": prefix_size,
        "shared_source": shared_source, "input_tokens": args.input_tokens, "output_tokens": args.output_tokens,
        "evaluation_scope": "Physical load screening only. Use exact token-length excerpts of source contexts, "
                            "preserve the task text, and use no filler or padding. A fraction >0 adds one shared context excerpt. "
                            "These are not unmodified task-accuracy samples.",
        "rows": rows, "warmups": warmups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=MODEL)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--input", type=int, required=True, dest="input_tokens")
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--rate", type=float, required=True, help="Zero means an explicitly concurrent finite burst")
    parser.add_argument("--seed", type=int, default=22026)
    parser.add_argument("--arrival-seed", type=int, default=18002)
    parser.add_argument("--shared-fraction", type=float, default=0)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--members", default=",".join(MEMBERS))
    parser.add_argument("--natural", action="store_true")
    args = parser.parse_args()
    if not (args.input_tokens >= 128 and args.output_tokens >= 16 and args.count > 0 and args.rate >= 0
            and args.replicas >= 0 and 0 <= args.shared_fraction <= .9 and args.block > 0):
        parser.error("Invalid workload contract")
    value = generate(args, args.model_path.resolve(), args.archive.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        serialized = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        out.write(serialized)
    if args.receipt:
        for row in value["rows"] + value["warmups"]:
            del row["prompt"]
        value["frozen_manifest_sha256"] = hashlib.sha256(serialized).hexdigest()
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x") as out:
            json.dump(value, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
