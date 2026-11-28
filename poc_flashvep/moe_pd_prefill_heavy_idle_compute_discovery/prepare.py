"""Freeze verbatim and controlled LongBench traces for pinned Qwen3 MoE."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

from ..pd_resource_complementary_parallelism.workload import SEED as CONTROL_SEED
from ..pd_resource_complementary_parallelism.workload import chat_boundary, raw_question, trace_rows, write


SEED = 20261129
CONTEXT = 32768


def digest(value):
    return sha256(value).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    source = args.source.read_bytes()
    roster = json.loads(source)["requests"]
    random.Random(SEED).shuffle(roster)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = [raw_question(item["prompt"]) for item in roster]
    body = [tokenizer(t, add_special_tokens=False, verbose=False).input_ids for t in text]
    boundary = chat_boundary(tokenizer)
    verified = [tokenizer(tokenizer.apply_chat_template([{"role": "user", "content": t}],
                          add_generation_prompt=True, tokenize=False, enable_thinking=False),
                          add_special_tokens=False, verbose=False).input_ids for t in text]
    receipts = {}

    def save(name, rows, regime, arrival_seed):
        path = root / (name + ".json")
        assert all(row["input_tokens"]+row["output_tokens"]<=CONTEXT for row in rows)
        write(path, {"requests": rows, "seed": arrival_seed, "roster_seed": SEED, "source_sha256": digest(source),
                     "template_sha256": boundary[-1], "nonthinking": True, "regime": regime})
        lengths = sorted(row["input_tokens"] for row in rows)
        receipts[name] = {"sha256": digest(path.read_bytes()), "count": len(rows), "regime": regime,
                          "min_input": lengths[0], "max_input": lengths[-1],
                          "extended": sum(row["corpus_extensions"] > 0 for row in rows),
                          "unique": len({r["input_sha256"] for r in rows})}

    for length in (4096, 8192, 16384, 24576, 32752):
        for output in (16, 32, 64, 128):
            if length+output > CONTEXT:
                continue
            frozen = list(trace_rows(roster, body, boundary, (length,), (output,), 128, 1.))
            for n in (8, 24, 64, 128):
                save(f"{length}x{output}-n{n}", frozen[:n], "length_controlled_longbench", CONTROL_SEED)

    def natural(low, high, count, output):
        rng = random.Random(SEED)
        start = 0.
        rows = []
        for item, tokens in zip(roster, verified, strict=True):
            if not low <= len(tokens) <= high:
                continue
            if rows:
                start += rng.expovariate(1.)
            rows.append({"request_id": item["request_id"], "source_id": item["request_id"],
                         "prompt_token_ids": tokens, "arrival_unit_s": start, "input_tokens": len(tokens),
                         "output_tokens": output, "corpus_extensions": 0,
                         "input_sha256": digest(json.dumps(tokens,separators=(",", ":")).encode())})
            if len(rows) == count:
                break
        return rows

    for label, lo, hi in (("natural",4096,CONTEXT-128),("long",8192,CONTEXT-128),
                          ("short",2048,8191)):
        for output in (16, 128):
            data = natural(lo,hi,64,output)
            for count in (8,24,64):
                if len(data)>=count:
                    save(f"{label}x{output}-n{count}",data[:count],"verbatim_longbench",SEED)
    write(root/"receipts.json", receipts)


if __name__ == "__main__":
    main()
