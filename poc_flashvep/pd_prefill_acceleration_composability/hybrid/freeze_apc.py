"""Freeze a controlled repeated-prefix workload for native hybrid APC."""

import argparse
import hashlib
import json
from pathlib import Path

from .freeze import digest


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base = json.loads(args.source.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    # The serving trace is the base trace. Only the prompt workload is replaced.
    # Seed both Agg replicas with the same prefix before the measured window.
    doc = base["rows"][0]
    prefix = doc["prompt"]

    def new_turn(row, index):
        turn = f"\n\nFor review turn {index + 1}, summarize the text using its own wording.\n"
        tokens = prefix + tokenizer.encode(turn, add_special_tokens=False)
        return {**row, "prompt": tokens, "prompt_sha256": digest(json.dumps(tokens, separators=(",", ":")).encode()),
                "source_context_sha256": doc["source_context_sha256"], "source_doc_id": doc["source_doc_id"],
                "source_index": doc["source_index"]}

    warmups = [new_turn(row, len(base["rows"]) + i) for i, row in enumerate(base["warmups"])]
    rows = [new_turn(row, i) for i, row in enumerate(base["rows"])]
    result = {**base, "schema": "track-a-repeated-prefix-v1",
              "base_manifest_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
              "context_policy": "The same original document excerpt and a unique synthetic review suffix for every request.",
              "shared_prefix_tokens": len(prefix), "source_prompt_sha256": doc["prompt_sha256"],
              "prompt_tokens": None, "warmups": warmups, "rows": rows}
    with args.output.open("x") as handle:
        json.dump(result, handle, separators=(",", ":"))
        handle.write("\n")
    print(f"{args.output}: {digest(args.output.read_bytes())}", flush=True)


if __name__ == "__main__":
    main()
