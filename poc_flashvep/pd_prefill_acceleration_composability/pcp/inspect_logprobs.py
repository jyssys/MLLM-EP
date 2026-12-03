#!/usr/bin/env python3
"""Record Greedy top-5 log probabilities for a sequential, diagnostic trace."""
import argparse
import json
from pathlib import Path
import urllib.request


def request(url, payload):
    query = urllib.request.Request(f"{url}/v1/completions", json.dumps(payload).encode(),
                                   {"Content-Type": "application/json"})
    with urllib.request.urlopen(query, timeout=60) as response:
        return json.load(response)


def run(rows, name, agg, prefill, decode):
    evidence = []
    for index, row in enumerate(rows):
        query = dict(model=name, prompt=row["prompt"], temperature=0, top_p=1, seed=17,
                     max_tokens=row["output_tokens"], ignore_eos=not row.get("natural", False),
                     stream=False, return_token_ids=True, return_tokens_as_token_ids=True)
        if prefill:
            params = dict(do_remote_decode=True, do_remote_prefill=False, remote_engine_id=None,
                          remote_block_ids=None, remote_host=None, remote_port=None)
            prefilled = request(prefill[index % len(prefill)], query | {"max_tokens": 1, "kv_transfer_params": params})
            params = prefilled.get("kv_transfer_params")
            if not params or not params.get("do_remote_prefill") or not params.get("remote_block_ids"):
                raise RuntimeError(f"Missing usable KV handle for {row['id']}")
            query["kv_transfer_params"] = params
        emitters = agg or decode
        emitted = request(emitters[index % len(emitters)], query | {"logprobs": 5})
        answer = emitted["choices"][0]
        evidence.append(dict(id=row["id"], prompt_sha256=row["prompt_sha256"],
                             tokens=answer["token_ids"], logprobs=answer["logprobs"]))
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--agg", default="")
    parser.add_argument("--prefill", default="")
    parser.add_argument("--decode", default="")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    endpoints = [[part for part in string.split(",") if part] for string in (args.agg, args.prefill, args.decode)]
    rows = json.loads(args.manifest.read_text())["rows"]
    observations = run(rows, args.model, *endpoints)
    with args.output.open("x") as file:
        json.dump({"scope": "Sequential diagnostic; not online performance", "rows": observations}, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
