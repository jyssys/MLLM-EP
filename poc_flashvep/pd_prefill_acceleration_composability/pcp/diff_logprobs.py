#!/usr/bin/env python3
"""Compare first greedy divergences while the generated histories still match."""
import argparse
import json
from pathlib import Path


def compare(a, b):
    result = []
    for left, right in zip(a["rows"], b["rows"], strict=True):
        if (left["id"], left["prompt_sha256"]) != (right["id"], right["prompt_sha256"]):
            raise ValueError("Prompt identities do not match")
        row = {"id": left["id"], "identical": left["tokens"] == right["tokens"]}
        for step, (token_a, token_b) in enumerate(zip(left["tokens"], right["tokens"])):
            if token_a != token_b:
                a_key, b_key = f"token_id:{token_a}", f"token_id:{token_b}"
                a_lp = left["logprobs"]["top_logprobs"][step]
                b_lp = right["logprobs"]["top_logprobs"][step]
                row.update(step_0based=step, reference_token=token_a, target_token=token_b,
                           reference_logprobs={key: a_lp.get(key) for key in (a_key, b_key)},
                           target_logprobs={key: b_lp.get(key) for key in (a_key, b_key)},
                           reference_margin=a_lp[a_key] - a_lp[b_key] if b_key in a_lp else None,
                           target_margin=b_lp[b_key] - b_lp[a_key] if a_key in b_lp else None)
                break
        result.append(row)
    return {"scope": "Sequential forced-length diagnostic. Log-probability differences use identical generated "
                     "histories through the token before the divergence. Null margin means alternate token outside top-5.",
            "strict_matches": sum(row["identical"] for row in result), "requests": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = compare(json.loads(args.reference.read_text()), json.loads(args.target.read_text()))
    if args.output:
        with args.output.open("x") as file:
            json.dump(evidence, file, indent=2)
            file.write("\n")
    else:
        print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
