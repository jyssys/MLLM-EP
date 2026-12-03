"""Capture top-k scores on serial matched prompts without using their timing."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from ..benchmark import completion_body, count_leaves, prompt_hash
from .compare import first_difference


def complete(url, body):
    request = Request(f"{url}/v1/completions", json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as handle:
        return json.load(handle)


def capture(args):
    manifest = json.loads(args.manifest.read_text())
    agg = args.agg.split(",") if args.agg else None
    records = []
    for i, row in enumerate(manifest["rows"][:args.limit]):
        body = {**completion_body("qwen35_9b", row), "stream": False, "stream_options": None,
                "logprobs": 8, "return_tokens_as_token_ids": True}
        output = dict(id=row["id"], prompt_sha256=prompt_hash(row["prompt"]))
        if args.prefill:
            control = {**body, "logprobs": None, "max_tokens": 1,
                       "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False}}
            p = complete(args.prefill, control)
            kv = p.get("kv_transfer_params") or {}
            if not kv.get("do_remote_prefill") or not count_leaves(kv.get("remote_block_ids")):
                raise RuntimeError(f"Missing native handoff: {row['id']}")
            body["kv_transfer_params"] = kv
            output["p_internal_token_ids"] = p["choices"][0].get("token_ids")
        result = complete(agg[i % len(agg)] if agg else args.decode, body)
        choice = result["choices"][0]
        output.update(ids=choice["token_ids"], top=choice["logprobs"]["top_logprobs"], usage=result["usage"])
        if len(output["ids"]) != row["output_tokens"] or output["usage"]["prompt_tokens"] != len(row["prompt"]):
            raise RuntimeError(f"Unexpected token count: {row['id']}")
        records.append(output)
    return {"evidence": "CORRECTNESS_ONLY_SERIAL", "rows": records}


def compare_scores(agg, pd):
    records = []
    for a, d in zip(agg["rows"], pd["rows"], strict=True):
        if (a["id"], a["prompt_sha256"]) != (d["id"], d["prompt_sha256"]):
            raise ValueError("Unmatched input")
        difference = first_difference(a["ids"], d["ids"])
        values = []
        for i, (a_top, d_top) in enumerate(zip(a["top"], d["top"], strict=True)):
            if difference is not None and i > difference:
                break
            a_id, d_id = (f"token_id:{r['ids'][i]}" for r in (a, d))
            common = a_top.keys() & d_top.keys()
            error = max((abs(a_top[key] - d_top[key]) for key in common), default=None)
            values.append(dict(step=i + 1, shared_topk_count=len(common), max_topk_logprob_delta=error,
                               agg_id=a_id, pd_id=d_id,
                               agg_margin_at_pd_id=a_top[a_id] - a_top[d_id] if a_id in a_top and d_id in a_top else None,
                               pd_margin_at_agg_id=d_top[d_id] - d_top[a_id] if a_id in d_top and d_id in d_top else None))
        records.append(dict(id=a["id"], first_divergence=difference, aligned_history_scores=values))
    return {"evidence": "CORRECTNESS_ONLY_SERIAL", "exact_requests": sum(r["first_divergence"] is None for r in records),
            "requests": len(records), "rows": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--agg", default="")
    parser.add_argument("--prefill")
    parser.add_argument("--decode")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("AGG", "PD"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.compare:
        result = compare_scores(*(json.loads(path.read_text()) for path in args.compare))
    elif args.manifest and (args.agg or (args.prefill and args.decode)):
        result = capture(args)
    else:
        parser.error("Provide --compare or --manifest and the serving address(es)")
    with args.output.open("x") as fout:
        json.dump(result, fout, indent=2, allow_nan=False)
        fout.write("\n")


if __name__ == "__main__":
    main()
