"""Recompute the identical preceding context at observed greedy disagreements."""

import argparse
import json
from pathlib import Path

from ..disaggregated_hybrid_inference_discovery.analyze import rows


def select(root, source):
    inputs = {row["request_id"]: row["prompt_token_ids"] for row in json.loads(source.read_text())["requests"]}
    case = "l16-o128-medium"
    output = []
    for architecture in ("pd", "dp"):
        path = root / f"dense-{architecture}-ar-main/result/{case}/requests.jsonl"
        if not path.exists():
            continue
        reference = {r["id"]: r["tokens"] for r in rows(path) if r["status"] == "OK"}
        for method in ("eagle3", "dflash"):
            path = root / f"dense-{architecture}-{method}-main/result/{case}/requests.jsonl"
            if not path.exists():
                continue
            chosen = 0
            for request in sorted(rows(path), key=lambda r: r["arrival"]):
                if request["status"] != "OK" or request["id"] not in reference:
                    continue
                rid, draft = request["id"], request["tokens"]
                ar = reference[rid]
                difference = next((i for i, (a, b) in enumerate(zip(ar, draft)) if a != b), None)
                if difference is None:
                    continue
                output.append({"id": rid, "mode": architecture, "method": method, "position": difference,
                               "tokens": inputs[rid] + ar[:difference], "reported_ar": ar[difference],
                               "reported_sd": draft[difference],
                               "previous_shared_token": ar[difference - 1] if difference else None})
                chosen += 1
                if chosen == 4:
                    break
    return output


def record(result, position=0):
    sample = result.outputs[0]
    distribution = sample.logprobs[position]
    ordered = sorted(distribution.items(), key=lambda pair: pair[1].logprob, reverse=True)
    token, probability = ordered[0]
    return {"chosen": sample.token_ids[position], "argmax_in_returned": token,
            "top2": [[id, datum.logprob] for id, datum in ordered[:2]],
            "top1_minus_top2_logit": probability.logprob - ordered[1][1].logprob}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "model", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--method", choices=("ar", "eagle3", "dflash"), default="ar")
    cli.add_argument("--draft", type=Path)
    cli.add_argument("--proposal-count", default=3, type=int)
    args = cli.parse_args()
    arguments = {}
    if args.draft:
        count = (json.loads((args.draft / "config.json").read_text())["block_size"] - 1
                 if args.method == "dflash" else args.proposal_count)
        arguments["speculative_config"] = {"method": args.method, "model": str(args.draft),
                                           "num_speculative_tokens": count}
    cases = select(args.root, args.source)
    if not cases:
        args.out.write_text('{"witnesses": []}\n')
        return
    from vllm import LLM, SamplingParams

    llm = LLM(model=str(args.model), dtype="bfloat16", attention_backend="FLASH_ATTN", max_model_len=33024,
              tensor_parallel_size=1, max_num_batched_tokens=8192, enable_prefix_caching=False,
              max_num_seqs=32, kv_cache_memory_bytes=48 * 2**30, **arguments)
    sample = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, logprobs=2)
    prompts = [{"prompt_token_ids": case["tokens"]} for case in cases]
    serial = [record(llm.generate([prompt], sample, use_tqdm=False)[0]) for prompt in prompts]
    packed = [record(value) for value in llm.generate(prompts, sample, use_tqdm=False)]
    eligible = {i: case for i, case in enumerate(cases) if case["position"] > 0}
    two_tokens = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True, logprobs=2)
    before_branch = [{"prompt_token_ids": case["tokens"][:-1]} for case in eligible.values()]
    continuation = llm.generate(before_branch, two_tokens, use_tqdm=False) if before_branch else []
    from_previous = {}
    for (index, case), value in zip(eligible.items(), continuation, strict=True):
        first, second = record(value), record(value, 1)
        from_previous[index] = {"previous_token_matches": first["chosen"] == case["previous_shared_token"],
                                "previous": first, "at_divergence": second}
    result = [{k: v for k, v in item.items() if k != "tokens"} |
              {"forced_context_tokens": len(item["tokens"]), "serial": a, "packed": b,
               "two_token_replay": from_previous.get(i)}
              for i, (item, a, b) in enumerate(zip(cases, serial, packed, strict=True))]
    args.out.write_text(json.dumps({"evidence": "CORRECTNESS_ONLY", "engine": args.method, "witnesses": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
