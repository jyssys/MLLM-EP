"""Build and score paired verbatim LongBench cases with the publisher's metrics."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import statistics

from transformers import AutoTokenizer

from ..moe_pd_prefill_heavy_idle_compute_discovery.quality_pair import load_metrics, load_run, load_trace, score
from ..pd_resource_complementary_parallelism.workload import chat_boundary, raw_question


def digest(data):
    return sha256(data).hexdigest()


def freeze(args, tokenizer, source):
    rng = Random(args.seed)
    arrivals = Random(args.seed + 1)
    data = json.loads(source)["requests"]
    rng.shuffle(data)
    records = []
    clock = 0.0
    for row in data:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": raw_question(row["prompt"])}],
                                               add_generation_prompt=True, tokenize=False, enable_thinking=False)
        ids = tokenizer(prompt, add_special_tokens=False, verbose=False).input_ids
        if len(ids) + args.cap > args.context:
            continue
        if records:
            clock += arrivals.expovariate(1)
        records.append({"request_id": row["request_id"], "source_id": row["request_id"], "prompt_token_ids": ids,
                        "arrival_unit_s": clock, "input_tokens": len(ids), "output_tokens": args.cap,
                        "corpus_extensions": 0})
        if len(records) == args.requests:
            break
    if len(records) != args.requests:
        raise ValueError("Insufficient original prompts within the context limit")
    args.out.write_text(json.dumps({
        "requests": records, "regime": "verbatim_longbench", "seed": args.seed, "nonthinking": True,
        "template_sha256": chat_boundary(tokenizer)[-1], "source_sha256": digest(source),
    }, separators=(",", ":")) + "\n")


def evaluate(args, tokenizer, source):
    trace_bytes = args.trace.read_bytes()
    _, trace, references = load_trace(trace_bytes, source, tokenizer)
    metrics = load_metrics(args.metrics)
    model = args.model.resolve()
    native_meta, native, _ = load_run(args.native, trace, digest(trace_bytes), model, native=True)
    candidate_meta, candidate, _ = load_run(args.candidate, trace, digest(trace_bytes), model, native=False)
    if native_meta["qps"] != candidate_meta["qps"]:
        raise ValueError("Paired quality requires matched open-loop arrivals")
    records = []
    for key, row in trace.items():
        original = references[row["source_id"]]
        name, answers = original["source"], original["reference_answers"]
        a, b = native[key], candidate[key]
        record = {"source_id": row["source_id"], "dataset": name}
        if a["status"] == b["status"] == "OK":
            record["native_score"] = score(a["tokens"], tokenizer, metrics[name], answers)
            record["candidate_score"] = score(b["tokens"], tokenizer, metrics[name], answers)
            record["exact"] = a["tokens"] == b["tokens"]
        records.append(record)
    complete = [r for r in records if "exact" in r]
    args.out.write_text(json.dumps({
        "evidence": "CORRECTNESS_ONLY", "source_sha256": digest(source), "trace_sha256": digest(trace_bytes),
        "metrics_sha256": digest(args.metrics.read_bytes()), "qps": native_meta["qps"], "paired": len(complete),
        "native_mean": statistics.mean(r["native_score"] for r in complete),
        "candidate_mean": statistics.mean(r["candidate_score"] for r in complete),
        "exact": sum(r["exact"] for r in complete), "requests": records,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    commands = parser.add_subparsers(dest="mode", required=True)
    setup = commands.add_parser("freeze")
    setup.add_argument("--requests", type=int, default=64)
    setup.add_argument("--cap", type=int, default=128)
    setup.add_argument("--seed", type=int, default=20261130)
    setup.add_argument("--context", type=int, default=32768)
    check = commands.add_parser("score")
    for name in ("trace", "metrics", "native", "candidate"):
        check.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    source = args.source.read_bytes()
    (freeze if args.mode == "freeze" else evaluate)(args, tokenizer, source)


if __name__ == "__main__":
    main()
