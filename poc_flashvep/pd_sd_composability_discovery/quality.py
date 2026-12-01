"""Score matched original-task cohorts with official LongBench/GSM8K/HumanEval tests."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from statistics import mean
import sys
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from ..disaggregated_hybrid_inference_discovery.analyze import quantile, rows
from ..moe_pd_prefill_heavy_idle_compute_discovery.quality_pair import load_metrics, score
from .humaneval import completion, execute, prepare


ANSWER = re.compile(r"#### (\-?[0-9\.\,]+)")
TRACES = {"longbench": "longbench-natural-n64.json", "summarization": "govreport-natural-n32.json",
          "reasoning": "gsm8k-natural-n64.json", "code": "humaneval-natural-n32.json"}


def answer(text):
    match = ANSWER.search(text)
    return match.group(1).strip().replace(",", "") if match else None


def paired_interval(candidate, reference):
    deltas = [candidate[name]["score"] - reference[name]["score"] for name in sorted(reference)]
    rng = Random(201203)
    sample_means = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(1000))
    return {"mean_delta": mean(deltas),
            "sample_ci95": [quantile(sample_means, .025), quantile(sample_means, .975)],
            "positive": sum(delta > 0 for delta in deltas), "negative": sum(delta < 0 for delta in deltas)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "model", "source", "metrics", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--metrics-deps", type=Path)
    args = parser.parse_args()
    root = args.root
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    longbench = {item["request_id"]: item for item in json.loads(args.source.read_text())["requests"]}
    dependencies = args.metrics_deps or args.metrics.parent.parent / "deps"
    if dependencies.is_dir():
        sys.path.insert(0, str(dependencies.resolve()))
    metrics = load_metrics(args.metrics)
    gsm = rows(root / "datasets/gsm8k-test.jsonl")
    human = {item["task_id"]: item for item in
             map(json.loads, gzip.decompress((root / "datasets/humaneval.jsonl.gz").read_bytes()).decode().splitlines())}
    paired = {}
    with TemporaryDirectory(prefix="pdsd-test-template-") as temporary:
        sandbox = Path(temporary)
        prepare(sandbox)
        if not execute(sandbox, "assert True") or execute(sandbox, "assert False"):
            raise RuntimeError("Official code-test environment failed its isolation controls")
        for path in sorted(root.glob("dense-*-natural/result/*/run.json")):
            case, epoch = path.parent.name, path.parent.parent.parent.name
            if case not in TRACES:
                continue
            cohort = rows(path.with_name("requests.jsonl"))
            trace = (root / "workloads" / TRACES[case]).read_bytes()
            frozen_rows = {row["request_id"]: row for row in json.loads(trace)["requests"]}
            config = json.loads(path.read_text())
            if not (config["natural"] and config["trace_sha256"] == sha256(trace).hexdigest()
                    and config["count"] == len(cohort) == len(frozen_rows)
                    and {row["id"] for row in cohort} == frozen_rows.keys()):
                raise ValueError("Natural-task output must match the frozen trace and EOS contract")
            scores = {}
            for record in cohort:
                name = record["id"]
                result = record["tokens"]
                dataset = longbench[name]["source"] if case in ("longbench", "summarization") else case
                if (record["expected_output"] != frozen_rows[name]["output_tokens"]
                        or record["input"] != frozen_rows[name]["input_tokens"]):
                    raise ValueError("The request or output cap changed")
                if record["status"] != "OK":
                    scores[name] = {"score": 0, "completed": False, "tokens": 0, "dataset": dataset}
                    continue
                if case in ("longbench", "summarization"):
                    original = longbench[name]
                    value = score(result, tokenizer, metrics[original["source"]], original["reference_answers"])
                elif case == "reasoning":
                    generated = tokenizer.decode(result, skip_special_tokens=True)
                    reference_answer = answer(gsm[int(name.removeprefix("gsm8k/"))]["answer"])
                    if reference_answer is None:
                        raise ValueError("Missing official GSM8K answer")
                    value = 100 * (answer(generated) == reference_answer)
                elif case == "code":
                    generated = tokenizer.decode(result, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    value = 100 * execute(sandbox, completion(generated, human[name]))
                else:
                    raise ValueError(f"Unexpected quality case {case}")
                scores[name] = {"score": value, "completed": True, "tokens": len(result), "dataset": dataset}
            paired[epoch, case] = scores

    output = []
    for (epoch, case), candidate in paired.items():
        key = "dense-" + epoch.split("-")[1] + "-ar-natural", case
        reference = paired[key]
        if candidate.keys() != reference.keys():
            raise ValueError("Task metrics require identical original request names")
        subsets = {}
        for dataset in sorted({row["dataset"] for row in reference.values()}):
            subset = {name: row for name, row in reference.items() if row["dataset"] == dataset}
            subsets[dataset] = {"n": len(subset), "ar": mean(row["score"] for row in subset.values()),
                                "candidate": mean(candidate[name]["score"] for name in subset),
                                **paired_interval(candidate, subset)}
        output.append({
            "epoch": epoch, "case": case, "evidence": "CORRECTNESS_ONLY",
            "paired": len(reference), "candidate": mean(row["score"] for row in candidate.values()),
            "ar": mean(row["score"] for row in reference.values()),
            "paired_difference": paired_interval(candidate, reference),
            "by_dataset": subsets,
            "candidate_status": sum(r["completed"] for r in candidate.values()), "requests": candidate,
        })
    args.out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
