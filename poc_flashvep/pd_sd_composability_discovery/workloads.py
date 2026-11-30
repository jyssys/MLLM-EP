"""Freeze length controls and original LongBench, GSM8K and HumanEval prompts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

from transformers import AutoTokenizer

from ..pd_resource_complementary_parallelism.workload import (
    SEED, chat_boundary, raw_question, trace_rows, write,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def arrivals(seed):
    rng = random.Random(seed)
    at = 0.0
    while True:
        yield at
        at += rng.expovariate(1.0)


def verbatim(tokenizer, examples, cap, seed):
    stream = arrivals(seed)
    for name, text in examples:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                               tokenize=False, enable_thinking=False)
        tokens = tokenizer(prompt, add_special_tokens=False, verbose=False).input_ids
        if len(tokens) + cap <= 33024:
            yield {"request_id": name, "source_id": name, "input_tokens": len(tokens), "output_tokens": cap,
                   "prompt_token_ids": tokens, "arrival_unit_s": next(stream), "corpus_extensions": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "longbench", "frozen", "datasets", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--longbench-archive", type=Path)
    parser.add_argument("--longbench-templates", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    bundle = chat_boundary(tokenizer)
    longbench_bytes = args.longbench.read_bytes()
    longbench = json.loads(longbench_bytes)["requests"]
    manifest = {}

    def save(name, records, source, regime):
        output = args.out / name
        write(output, {"requests": records, "source_sha256": source, "template_sha256": bundle[-1],
                       "regime": regime, "nonthinking": True})
        manifest[name] = {"rows": len(records), "sha256": digest(output.read_bytes()), "source_sha256": source, "regime": regime}

    shuffled = longbench.copy()
    random.Random(SEED + 1).shuffle(shuffled)
    original_ids = [tokenizer(raw_question(item["prompt"]), add_special_tokens=False).input_ids for item in shuffled]
    short = list(trace_rows(shuffled, original_ids, bundle, (1024,), (128,), 128, 1.0))
    save("1024x128-n128.json", short, digest(longbench_bytes), "controlled_longbench")
    for width in (4096, 16384):
        source = (args.frozen / f"{width}x128-n128.json").read_bytes()
        rows = json.loads(source)["requests"]
        save(f"{width}x512-n128.json", [row | {"output_tokens": 512} for row in rows], digest(source),
             "controlled_longbench_output_ablation")
        if width == 16384:
            clock = arrivals(20261130)
            repeated = [row | {"request_id": f"{repeat}/{row['request_id']}", "source_repeat": repeat,
                               "arrival_unit_s": next(clock)}
                        for repeat in range(4) for row in rows]
            save("16384x128-n512.json", repeated, digest(source), "controlled_longbench_four_occurrences")
            clock = arrivals(20261206)
            hotset = [rows[i % 12] | {"request_id": f"hot/{i}/{rows[i % 12]['request_id']}",
                                      "source_repeat": i // 12, "arrival_unit_s": next(clock)}
                      for i in range(64)]
            save("16384x128-hotset-n64.json", hotset, digest(source), "controlled_prefix_reuse_twelve_original_sources")

    original = [(r["request_id"], raw_question(r["prompt"])) for r in shuffled]
    natural = list(verbatim(tokenizer, original, 512, 20261201))[:64]
    save("longbench-natural-n64.json", natural, digest(longbench_bytes), "verbatim_longbench")
    summary = [(r["request_id"], raw_question(r["prompt"])) for r in shuffled if r["source"] == "gov_report"]
    save("govreport-natural-n32.json", list(verbatim(tokenizer, summary, 768, 20261202)),
         digest(longbench_bytes), "verbatim_longbench_summarization")

    math_path = args.datasets / "gsm8k-test.jsonl"
    if math_path.is_file():
        data = [json.loads(line) for line in math_path.read_text().splitlines()]
        ids = list(range(len(data)))
        random.Random(20261203).shuffle(ids)
        math = [(f"gsm8k/{i}", data[i]["question"] + "\nSolve the problem. End with #### and the numerical answer.")
                for i in ids[:64]]
        save("gsm8k-natural-n64.json", list(verbatim(tokenizer, math, 512, 20261203)),
             digest(math_path.read_bytes()), "gsm8k_original_questions_with_answer_delimiter")
        tune = [(f"gsm8k/{i}", data[i]["question"] + "\nSolve the problem. End with #### and the numerical answer.")
                for i in ids[64:96]]
        save("gsm8k-calibration-n32.json", list(verbatim(tokenizer, tune, 256, 20261204)),
             digest(math_path.read_bytes()), "independent_gsm8k_calibration")

    code_path = args.datasets / "humaneval.jsonl.gz"
    if code_path.is_file():
        data = [json.loads(line) for line in gzip.decompress(code_path.read_bytes()).decode().splitlines()]
        random.Random(20261205).shuffle(data)
        codes = [(r["task_id"], "Continue the Python function below. Output only the remaining function body.\n\n" +
                  r["prompt"]) for r in data[:32]]
        save("humaneval-natural-n32.json", list(verbatim(tokenizer, codes, 512, 20261205)),
             digest(code_path.read_bytes()), "humaneval_original_function_prefix")
    if args.longbench_archive and args.longbench_templates:
        selected = {row["request_id"] for row in longbench}
        template_bytes = args.longbench_templates.read_bytes()
        templates = json.loads(template_bytes)
        calibration = []
        with ZipFile(args.longbench_archive) as corpus:
            for name in ("qasper", "hotpotqa", "narrativeqa", "gov_report"):
                with corpus.open(f"data/{name}.jsonl") as stream:
                    examples = [json.loads(line) for line in stream]
                extra = [row for row in examples if f"longbench/{name}/{row['_id']}" not in selected][:6]
                calibration.extend({"request_id": f"longbench/{name}/{row['_id']}",
                                    "prompt": templates[name].format(**row)} for row in extra)
        if len(calibration) != 24:
            raise ValueError("Practical calibration needs 24 disjoint official examples")
        inputs = [tokenizer(item["prompt"], add_special_tokens=False, verbose=False).input_ids
                  for item in calibration]
        source = digest(args.longbench_archive.read_bytes())
        for width, output in ((4096, 256), (16384, 128)):
            name = f"practical-{width}x{output}-n24.json"
            save(name, list(trace_rows(calibration, inputs, bundle, (width,), (output,), len(inputs), 1.0)),
                 source, "independent_longbench_practical_calibration")
            manifest[name]["source_prompt_template_sha256"] = digest(template_bytes)
    write(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
