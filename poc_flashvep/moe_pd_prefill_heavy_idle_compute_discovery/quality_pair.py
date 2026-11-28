"""Score paired Natural EOS LongBench runs without persisting any text or token IDs.

Download LongBench/metrics.py at the pinned commit below. In a separate target
directory, install jieba==0.42.1, fuzzywuzzy==0.18.0 and rouge==1.0.1, then
add that directory to PYTHONPATH when running this reducer with the model runtime.
"""

import argparse
from hashlib import sha256
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from ..pd_resource_complementary_parallelism.workload import chat_boundary, raw_question


METRICS_COMMIT = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
METRICS_SHA256 = "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323"
METRICS_URL = f"https://raw.githubusercontent.com/THUDM/LongBench/{METRICS_COMMIT}/LongBench/metrics.py"
METRICS = {"narrativeqa": "qa_f1_score", "qasper": "qa_f1_score", "hotpotqa": "qa_f1_score",
           "gov_report": "rouge_score"}
DEPENDENCIES = {"jieba": "0.42.1", "fuzzywuzzy": "0.18.0", "rouge": "1.0.1"}
TOKENIZER_REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
TOKENIZER_HASHES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}


def digest(data):
    return sha256(data).hexdigest()


def load_metrics(path):
    if digest(path.read_bytes()) != METRICS_SHA256:
        raise ValueError("The supplied LongBench metrics.py does not match the pinned source")
    installed = {name: version(name) for name in DEPENDENCIES}
    if installed != DEPENDENCIES:
        raise ValueError(f"Use the recorded LongBench metric dependencies: {DEPENDENCIES}")
    spec = spec_from_file_location("pinned_longbench_metrics", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return {dataset: getattr(module, name) for dataset, name in METRICS.items()}


def indexed(records, key):
    result = {}
    for record in records:
        identifier = record[key]
        if not identifier or identifier in result:
            raise ValueError(f"Missing or duplicate {key} in quality input")
        result[identifier] = record
    return result


def load_trace(trace_bytes, references_bytes, tokenizer):
    document = json.loads(trace_bytes)
    if (document.get("regime") != "verbatim_longbench" or document.get("nonthinking") is not True
            or document.get("source_sha256") != digest(references_bytes)
            or document.get("template_sha256") != chat_boundary(tokenizer)[-1]):
        raise ValueError("Expected a verbatim non-thinking trace from the supplied original references")

    references = indexed(json.loads(references_bytes)["requests"], "request_id")
    trace = indexed(document["requests"], "request_id")
    if not trace:
        raise ValueError("Empty quality trace")
    for request_id, row in trace.items():
        source = references[row["source_id"]]
        dataset = source["source"]
        answers = source["reference_answers"]
        if (row["corpus_extensions"] != 0 or request_id != row["source_id"] or dataset not in METRICS
                or not answers or not all(isinstance(answer, str) for answer in answers)):
            raise ValueError("Expected unchanged source identities and supported answer lists")
        message = {"role": "user", "content": raw_question(source["prompt"])}
        prompt = tokenizer.apply_chat_template([message], add_generation_prompt=True, tokenize=False,
                                               enable_thinking=False)
        original_tokens = tokenizer(prompt, add_special_tokens=False, verbose=False).input_ids
        if original_tokens != row["prompt_token_ids"] or len(original_tokens) != row["input_tokens"]:
            raise ValueError("A frozen prompt differs from the original LongBench prompt")
    return document, trace, references


def load_run(directory, trace, trace_hash, model, *, native):
    run_bytes = (directory / "run.json").read_bytes()
    run = json.loads(run_bytes)
    if (run.get("natural") is not True or run.get("mode") != "pd" or run.get("trace_sha256") != trace_hash
            or run.get("count") != len(trace) or not run["qps"] > 0 or Path(run["model"]).resolve() != model):
        raise ValueError("A run does not match the Natural EOS PD workload or tokenizer checkpoint")
    request_bytes = (directory / "requests.jsonl").read_bytes()
    observations = indexed((json.loads(line) for line in request_bytes.splitlines()), "id")
    if observations.keys() != trace.keys():
        raise ValueError("The serving log must report exactly one result per frozen request")
    paths = {"PD_handoff"} if native else {"PD_handoff", "D_local_prefill"}
    for request_id, record in observations.items():
        row = trace[request_id]
        tokens = record["tokens"]
        deadline = run["start"] + row["arrival_unit_s"] / run["qps"]
        if (record["execution"] not in paths or record["input"] != row["input_tokens"]
                or record["expected_output"] != row["output_tokens"]
                or abs(record["arrival"] - deadline) > 1e-6
                or len(tokens) > row["output_tokens"] or (record["status"] == "OK" and not tokens)):
            raise ValueError("The serving log contains a changed request or an unsupported execution path")
    return run, observations, {"run_sha256": digest(run_bytes), "requests_sha256": digest(request_bytes)}


def score(tokens, tokenizer, metric, answers):
    prediction = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return 100.0 * max(metric(prediction, answer) for answer in answers)


def summarize(rows):
    paired = [row for row in rows if row["output_token_ids_equal"] is not None]
    delta = [row["candidate_score"] - row["native_score"] for row in paired]
    native = [row for row in rows if row["native_score"] is not None]
    candidate = [row for row in rows if row["candidate_score"] is not None]
    return {
        "offered": len(rows), "native_ok": len(native), "candidate_ok": len(candidate), "paired_ok": len(paired),
        "paired_native_mean_score": mean(row["native_score"] for row in paired) if paired else None,
        "paired_candidate_mean_score": mean(row["candidate_score"] for row in paired) if paired else None,
        "paired_candidate_minus_native_points": mean(delta) if paired else None,
        "paired_score_improved": sum(change > 0 for change in delta),
        "paired_score_worsened": sum(change < 0 for change in delta),
        "paired_output_token_count_equal": sum(row["native_output_tokens"] == row["candidate_output_tokens"]
                                               for row in paired),
        "paired_output_token_ids_equal": sum(row["output_token_ids_equal"] for row in paired),
        "native_completed_output_tokens": sum(row["native_output_tokens"] for row in native),
        "candidate_completed_output_tokens": sum(row["candidate_output_tokens"] for row in candidate),
        "native_completed_at_cap": sum(row["native_output_tokens"] == row["output_cap"] for row in native),
        "candidate_completed_at_cap": sum(row["candidate_output_tokens"] == row["output_cap"] for row in candidate),
    }


def evaluate(args):
    model = args.model.resolve()
    if any(digest((model / name).read_bytes()) != expected for name, expected in TOKENIZER_HASHES.items()):
        raise ValueError("Use the tokenizer from the pinned Qwen3-30B-A3B checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    scorers = load_metrics(args.metrics)
    trace_bytes = args.trace.read_bytes()
    references_bytes = args.reference_source.read_bytes()
    trace_hash = digest(trace_bytes)
    document, trace, references = load_trace(trace_bytes, references_bytes, tokenizer)
    native_run, native, native_receipt = load_run(args.native, trace, trace_hash, model, native=True)
    candidate_run, candidate, candidate_receipt = load_run(args.candidate, trace, trace_hash, model, native=False)
    if native_run["qps"] != candidate_run["qps"] or not math.isfinite(native_run["qps"]):
        raise ValueError("Native and candidate must replay the same offered arrivals")

    rows = []
    for request_id, original in trace.items():
        source = references[original["source_id"]]
        dataset, answers = source["source"], source["reference_answers"]
        left, right = native[request_id], candidate[request_id]
        both = left["status"] == right["status"] == "OK"
        row = {"request_id_sha256": digest(request_id.encode()), "dataset": dataset,
               "candidate_d_assisted": right["execution"] == "D_local_prefill",
               "output_cap": original["output_tokens"],
               "output_token_ids_equal": left["tokens"] == right["tokens"] if both else None}
        for arm, result in (("native", left), ("candidate", right)):
            tokens = result["tokens"]
            row[f"{arm}_output_tokens"] = len(tokens)
            row[f"{arm}_score"] = (score(tokens, tokenizer, scorers[dataset], answers)
                                   if result["status"] == "OK" else None)
        rows.append(row)

    datasets = sorted(METRICS)
    assisted = [row for row in rows if row["candidate_d_assisted"]]
    retained = [row for row in rows if not row["candidate_d_assisted"]]
    return {
        "scope": "Paired verbatim LongBench cases using official per-request metrics. Pooled numbers describe this cohort.",
        "metric_unit": "score points (100 × best match against original references)",
        "metrics": {"commit": METRICS_COMMIT, "sha256": METRICS_SHA256, "url": METRICS_URL,
                    "by_dataset": METRICS, "dependencies": DEPENDENCIES},
        "tokenizer": {"revision": TOKENIZER_REVISION, "files_sha256": TOKENIZER_HASHES,
                      "transformers": version("transformers")},
        "trace_sha256": trace_hash, "reference_source_sha256": digest(references_bytes),
        "seed": document["seed"], "offered_qps": native_run["qps"],
        "native": {"case": native_run["case"], **native_receipt},
        "candidate": {"case": candidate_run["case"], **candidate_receipt},
        "pooled": summarize(rows),
        "by_dataset": {dataset: summarize([row for row in rows if row["dataset"] == dataset])
                       for dataset in datasets},
        "candidate_d_assisted": summarize(assisted),
        "candidate_d_assisted_by_dataset": {
            dataset: summarize([row for row in assisted if row["dataset"] == dataset]) for dataset in datasets},
        "candidate_native_retained": summarize(retained),
        "paired_cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("native", "candidate", "trace", "reference-source", "metrics", "model", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("pooled", "candidate_d_assisted")}, sort_keys=True))


if __name__ == "__main__":
    main()
