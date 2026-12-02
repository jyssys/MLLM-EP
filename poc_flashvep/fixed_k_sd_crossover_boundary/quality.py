"""Compare actual GovReport completions against the frozen reference summaries."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from random import Random
from statistics import fmean

from ..pd_sd_composability_discovery.analyze import rows, success
from ..speculation_aware_elastic_serving.temporal import distribution
from .evidence import read, write


def references(sources, requested):
    import polars as pl

    by_file = defaultdict(set)
    for key in requested:
        name, offset = key.split("/")
        by_file[name].add(int(offset))
    return {f"{file}/{number}": text for file, ids in by_file.items() for number, text in
            (pl.scan_parquet(sources / f"{file}.parquet").with_row_index("row")
             .filter(pl.col("row").is_in(sorted(ids))).select("row", "summary").collect().iter_rows())}


def divergence(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def bootstrap(scores):
    rng = Random(20261202)
    if not scores:
        return distribution([])
    n = len(scores)
    size = min(n, 8)
    blocks = [scores[i:i + size] for i in range(n - size + 1)]
    means = [fmean([v for block in rng.choices(blocks, k=(n + size - 1) // size) for v in block][:n])
             for _ in range(1000)]
    means.sort()
    return distribution(scores) | {"mean_paired_ci95": [means[24], means[974]]}


def evaluate(args):
    from rouge_score.rouge_scorer import RougeScorer
    from transformers import AutoTokenizer

    trace = read(args.trace)["requests"]
    ledgers = [sorted(rows(path), key=lambda r: r["study_request_index"]) for path in args.ledgers]
    count = len(ledgers[0])
    if not count or any(len(r) != count for r in ledgers):
        raise ValueError("Quality validation needs complete offered cohorts")
    selected = min(args.sample, count)
    indices = [i * count // selected for i in range(selected)]
    official = references(args.sources, [trace[i]["source_id"] for i in indices])
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    reporting = []
    for index in indices:
        pointed = [ledger[index] for ledger in ledgers]
        target = trace[index]
        if any(row["id"] != target["request_id"] for row in pointed):
            raise ValueError("Quality reference did not match the scheduled request")
        valid = [success(row) for row in pointed]
        text_completions = tokenizer.batch_decode([row["tokens"] for row in pointed], skip_special_tokens=True)
        ref = official[target["source_id"]]
        metrics = [{name: value.fmeasure for name, value in scorer.score(ref, txt).items()} if ok else {}
                   for ok, txt in zip(valid, text_completions, strict=True)]
        agreement = [row["tokens"] == pointed[0]["tokens"] if valid[0] and ok else None
                     for row, ok in zip(pointed, valid, strict=True)]
        differences = [divergence(pointed[0]["tokens"], row["tokens"]) if pair is False else None
                       for row, pair in zip(pointed, agreement, strict=True)]
        reporting.append({"request_index": index, "source_id": target["source_id"], "completed": valid,
                          "tokens": [len(row["tokens"]) for row in pointed], "scores": metrics,
                          "matches_anchor": agreement, "first_divergence": differences})
    scores = [{name: distribution(r["scores"][i][name] for r in reporting if name in r["scores"][i])
               for name in ("rouge1", "rouge2", "rougeL")} for i in range(len(ledgers))]
    contrasts = [{name: bootstrap([r["scores"][i][name] - r["scores"][0][name] for r in reporting
                                  if name in r["scores"][0] and name in r["scores"][i]])
                  for name in ("rouge1", "rouge2", "rougeL")} for i in range(1, len(ledgers))]
    write(args.out, {"evidence": "CORRECTNESS_ONLY", "metric": "ROUGE F-measure with Porter stemming",
                     "rouge_score_version": version("rouge-score"), "source_trace": str(args.trace),
                     "ledgers": [str(p) for p in args.ledgers], "selected": selected, "offered": count,
                     "scores": scores, "contrasts_vs_first": contrasts, "requests": reporting})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ledgers", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=256)
    args = parser.parse_args()
    if args.sample <= 0:
        parser.error("Provide a positive reference sample count")
    evaluate(args)


if __name__ == "__main__":
    main()
