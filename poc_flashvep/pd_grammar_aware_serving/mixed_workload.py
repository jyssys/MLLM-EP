"""Freeze a mixture of real free-form and structured requests."""
from argparse import ArgumentParser
import json
from pathlib import Path
import random

from ..pd_tts_salience_workload_reduction.serve import sha, write


def rows_for_mix(structured, reasoning, count, seed):
    rng = random.Random(seed)
    groups = sorted({(row["dataset"], row["split"]) for row in structured})
    if count < 1 or (2 * count) % len(groups):
        raise ValueError("The structured half must divide evenly across strata.")
    n = 2 * count // len(groups)
    picked = []
    for group in groups:
        pool = [row for row in structured if (row["dataset"], row["split"]) == group]
        picked.extend(rng.sample(pool, n))
    free = [row for row in reasoning if row["task"] in {"gsm8k", "math500"}]
    for row in rng.sample(free, 2 * count):
        picked.append(dict(id=row["id"], dataset="freeform", split=row["task"],
                           schema=None, expected=row["answer"],
                           messages=[{"role": "user", "content": row["question"]
                                      + "\nShow your reasoning and then give the final answer."}]))
    rng.shuffle(picked)
    return picked


def main():
    p = ArgumentParser(description=__doc__)
    for flag in ("structured", "reasoning", "out"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--quarters", type=int, default=32)
    p.add_argument("--seed", type=int, default=66533)
    a = p.parse_args()
    structured = json.loads(a.structured.read_text())["rows"]
    reasoning = json.loads(a.reasoning.read_text())["rows"]
    write(a.out, dict(seed=a.seed, structured_sha256=sha(a.structured),
                      reasoning_sha256=sha(a.reasoning),
                      rows=rows_for_mix(structured, reasoning, a.quarters, a.seed)))


if __name__ == "__main__":
    main()
