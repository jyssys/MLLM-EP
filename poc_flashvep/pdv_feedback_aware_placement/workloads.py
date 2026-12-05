"""Freeze new math, science, and coding problem cohorts."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from random import Random
from re import sub


def read(path):
    if path.suffix == ".parquet":
        from pyarrow import parquet
        return parquet.read_table(path).to_pylist()
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def key(text):
    return sha256(sub(r"\s+", " ", text).strip().encode()).hexdigest()


def convert(task, row, index):
    question = row.get("problem") or row.get("question") or row.get("question_content")
    base = dict(id=f"{task}:{row.get('unique_id') or row.get('id') or row.get('question_id') or index}",
                task=task, question=question, source_row=index, question_sha256=key(question))
    if task == "gpqa":
        base["answer"] = row["answer"].strip()
        if base["answer"] not in ("A", "B", "C", "D"):
            raise ValueError("Unexpected choice label")
    elif task == "livecodebench":
        base.update(answer=None, starter=row["starter_code"],
                    public_tests=json.loads(row["public_test_cases"]),
                    released=row["contest_date"], difficulty=row["difficulty"])
    else:
        base.update(answer=str(row["answer"]))
    return base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exclude", nargs="*", type=Path, default=[])
    p.add_argument("--source", action="append", nargs=3, metavar=("TASK", "PATH", "REVISION"), required=True)
    p.add_argument("--seed", type=int, default=20261205)
    a = p.parse_args()
    rng = Random(a.seed)
    excluded = {key(row["question"]) for path in a.exclude for row in json.loads(path.read_text())["rows"]}
    plans = {"math500": (32, 128), "math500_followup": (0,256), "aime24": (4, 0), "aime25i": (7, 8),
             "aime25ii": (7, 8), "gpqa": (16, 48), "livecodebench": (8, 24)}
    a.out.mkdir(parents=True, exist_ok=True)
    for task, filename, rev in a.source:
        path = Path(filename)
        seen = set()
        rows = []
        for i, item in enumerate(read(path)):
            row = convert(task, item, i)
            digest = row["question_sha256"]
            if digest in seen or digest in excluded:
                continue
            seen.add(digest)
            if task == "livecodebench" and (row["starter"] or not row["public_tests"] or
                    any(t["testtype"] != "stdin" for t in row["public_tests"])):
                continue
            rows.append(row)
        rng.shuffle(rows)
        n, m = plans[task]
        if len(rows) < n + m:
            raise ValueError(f"{task}: {len(rows)} distinct eligible rows, need {n + m}")
        with path.open("rb") as f:
            digest = file_digest(f, "sha256").hexdigest()
        for name, items in (("cal", rows[:n]), ("held", rows[n:n+m])):
            for row in items:
                row["seed"] = rng.randrange(100000, 10**8)
            receipt = dict(seed=a.seed, task=task, split=name, excluded_problems=len(excluded),
                           revision=rev, source_name=path.name, source_sha256=digest, rows=items)
            with (a.out / f"{task}_{name}.json").open("x") as f:
                json.dump(receipt, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
