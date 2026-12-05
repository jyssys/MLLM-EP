"""Build immutable supplemental cohorts from pinned upstream dataset files."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq


SOURCES = {
    "amc23": (
        "math-ai/amc23", "80815d37005feb82cd7f8fbc6901d5d3eff43057",
        "test-00000-of-00001.parquet",
    ),
    "olympiad_physics": (
        "Hothan/OlympiadBench", "91184b52131e7fc9455fef848035173aea8cc01a",
        "OlympiadBench/OE_TO_physics_en_COMP/OE_TO_physics_en_COMP.parquet",
    ),
    "processbench_math": (
        "Qwen/ProcessBench", "3bdcd5371ed567559a78f559c01c13a6deee7604", "math.json",
    ),
}


def digest(x):
    return hashlib.sha256(x.encode("utf-8") if isinstance(x, str) else x).hexdigest()


def source(task):
    repo, revision, filename = SOURCES[task]
    path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
    rows = (pq.read_table(path).to_pylist() if path.suffix == ".parquet"
            else json.loads(path.read_text()))
    return rows, dict(repo=repo, revision=revision, filename=filename, source_sha256=digest(path.read_bytes()))


def assemble(task, records):
    result = []
    for i, sample in enumerate(records):
        if task in ("amc23","aime24"):
            question = sample.get("problem") or sample["question"]
            answer = str(sample["answer"])
        elif task == "olympiad_physics":
            values = sample["final_answer"] or []
            if len(values) != 1 or (sample["answer_type"] or "").lower() != "numerical":
                continue
            question = sample["question"]
            answer = str(values[0])
            if sample.get("unit"):
                question += f"\nUse {sample['unit']} as the answer unit; give the numeric value in the final box."
        else:
            question = sample["problem"]
            answer = str(sample["label"])
        same_question=re.sub(r"\s+", " ", question).strip() if task=="aime24" else question
        result.append(dict(id=f"{task}:{i}", task=task, question=question, answer=answer,
                           source_row=i, question_sha256=digest(same_question), seed=7006100+i,
                           **({"steps": sample["steps"]} if task == "processbench_math" else {})))
    return result


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--aime24-source",type=Path,
                   help="Only rebuild the pinned AIME 2024 cohort from this parquet file.")
    p.add_argument("--exclude",type=Path,action="append",default=[])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seed = 906121
    jobs=SOURCES if not a.aime24_source else {
        "aime24":("pinned_local_archive","2fe88a2f1091d5048c0f36abc874fb997b3dd99a","aime24.parquet")}
    excluded={r["question_sha256"] for path in a.exclude for r in json.loads(path.read_text())["rows"]}
    excluded_aime_rows={r["source_row"] for path in a.exclude for r in json.loads(path.read_text())["rows"]
                        if r["task"]=="aime24"}
    for task, contract in jobs.items():
        if task=="aime24":
            data_sha=digest(a.aime24_source.read_bytes())
            if data_sha!="26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf":
                raise ValueError("AIME 2024 archive does not match the pinned digest.")
            records=pq.read_table(a.aime24_source).to_pylist()
            meta=dict(repo=contract[0],revision=contract[1],filename=contract[2],source_sha256=data_sha)
        else:
            records,meta=source(task)
        rows = assemble(task, records)
        rows=[r for r in rows if r["question_sha256"] not in excluded and
              (task!="aime24" or r["source_row"] not in excluded_aime_rows)]
        if not rows:
            raise ValueError(f"No eligible rows in the pinned {task} dataset.")
        Random(seed).shuffle(rows)
        bound = min(16, max(4, len(rows)//5))
        for split, cohort in (("cal", rows[:bound]), ("held", rows[bound:])):
            write(a.out/f"{task}_{split}.json",
                  dict(task=task, split=split, seed=seed, contract=list(contract), rows=cohort, **meta))
        print(task, f"source={len(records)} eligible={len(rows)} cal={bound} held={len(rows)-bound}", flush=True)


if __name__ == "__main__":
    main()
