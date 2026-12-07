"""Create a pinned MATH-test hold-out outside the complete MATH-500 subset."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random

from ..pd_tts_salience_workload_reduction.quality import boxed
from ..pdv_feedback_aware_placement.workloads import convert, key, read
from .cohorts import ids, load_rows, receipt, revised, sha


REPO = "DigitalLearningGmbH/MATH-lighteval"
REV = "0530c78699ea5e8eb5530600900e1f328b48acad"
FILE = "data/test-00000-of-00001.parquet"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--math500", type=Path, required=True)
    p.add_argument("--exclude-directory", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=912117)
    p.add_argument("--second-confirmation",action="store_true",
                   help="Reserve a fresh cohort after excluding the existing held-out manifests.")
    a = p.parse_args()
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REV))
    hashes = {key(r["problem"]) for r in read(a.math500)}
    extra = {}
    existing=[]
    if a.second_confirmation:
        for name in ("cap_extended_final.json","cap_extended_confirm.json"):
            if not (a.out/name).is_file():
                p.error("Put the existing held-out cohorts in the output directory first.")
        existing.append(a.out)
    for root in dict.fromkeys([*a.exclude_directory,*existing]):
        for source in sorted(root.glob("*.json")):
            manifest = json.loads(source.read_text())
            rows = manifest.get("rows", [])
            if not rows or not isinstance(rows, list) or not all("question" in r for r in rows):
                continue
            hashes.update(ids(rows))
            extra[str(source)] = sha(source)
    grouped = defaultdict(list)
    seen = set(hashes)
    raw = read(path)
    for i, row in enumerate(raw):
        q = key(row["problem"])
        answer = row.get("answer") or boxed(row.get("solution", ""))
        if q in seen or not answer:
            continue
        converted = convert("math_test_extension", dict(row, answer=answer), i)
        bucket = str(row["level"]).replace("Level ", "")
        converted.update(difficulty=bucket, subject=row.get("type"))
        grouped[bucket].append(converted)
        seen.add(q)

    rng = Random(a.seed)
    for examples in grouped.values():
        rng.shuffle(examples)
    # Use fixed strata rather than selecting datasets by a measured model score.
    # Levels 1–5 each contribute at least 48 distinct prompts to the main split.
    slots = {
        "cap_extended_final": {"1": 48, "2": 64, "3": 96, "4": 96, "5": 80},
        "cap_extended_confirm": {"1": 32, "2": 48, "3": 56, "4": 72, "5": 48},
    }
    if a.second_confirmation:
        slots={"cap_extended_confirm_second":slots["cap_extended_confirm"]}
    a.out.mkdir(parents=True, exist_ok=True)
    dataset = dict(task="math_test_extension", repo=REPO, revision=REV, source_name=FILE,
                   source_sha256=sha(path), raw_test_rows=len(raw), normalized_exclusions=len(hashes),
                   math500_sha256=sha(a.math500), other_excluded_manifest_sha256=extra)
    for i, (name, per_level) in enumerate(slots.items()):
        picked = []
        for level, n in per_level.items():
            if len(grouped[level]) < n:
                p.error(f"Only {len(grouped[level])} non-overlapping prompts at level {level}")
            picked.extend(grouped[level][:n])
            del grouped[level][:n]
        rng.shuffle(picked)
        rows = revised(picked, name, a.seed+i)
        source = a.out/(name+".json")
        receipt(source, dict(dataset, split="final_reserved", strata=per_level, seed=a.seed+i, rows=rows))
        for n in (512, 1024, 2048):
            receipt(a.out/f"{name}_load{n}.json",
                    dict(dataset, split="final_reserved_load", seed=a.seed+i+n, strata=per_level,
                         source_cohort=sha(source), unique_questions=len(rows), rows=load_rows(rows,n,a.seed+i+n)))
        print(f"{name}: {len(rows)} unique problems")


if __name__ == "__main__":
    main()
