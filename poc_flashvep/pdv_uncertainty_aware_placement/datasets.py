"""Reserve disjoint prompt cohorts before native inference."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from unicodedata import normalize

from ..pd_tts_salience_workload_reduction.quality import boxed
from ..pdv_capacity_aware_placement.cohorts import load_rows, receipt, revised, sha
from ..pdv_feedback_aware_placement.workloads import convert, read


REVISIONS = {
    "math": ("DigitalLearningGmbH/MATH-lighteval", "0530c78699ea5e8eb5530600900e1f328b48acad"),
    "omni": ("KbsdJames/Omni-MATH", "40ba231d8f16e29ecd40e6407e2c8640145a8f62"),
}
SLOTS = {
    "math": {"cal": 96, "dev": 96, "scout": 64, "profile": 128, "final": 256, "confirm": 192},
    "omni": {"cal": 64, "dev": 96, "scout": 64, "profile": 128, "final": 192, "confirm": 128},
}


def fingerprint(question):
    q = normalize("NFKC", question).lower()
    q = re.sub(r"\\(?:left|right|displaystyle|textstyle|,|;|!| )", "", q)
    q = re.sub(r"\\[dt]frac", r"\\frac", q)
    q = re.sub(r"[\s$]", "", q)
    return sha256(q.encode()).hexdigest()


def prior_questions(roots):
    hashes = set()
    sources = {}
    for root in dict.fromkeys(roots):
        for path in sorted(root.glob("*.json")):
            rows = json.loads(path.read_text()).get("rows", [])
            if not rows or not all(isinstance(r.get("question"), str) for r in rows):
                continue
            hashes.update(fingerprint(r["question"]) for r in rows)
            sources[str(path)] = sha(path)
    return hashes, sources


def take(buckets, n, rng):
    """Preserve a fixed mix of the available difficulty bands."""
    keys = sorted(buckets)
    result = []
    while len(result) < n:
        active = [k for k in keys if buckets[k]]
        if not active:
            raise ValueError(f"Only {len(result)} distinct problems available, need {n}.")
        for k in active:
            result.append(buckets[k].pop())
            if len(result) == n:
                break
    rng.shuffle(result)
    return result


def prepare(source, path, out, used, seed):
    repo, revision = REVISIONS[source]
    buckets = defaultdict(list)
    counts = Counter()
    rows = read(path)
    for i, row in enumerate(rows):
        question = row.get("problem")
        if not isinstance(question, str) or not question.strip():
            counts["empty"] += 1
            continue
        fid = fingerprint(question)
        if fid in used:
            counts["duplicates"] += 1
            continue
        if source == "omni":
            # Register this Scoring PRM control by label type and published
            # difficulty, not by this campaign's predictions or accuracy.
            level = float(row["difficulty"])
            answer = str(row["answer"]).strip()
            if level < 4 or not re.fullmatch(r"[+-]?\d+", answer):
                counts["out_of_scope"] += 1
                continue
            band = str(min(int(level), 6))
        else:
            answer = row.get("answer") or boxed(row.get("solution", ""))
            if not answer:
                counts["missing_answer"] += 1
                continue
            band = str(row["level"]).replace("Level ", "")
        item = convert(f"pdvu_{source}", dict(row, answer=answer), i)
        item.update(difficulty=band, subject=row.get("type") or row.get("domain"),
                    normalized_question_sha256=fid)
        buckets[band].append(item)
        used.add(fid)
        counts["eligible"] += 1
    rng = Random(seed)
    for group in buckets.values():
        rng.shuffle(group)
    files = {}
    meta = dict(repo=repo, revision=revision, task=f"pdvu_{source}",
                source_sha256=sha(path), source_name=path.name, counts=counts, source_rows=len(rows))
    for i, (split, n) in enumerate(SLOTS[source].items()):
        name = f"pdvu_{source}_{split}"
        chosen = revised(take(buckets, n, rng), name, seed+i)
        manifest = out/(name+".json")
        receipt(manifest, dict(meta, split=split, rows=chosen, seed=seed+i))
        files[name] = dict(n=n, sha256=sha(manifest))
        if split in ("dev", "profile", "final", "confirm"):
            for horizon in (512, 1024, 2048):
                dest = out/f"{name}_load{horizon}.json"
                receipt(dest, dict(meta, split=split, source_cohort=sha(manifest), unique_questions=n,
                                   rows=load_rows(chosen, horizon, seed+i+horizon)))
                files[dest.stem] = dict(n=horizon, source_unique=n, sha256=sha(dest))
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--math", type=Path, required=True)
    p.add_argument("--omni", type=Path, required=True)
    p.add_argument("--old", type=Path, action="append", required=True)
    p.add_argument("--exclude-questions", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=712706)
    a = p.parse_args()
    before, paths = prior_questions(a.old)
    for path in a.exclude_questions:
        before.update(fingerprint(r.get("problem") or r["question"]) for r in read(path))
        paths[str(path)] = sha(path)
    if not paths:
        p.error("Supply the historical workload manifests.")
    used = set(before)
    a.out.mkdir(parents=True, exist_ok=False)
    files = prepare("math", a.math, a.out, used, a.seed)
    files.update(prepare("omni", a.omni, a.out, used, a.seed+10000))
    receipt(a.out/"pdvu_split_receipt.json", dict(
        source_manifests=paths, excluded_problem_count=len(before), seed=a.seed, files=files,
        limit="Deterministic text normalization. This is not semantic duplicate detection or a claim "
              "about a model's pretraining set. Native repeats keep the same unique problem count."))
    print(f"{len(paths)} prior manifests, {len(before)} prior unique problem fingerprints.")
    print(json.dumps({k: x["n"] for k,x in files.items() if "load" not in k}, sort_keys=True))


if __name__ == "__main__":
    main()
