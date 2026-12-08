"""Freeze unique, disjoint math cohorts before Native serving."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from random import Random
import re

from ..pd_tts_salience_workload_reduction.quality import boxed
from ..pdv_capacity_aware_placement.cohorts import load_rows, receipt, revised, sha
from ..pdv_feedback_aware_placement.workloads import convert, read
from ..pdv_uncertainty_aware_placement.datasets import REVISIONS, fingerprint, take


SOURCES = REVISIONS | {"aime": ("gneubig/aime-1983-2024", "8d5c803ed4bc31a551565a90d235d7e214bae43e")}
SIZES = dict(math=(64, 128, 128, 256, 192), omni=(48, 72, 48, 144, 64),
             aime=(48, 96, 96, 192, 96))
SPLITS = ("warm", "profile", "dev", "final", "confirm")


def history(roots):
    seen = set()
    receipts = {}
    for folder in roots:
        for p in sorted(folder.rglob("*.json")):
            if p.is_symlink():
                continue
            doc = json.loads(p.read_text())
            rows = doc.get("rows", []) if isinstance(doc, dict) else doc
            questions = [r["question"] for r in rows if isinstance(r, dict) and
                         isinstance(r.get("question"), str)] if isinstance(rows, list) else []
            if questions:
                seen.update(map(fingerprint, questions))
                receipts[str(p)] = sha(p)
        # Include the previously used source MATH-500, not every raw dataset.
        for p in sorted(folder.glob("math500.jsonl")):
            seen.update(fingerprint(r.get("problem") or r["question"]) for r in read(p))
            receipts[str(p)] = sha(p)
    return seen, receipts


def candidates(name, path, excluded):
    if name == "aime":
        with path.open(newline="", encoding="utf-8-sig") as f:
            raw = list(csv.DictReader(f))
        raw = [dict(problem=r["Question"], answer=r["Answer"], level=int(r["Year"])//5,
                    year=int(r["Year"]), id=r["ID"]) for r in raw if r["Year"].isdigit()]
    else:
        raw = read(path)
    buckets = defaultdict(list)
    counts = Counter()
    used = set(excluded)
    for i, r in enumerate(raw):
        question = r.get("problem")
        if not isinstance(question, str) or not question.strip():
            counts["empty"] += 1
            continue
        qid = fingerprint(question)
        if qid in used:
            counts["duplicate_or_excluded"] += 1
            continue
        if name == "omni":
            answer = str(r["answer"]).strip()
            level = float(r["difficulty"])
            if level < 4 or not re.fullmatch(r"[+-]?\d+", answer):
                counts["out_of_scope"] += 1
                continue
            band = str(min(int(level), 6))
        elif name == "aime":
            answer = str(r["answer"]).strip()
            if r["year"] >= 2024 or not re.fullmatch(r"\d{1,3}", answer):
                counts["out_of_scope"] += 1
                continue
            band = str(r["level"])
        else:
            answer = r.get("answer") or boxed(r.get("solution", ""))
            if not answer:
                counts["missing_answer"] += 1
                continue
            band = str(r["level"]).replace("Level ", "")
        item = convert(f"pdvs_{name}", dict(r, answer=answer), i)
        item.update(difficulty=band, normalized_question_sha256=qid)
        if name == "aime":
            item["aime_year"] = r["year"]
        buckets[band].append(item)
        used.add(qid)
        counts["available"] += 1
    return buckets, counts


def prepare(out, sources, roots, seed):
    prior, receipts = history(roots)
    if not receipts:
        raise ValueError("No historical manifests found.")
    # Allocate Omni first: its integer-label subset has the smallest supply.
    used = set(prior)
    groups, meta = {}, {}
    for offset, name in enumerate(("omni", "math", "aime")):
        source = sources[name]
        buckets, counts = candidates(name, source, used)
        if counts["available"] < sum(SIZES[name]):
            raise ValueError(f"{name}: {counts['available']} available, need {sum(SIZES[name])}.")
        rng = Random(seed+10000*offset)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        repo, revision = SOURCES[name]
        source_info = dict(dataset=name, repository=repo, revision=revision,
                           source=str(source), source_sha256=sha(source), counts=counts)
        meta[name] = source_info
        for i, (split, size) in enumerate(zip(SPLITS, SIZES[name], strict=True)):
            key = f"pdvs_{name}_{split}"
            seq = seed+10000*offset+i
            items = revised(take(buckets, size, rng), key, seq)
            used.update(r["normalized_question_sha256"] for r in items)
            groups[key] = dict(source_info, split=split, seed=seq, rows=items,
                               unique_questions=size)
            if split != "warm":
                # Prefix profiles use a prefix of this exact 512-arrival plan.
                groups[key+"_load512"] = dict(groups[key], rows=load_rows(items, 512, seq+512))
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for stem, doc in groups.items():
        path = out/(stem+".json")
        receipt(path, doc)
        files[stem] = dict(sha256=sha(path), split=doc["split"], rows=len(doc["rows"]),
                           unique_questions=doc["unique_questions"])
    receipt(out/"split_receipt.json", dict(seed=seed, sources=meta,
        historical_manifests=receipts, historical_unique=len(prior), files=files,
        normalized_overlap_with_prior=0, overlap_between_base_splits=0,
        boundary="Normalized question text only. This is not a pretraining or semantic duplicate audit."))
    print(json.dumps({k: v["unique_questions"] for k, v in files.items() if "load" not in k}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("math", "omni", "aime", "out"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--historical", action="append", required=True, type=Path)
    p.add_argument("--seed", type=int, default=812803)
    a = p.parse_args()
    prepare(a.out, {k: getattr(a, k) for k in SOURCES}, a.historical, a.seed)


if __name__ == "__main__":
    main()
