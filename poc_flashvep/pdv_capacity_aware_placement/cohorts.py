"""Freeze disjoint calibration, development, and new math evidence."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from random import Random

from ..pdv_feedback_aware_placement.workloads import convert, key, read


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def receipt(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def distinct(rows):
    return list({key(r["question"]): r for r in reversed(rows)}.values())


def ids(rows):
    return {key(r["question"]) for r in rows}


def revised(rows, namespace, seed):
    rng = Random(seed)
    return [dict(r, id=f"{namespace}:{i}:{r['source_row']}", seed=rng.randrange(1, 2**31))
            for i, r in enumerate(rows)]


def load_rows(rows, n, seed):
    """Repeat the same mix, and vary order and sampling seeds, not unique problem count."""
    if not rows or n < len(rows):
        raise ValueError("A sustained cohort must contain at least one full block.")
    rng = Random(seed)
    result = []
    while len(result) < n:
        for r in rng.sample(rows, len(rows)):
            result.append(dict(r, id=f"{r['id']}@load{len(result)}", source_problem_id=r["id"],
                               seed=rng.randrange(1, 2**31)))
            if len(result) == n:
                break
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("math500", "prior", "dense-prior", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=912031)
    a = p.parse_args()
    prior_paths = [*sorted(a.prior.glob("math500*.json")), *sorted(a.dense_prior.glob("math500*.json"))]
    prior = {str(path): json.loads(path.read_text()) for path in prior_paths}
    seen = set().union(*(ids(x["rows"]) for x in prior.values()))
    raw = [convert("math500", r, i) for i, r in enumerate(read(a.math500))]
    warm = prior[str(a.prior / "math500_cal.json")]["rows"]
    development = [r for r in raw if key(r["question"]) in seen - ids(warm)]
    fresh = [r for r in raw if key(r["question"]) not in seen]
    rng = Random(a.seed)
    rng.shuffle(development)
    rng.shuffle(fresh)
    if len(warm) != 32 or len(development) < 288 or len(fresh) < 64:
        raise ValueError(f"Invalid cohort sizes warm={len(warm)} dev={len(development)} new={len(fresh)}")
    groups = {
        "cap_warm": (warm, "warm"), "cap_cal": (development[:96], "calibration"),
        "cap_dev": (development[96:192], "development"),
        "cap_replay": (development[192:288], "replay"), "cap_math500_new": (fresh, "final_reserved"),
    }
    hashes = [ids(rows) for rows, _ in groups.values()]
    if any(a & b for i, a in enumerate(hashes) for b in hashes[i+1:]):
        raise ValueError("Cohorts overlap after question normalization.")
    source = dict(task="math500", revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
                  source_name=a.math500.name, source_sha256=sha(a.math500))
    meta = dict(seed=a.seed, previously_declared_unique=len(seen),
                historical_manifests={str(path): sha(path) for path in prior_paths}, cohorts={})
    a.out.mkdir(parents=True, exist_ok=True)
    for i, (name, (items, split)) in enumerate(groups.items()):
        path = a.out / (name + ".json")
        rows = revised(distinct(items), name, a.seed+i)
        receipt(path, dict(source, split=split, seed=a.seed+i, rows=rows))
        meta["cohorts"][name] = dict(split=split, unique=len(rows), sha256=sha(path))
        if split in ("development", "calibration", "replay"):
            for n in (512, 1024, 2048):
                target = a.out / f"{name}_load{n}.json"
                receipt(target, dict(source, split=split+"_load", seed=a.seed+i+n, source_cohort=sha(path),
                                     unique_questions=len(rows), rows=load_rows(rows, n, a.seed+i+n)))
    receipt(a.out/"cohort_split_receipt.json", meta)
    print(json.dumps({k:v["unique"] for k,v in meta["cohorts"].items()}))


if __name__ == "__main__":
    main()
