"""Freeze matched native GPU experiments using separately collected routing."""

import argparse
import json
from pathlib import Path

import numpy as np


def expert_bits(ids):
    masks = np.zeros((*ids.shape[:-1], 2), dtype=np.uint64)
    for slot in range(ids.shape[-1]):
        experts = ids[..., slot].astype(np.uint64)
        bit = np.left_shift(np.uint64(1), experts % 64)
        masks[..., 0] |= np.where(experts < 64, bit, 0)
        masks[..., 1] |= np.where(experts >= 64, bit, 0)
    return masks


def union_size(bits):
    return np.bitwise_count(np.bitwise_or.reduce(bits, axis=0)).sum(axis=-1)


def partition(masks, batch_size, direction, seed):
    rng = np.random.default_rng(seed)
    count = len(masks)

    def score(group):
        return int(union_size(masks[group]).sum())

    best_score = None
    for _ in range(4):
        groups = rng.permutation(count).reshape(-1, batch_size)
        scores = np.array([score(group) for group in groups])
        for _ in range(650):
            left, right = rng.choice(len(groups), size=2, replace=False)
            i, j = rng.integers(batch_size, size=2)
            groups[left, i], groups[right, j] = groups[right, j], groups[left, i]
            left_score, right_score = score(groups[left]), score(groups[right])
            improvement = scores[left] + scores[right] - left_score - right_score
            if improvement * direction > 0:
                scores[left], scores[right] = left_score, right_score
            else:
                groups[left, i], groups[right, j] = groups[right, j], groups[left, i]
        total = int(scores.sum())
        if best_score is None or total * direction < best_score * direction:
            best_score, best = total, groups.copy()
    return [sorted(group.tolist()) for group in best]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 4, 8, 16])
    args = parser.parse_args()
    rng = np.random.default_rng(20261129)
    manifest = {}
    receipt = {}
    with np.load(args.routes) as source:
        lengths = sorted({int(key.split("_")[1]) for key in source.files})
        for length in lengths:
            keys = sorted((key for key in source.files if key.startswith(f"decode_{length}_")),
                          key=lambda key: int(key.rsplit("_", 1)[1]))
            masks = expert_bits(np.stack([source[key] for key in keys]))
            sizes = args.sizes if length == 16384 else [4]
            for size in sizes:
                if len(keys) < size * 2 or len(keys) % size:
                    raise ValueError("Matched partitions require at least two complete groups")
                label = f"{length}/{size}"
                manifest[label] = {
                    "high": partition(masks, size, +1, 1729 + size),
                    "low": partition(masks, size, -1, 2079 + size),
                    "random": [sorted(group.tolist()) for group in rng.permutation(len(keys)).reshape(-1, size)],
                }
                receipt[label] = {
                    policy: float(np.mean([union_size(masks[group]).mean() for group in groups]))
                    for policy, groups in manifest[label].items()
                }
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    args.output.with_suffix(".scoring.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
