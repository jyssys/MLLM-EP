"""Bound what completed-Prefill signatures can predict with a held-out request set."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .grouping import expert_bits, union_size


def average_rank(values):
    _, inverses, sizes = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(sizes) - (sizes + 1) / 2)[inverses]


def correlation(left, right):
    return float(np.corrcoef(left, right)[0, 1]) if np.std(left) and np.std(right) else None


def cosine(matrix):
    flat = matrix.reshape(len(matrix), -1).astype(float, copy=True)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    flat = np.divide(flat, norms, out=np.zeros_like(flat), where=norms > 0)
    return flat @ flat.T


def select_layers(weighted, decode_hist, calibration, maximum=8):
    """Greedily rank layers by ELDR's cosine-distance correlation on calibration."""
    pair = np.triu_indices(len(calibration), 1)
    true_rank = average_rank(cosine(decode_hist[calibration])[pair])
    observed = weighted[calibration].astype(float)
    selected = []
    available = [layer for layer in range(observed.shape[1]) if np.any(observed[:, layer])]
    prior = -1.0
    while len(selected) < maximum and available:
        trial = [(correlation(average_rank(cosine(observed[:, selected + [layer]])[pair]), true_rank), layer)
                 for layer in available]
        good = [item for item in trial if item[0] is not None]
        if not good:
            break
        score, layer = max(good)
        if score < prior:
            break
        prior = score
        selected.append(layer)
        available.remove(layer)
    return selected


def greedy_groups(indices, size, score, window=8):
    """Keep the oldest anchor and choose co-runners from a bounded ready pool."""
    pending = list(indices)
    groups = []
    while pending:
        group = [pending.pop(0)]
        while len(group) < size:
            pool = pending[:window]
            best = max(pool, key=lambda item: (sum(score[item, teammate] for teammate in group),
                                               -pool.index(item)))
            pending.remove(best)
            group.append(best)
        groups.append(group)
    return groups


def admission_replay(routes, signatures, test, rng):
    masks = expert_bits(routes)
    intake = {label: expert_bits(np.argsort(counts, axis=-1, kind="stable")[..., -8:])
              for label, counts in signatures.items()}
    counts = defaultdict(list)
    for size in (2, 4):
        for _ in range(256):
            order = rng.permutation(test)
            active = order[:size - 1]
            ready = order[size - 1:size + 7]
            step = rng.integers(1, routes.shape[1], size=len(active))
            last = np.bitwise_or.reduce(masks[active, step - 1], axis=0)
            now = np.bitwise_or.reduce(masks[active, step], axis=0)
            actual = np.bitwise_count(now[None, ...] | masks[ready, 0]).sum(axis=-1).mean(axis=-1)
            counts[size, "fifo"].append(actual[0])
            counts[size, "future_routing_oracle"].append(min(actual))
            for label, candidates in intake.items():
                projected = np.bitwise_count(last[None, ...] | candidates[ready]).sum(axis=-1).mean(axis=-1)
                counts[size, label].append(actual[int(np.argmin(projected))])
    return {f"{size}/{label}": float(np.mean(values)) for (size, label), values in counts.items()}


def evaluate(profile, contract):
    indices = [entry["source_id"] for entry in contract["input_receipts"]["16384"]]
    routes = np.stack([profile[f"decode_16384_{i}"] for i in range(len(indices))])
    masks = expert_bits(routes)
    layers = np.arange(routes.shape[2])[:, None]
    hist = np.zeros((len(routes), routes.shape[2], 128), dtype=np.int32)
    for i in range(len(routes)):
        for step in routes[i]:
            np.add.at(hist[i], (layers, step), 1)

    signature = {tag: np.stack([profile[f"{tag}_16384_{i}"] for i in range(len(indices))])
                 for tag in ("full", "last", "one")}
    rng = np.random.default_rng(94513)
    order = rng.permutation(len(indices))
    partitions = [order[:len(order) // 2], order[len(order) // 2:]]
    results = []
    hardware = {f"16384/{size}": {"last_token": [], "eldr": [], "fifo": []} for size in (2, 4)}
    for split, test in enumerate(partitions):
        calibration = partitions[1 - split]
        target = np.stack([np.bitwise_count(mask[None, ...] & masks).sum(axis=-1).mean(axis=(1, 2))
                           for mask in masks])
        affinities = {}
        scores = {}
        local_pairs = np.triu_indices(len(test), 1)
        pairs = test[local_pairs[0]], test[local_pairs[1]]
        for label, counts in signature.items():
            affinities[label] = cosine(counts)
            scores[label] = {"heldout_actual_coactivation_spearman": correlation(
                average_rank(affinities[label][pairs]), average_rank(target[pairs]))}
        for base in ("full", "last"):
            counts = signature[base]
            weight = np.log((len(calibration) + 1) / (np.count_nonzero(counts[calibration], axis=0) + 1))
            weighted = weight * counts
            kept = select_layers(weighted, hist, calibration)
            label = f"eldr_{base}_idf"
            affinities[label] = cosine(weighted[:, kept]) if kept else np.zeros_like(target)
            scores[label] = {
                "nonzero_idf_fraction": float(np.count_nonzero(weight) / weight.size),
                "calibration_layers": kept,
                "heldout_actual_coactivation_spearman": correlation(
                    average_rank(affinities[label][pairs]), average_rank(target[pairs])),
            }

        # Score measured route combinations assuming all shown requests are ready together.
        # No scheduled arrivals, timing results, or Online claims are derived from this replay.
        affinities["fifo"] = np.zeros_like(target)
        affinities["future_pair_oracle"] = target
        # Keep one independently seeded arrival order for the physical repeat.
        enrolled = np.random.default_rng(1638 + split).permutation(test)
        for size in (2, 4):
            for name, tag in (("last_token", "one"), ("eldr", "eldr_full_idf"), ("fifo", "fifo")):
                groups = greedy_groups(enrolled, size, affinities[tag])
                hardware[f"16384/{size}"][name].extend([[int(i) for i in group] for group in groups])
        cost = defaultdict(list)
        for _ in range(32):
            arrival = rng.permutation(test)
            for size in (2, 4, 8):
                for label, matrix in affinities.items():
                    groups = greedy_groups(arrival, size, matrix)
                    cost[size, label].append(float(np.mean([union_size(masks[group]).mean() for group in groups])))
        results.append({
            "split": split,
            "test_source_ids": [indices[i] for i in test],
            "calibration_source_ids": [indices[i] for i in calibration],
            "prediction": scores,
            "mean_union": {f"{size}/{label}": float(np.mean(values)) for (size, label), values in cost.items()},
            "asynchronous_admission_mean_union": admission_replay(routes, signature, test, rng),
        })
    return results, hardware


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hardware-groups", type=Path)
    args = parser.parse_args()
    contract = json.loads((args.profiles / "contract.json").read_text())
    with np.load(args.profiles / "route_signatures.npz") as profile:
        results, hardware = evaluate(profile, contract)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if args.hardware_groups:
        args.hardware_groups.write_text(json.dumps(hardware, indent=2) + "\n")


if __name__ == "__main__":
    main()
