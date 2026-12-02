"""Freeze length-matched crossover controls and unranked natural serving traces."""

import argparse
from collections import Counter, defaultdict
from itertools import accumulate, permutations
import json
from pathlib import Path
from random import Random
from statistics import fmean

from ..speculation_aware_elastic_serving.fixed_workloads import digest, read, save
from ..speculation_aware_elastic_serving.temporal import distribution


def eligible(source, lower, upper):
    return [r for r in read(source)["requests"] if lower <= r["input_tokens"] < upper]


def unique_documents(rows):
    by_document = {}
    for row in rows:
        by_document.setdefault(row["document_sha256"], row)
    return list(by_document.values())


def match_ranges(low, high, width, seed):
    groups = []
    for values in (low, high):
        buckets = defaultdict(list)
        for row in values:
            buckets[row["input_tokens"] // width].append(row)
        groups.append(buckets)
    left, right = groups
    rng = Random(seed)
    pairs = []
    for bucket in sorted(left.keys() & right.keys()):
        count = min(len(left[bucket]), len(right[bucket]))
        selected = [sorted(rng.sample(group[bucket], count), key=lambda row: row["input_tokens"])
                    for group in groups]
        pairs.extend(zip(*selected, strict=True))
    rng.shuffle(pairs)
    return pairs


def annotate(row, index, time, stratum, phase, output):
    info = {"request_id": f"{index:06d}/{row['request_id']}", "arrival_unit_s": time,
            "yield_stratum": stratum, "phase": phase}
    if output:
        info["output_tokens"] = output
    return row | info


def control(args):
    left = eligible(args.low, args.minimum, args.maximum)
    right = eligible(args.high, args.minimum, args.maximum)
    if args.distinct_documents:
        left, right = unique_documents(left), unique_documents(right)
    pairs = match_ranges(left, right, args.bin_width, args.selection_seed)
    if len(pairs) < args.count:
        raise ValueError(f"Only {len(pairs)} document-matched prompt pairs for N={args.count}; {len(left)}/{len(right)} eligible")
    if args.output < 16:
        raise ValueError("A fixed-output control requires at least 16 generated tokens")
    output = None if args.natural_output else args.output
    pairs = pairs[:args.count]
    sources = {"low": args.low, "high": args.high}
    common = {"kind": "constructed_eos" if args.natural_output else "controlled", "fixed_output": output,
              "original_input_tokens": True, "distinct_documents_per_lane": args.distinct_documents,
              "length_range": [args.minimum, args.maximum], "bin_width": args.bin_width,
              "matched_pairs": len(pairs), "source_sha256": {key: digest(file) for key, file in sources.items()},
              "selection_seed": args.selection_seed, "arrival_seed": args.arrival_seed,
              "source_files": {key: str(file) for key, file in sources.items()},
              "admission_policy": "labels selected on independent calibration; final yields excluded from prompt selection"}
    pool = dict(zip(sources, map(list, zip(*pairs, strict=True)), strict=True))
    rng = Random(args.arrival_seed)
    arrivals = list(accumulate(rng.expovariate(1) for _ in pairs))
    for stratum, rows in pool.items():
        requests = [annotate(row, i, t, stratum, 0, output)
                    for i, (t, row) in enumerate(zip(arrivals, rows, strict=True))]
        save(args.out / f"{args.name}-{stratum}.json", requests, **common, sequence=[stratum])
    center = [pairs[i][i % 2] for i in range(len(pairs))]
    requests = [annotate(row, i, t, "high" if i % 2 else "low", 0, output)
                for i, (t, row) in enumerate(zip(arrivals, center, strict=True))]
    save(args.out / f"{args.name}-mixed.json", requests, **common, sequence=["mixed"])

    if args.phase_seconds:
        if not args.qps or args.phase_seconds <= 0:
            raise ValueError("Phase timings require a positive duration and offered QPS")
        forward = ("low", "high", "low", "high")
        reverse = forward[::-1]
        choices = sorted(set(permutations(forward)) - {forward, reverse})
        randomized = Random(args.arrival_seed + 1).choice(choices)
        for schedule, sequence in (("forward", forward), ("reverse", reverse), ("permuted", randomized)):
            interleaved = continuous(pool, sequence, args.qps, args.phase_seconds, args.arrival_seed, output)
            save(args.out / f"{args.name}-{schedule}.json", interleaved, **common, sequence=sequence,
                 offered_qps=args.qps, phase_seconds=args.phase_seconds,
                 distinct_prompts=len({row["prompt_sha256"] for row in interleaved}))
    receipt = {"eligible": [len(left), len(right)], "matching": common,
               "absolute_input_token_difference": distribution(abs(a["input_tokens"] - b["input_tokens"]) for a, b in pairs),
               "matched_inputs": {key: distribution(r["input_tokens"] for r in values) for key, values in pool.items()}}
    (args.out / f"{args.name}-matching.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: receipt[key] for key in ("eligible", "absolute_input_token_difference", "matched_inputs")}))


def continuous(pool, sequence, qps, seconds, seed, output):
    rng = Random(seed)
    limit = seconds * qps
    counts = Counter()
    requests = []
    for phase, lane in enumerate(sequence):
        t = rng.expovariate(1)
        while t < limit:
            # Repeat only after exhausting the distinct held-out set. Occurrences
            # keep distinct request IDs, and the receipt counts repeated prompts.
            row = pool[lane][counts[lane] % len(pool[lane])]
            requests.append(annotate(row, len(requests), phase * limit + t, lane, phase, output))
            counts[lane] += 1
            t += rng.expovariate(1)
    return requests


def natural(args):
    rows = eligible(args.source, args.minimum, args.maximum)
    if len(rows) < args.count:
        raise ValueError(f"Only {len(rows)} original source-ordered prompts for N={args.count}")
    # Consume a contiguous range of eligible entries with the original order.
    rows = rows[args.start:args.start + args.count]
    if len(rows) != args.count:
        raise ValueError("Requested range extends past the source pool")
    rng = Random(args.arrival_seed)
    clock = accumulate(rng.expovariate(1) for _ in rows)
    requests = [annotate(row, i, t, "unranked", 0, None) for i, (row, t) in enumerate(zip(rows, clock, strict=True))]
    save(args.out / f"{args.name}.json", requests, kind="natural_eos", source_sha256=digest(args.source),
         source=str(args.source), start=args.start, arrival_seed=args.arrival_seed,
         ordering="frozen eligible source order without acceptance selection; synthetic Poisson arrivals",
         input_range=[args.minimum, args.maximum])
    print(json.dumps({"n": len(requests), "input": distribution(r["input_tokens"] for r in requests),
                      "mean_input": fmean(r["input_tokens"] for r in requests),
                      "arrival_units": requests[-1]["arrival_unit_s"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    matched = sub.add_parser("control")
    unranked = sub.add_parser("natural")
    for cli in (matched, unranked):
        cli.add_argument("--out", type=Path, required=True)
        cli.add_argument("--name", required=True)
        cli.add_argument("--count", type=int, required=True)
        cli.add_argument("--minimum", type=int, default=8192)
        cli.add_argument("--maximum", type=int, default=24576)
        cli.add_argument("--arrival-seed", type=int, default=261202)
    matched.add_argument("--low", type=Path, required=True)
    matched.add_argument("--high", type=Path, required=True)
    matched.add_argument("--bin-width", type=int, default=512)
    matched.add_argument("--selection-seed", type=int, default=551203)
    matched.add_argument("--output", type=int, default=256)
    matched.add_argument("--natural-output", action="store_true")
    matched.add_argument("--distinct-documents", action="store_true")
    matched.add_argument("--phase-seconds", type=float)
    matched.add_argument("--qps", type=float)
    unranked.add_argument("--source", type=Path, required=True)
    unranked.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.minimum < args.maximum or args.count <= 0:
        parser.error("Provide an increasing input-length interval and positive request count")
    args.out.mkdir(parents=True, exist_ok=True)
    (control if args.command == "control" else natural)(args)


if __name__ == "__main__":
    main()
