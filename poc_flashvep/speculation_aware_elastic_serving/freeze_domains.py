"""Freeze matched high/low commit-yield cohorts using a separate PD calibration."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from statistics import mean


REQUEST = re.compile(r"(?:^|-)pd-study-(\d+):D(?:$|-)")


def freeze(source, receipt, out, name):
    frozen = json.loads(source.read_text())
    resolved = defaultdict(list)
    for role, workers in json.loads(receipt.read_text()).items():
        if not role.startswith("D"):
            continue
        for worker in workers:
            for identifier, stats in worker["geometry"]["requests"].items():
                match = REQUEST.search(identifier)
                if match is None or stats.get("verify_commits", 0) == 0:
                    continue
                index = int(match[1])
                original = frozen["requests"][index]
                if stats["tokens"] != original["output_tokens"]:
                    continue
                domain = original["request_id"].split("/")[2]
                score = stats["verify_tokens"] / stats["verify_commits"]
                resolved[domain].append((score, index))
    domains = {r["request_id"].split("/")[2] for r in frozen["requests"]}
    if domains != set(resolved) or any(len(each) < 16 for each in resolved.values()):
        raise ValueError("The independent calibration lacks a balanced set of completed requests")
    if len({index for items in resolved.values() for _, index in items}) != sum(map(len, resolved.values())):
        raise ValueError("Duplicate original request in D calibration")

    per_domain = min(len(each) // 2 for each in resolved.values())
    ordered = {domain: sorted(items) for domain, items in resolved.items()}
    rng = Random(20261201)
    order = [(domain, i) for domain in sorted(ordered) for i in range(per_domain)]
    rng.shuffle(order)
    slots = order * (128 // len(order))
    if len(slots) < 64:
        raise ValueError("Fewer than 64 arrivals after matching calibration strata")
    arrival = 0.0
    offsets = []
    for _ in slots:
        arrival += rng.expovariate(1.0)
        offsets.append(arrival)
    result = {}
    for tag, offset in (("slow", 0), ("fast", -per_domain)):
        measured = [ordered[d][i + offset] for d, i in slots]
        entries = []
        for pos, ((cost, index), start) in enumerate(zip(measured, offsets, strict=True)):
            original = frozen["requests"][index]
            entries.append(original | {"request_id": f"{pos:03d}/" + original["request_id"].split("/", 1)[1],
                                       "arrival_unit_s": start})
        path = out / f"{name}-{tag}.json"
        trace = {k: v for k, v in frozen.items() if k != "requests"}
        trace.update(requests=entries, regime=f"{name}-{tag}-equal-domain-weight",
                     unique_token_sequences=len({r["input_sha256"] for r in entries}))
        path.write_text(json.dumps(trace, separators=(",", ":")) + "\n")
        result[tag] = {"file": path.name, "calibration_mean_commit": mean(cost for cost, _ in measured),
                       "calibration_indices": [i for _, i in measured], "sha256": sha256(path.read_bytes()).hexdigest()}
    result.update(source_sha256=sha256(source.read_bytes()).hexdigest(), calibration=str(receipt),
                  calibration_sha256=sha256(receipt.read_bytes()).hexdigest(), per_domain=per_domain,
                  n=len(slots), domains=sorted(ordered), seed=20261201)
    (out / f"{name}-selection.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("eagle3", "dflash"), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    freeze(args.source, args.receipt, args.out, args.method)


if __name__ == "__main__":
    main()
