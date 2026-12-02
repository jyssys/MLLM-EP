"""Freeze matched worker assignments from the held-out trace's prior-calibration labels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def assignments(requests, replicas):
    if replicas not in (2, 4, 8) or len(requests) % (4 * replicas):
        raise ValueError("Use complete alternating domain blocks with an even number of replicas")
    if [r["yield_stratum"] for r in requests] != ["low", "high"] * (len(requests) // 2):
        raise ValueError("The frozen trace must alternate the independently assigned groups")
    maps = {"spread": [], "paired-completion": []}
    for index in range(len(requests)):
        block, position = divmod(index, 2 * replicas)
        pair, stratum = divmod(position, 2)
        maps["spread"].append((pair + block) % replicas)
        maps["paired-completion"].append((2 * (pair // 2) + stratum + block) % replicas)
    return maps


def freeze(trace, replicas, n):
    contents = trace.read_bytes()
    requests = json.loads(contents)["requests"][:n]
    if len(requests) != n:
        raise ValueError("The placement table must cover every offered request")
    maps = assignments(requests, replicas)
    receipts = {}
    for name, route in maps.items():
        per_rank = [Counter() for _ in range(replicas)]
        for rank, request in zip(route, requests, strict=True):
            per_rank[rank].update({request["yield_stratum"]: 1,
                                  "input_tokens": request["input_tokens"], "output_budget": request["output_tokens"]})
        if any((row["low"], row["high"]) != (n // (2 * replicas),) * 2 for row in per_rank):
            raise ValueError("The two assignments must preserve worker-level domain totals")
        receipts[name] = per_rank
    return {"trace_sha256": sha256(contents).hexdigest(), "n": n, "replicas": replicas,
            "routes": maps, "assigned_work": receipts,
            "control": "Same held-out requests and arrivals. Only prior domain labels and order set worker assignments."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replicas", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args()
    result = freeze(args.trace, args.replicas, args.n)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
