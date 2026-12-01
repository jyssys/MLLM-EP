"""Select observed first greedy branches and retain their original common prefix."""

import argparse
import json
from pathlib import Path

from ..pd_sd_composability_discovery.analyze import rows, success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "trial", "source", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    args = parser.parse_args()
    reference = {r["id"]: r for r in rows(args.reference) if success(r)}
    source = {r["request_id"]: r["prompt_token_ids"] for r in json.loads(args.source.read_text())["requests"]}
    replay = []
    for trial in sorted(rows(args.trial), key=lambda r: r["arrival"]):
        ident = trial["id"]
        if not success(trial) or ident not in reference:
            continue
        left, right = reference[ident]["tokens"], trial["tokens"]
        first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
        if first is None or first == 0 or first + args.width - 1 > len(right):
            continue
        replay.append({
            "request": ident, "position": first, "observed_ar": left[first], "observed_sd": right[first],
            "prompt": source[ident] + left[:first - 1], "seed": left[first - 1],
            "draft": right[first:first + args.width - 1],
        })
        if len(replay) >= 8:
            break
    with args.out.open("x") as handle:
        json.dump(replay, handle, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    main()
