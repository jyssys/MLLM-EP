#!/usr/bin/env python3
"""Verify that the producer log balances every audited KV hold and release."""
import argparse
import json
from pathlib import Path
import re


EVENT = re.compile(r"PCP_KV_(HOLD|RELEASE_ELIGIBLE) id=(\S+) blocks=(\d+) held_blocks=(\d+)")


def verify(lines):
    active, seen = {}, set()
    held = released = peak = 0
    for line in lines:
        match = EVENT.search(line)
        if not match:
            continue
        event, request_id, size, expected = match.groups()
        size, expected = int(size), int(expected)
        if event == "HOLD":
            if request_id in seen:
                raise ValueError(f"Duplicate hold: {request_id}")
            seen.add(request_id)
            active[request_id] = size
            held += size
        elif active.pop(request_id, None) != size:
            raise ValueError(f"Unmatched release: {request_id}")
        else:
            released += size
        if sum(active.values()) != expected:
            raise ValueError("Block count does not agree with producer's hold log")
        peak = max(peak, expected)
    if not seen or active:
        raise ValueError(f"Expected complete hold log. Observed {len(seen)} holds, with {len(active)} pending.")
    return {"requests": len(seen), "logical_blocks_held": held,
            "logical_blocks_released": released, "peak_pending_blocks": peak}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open() as lines:
        print(json.dumps(verify(lines), sort_keys=True))


if __name__ == "__main__":
    main()
