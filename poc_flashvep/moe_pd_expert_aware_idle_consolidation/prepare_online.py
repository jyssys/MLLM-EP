"""Use one frozen prompt roster and Poisson trace for every Fixed output length."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    data = json.loads(args.source.read_text())
    if len(data["requests"]) < 128 or any(row["input_tokens"] != 16384 for row in data["requests"]):
        raise ValueError("Expected the pinned 16K N128 roster")
    args.out.mkdir(parents=True, exist_ok=False)
    for count in (64, 128):
        for output in (16, 32, 64, 128, 256):
            path = args.out / f"fixed{output}-n{count}.json"
            cohort = {**data, "source_trace_sha256": digest, "fixed_output": output,
                      "requests": [row | {"output_tokens": output} for row in data["requests"][:count]]}
            path.write_text(json.dumps(cohort, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
