"""Record provenance and rebuild checks without publishing input tokens."""

import argparse
import json
from pathlib import Path

from .freeze import digest


def receipt(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    summary = {key: value for key, value in manifest.items() if key not in {"rows", "warmups"}}
    for group in ("rows", "warmups"):
        records = []
        for row in manifest[group]:
            record = {key: value for key, value in row.items() if key != "prompt"}
            record["prompt_tokens"] = len(row["prompt"])
            hash_value = digest(json.dumps(row["prompt"], separators=(",", ":")).encode())
            if row.get("prompt_sha256") != hash_value:
                raise ValueError(f"Input token SHA mismatch: {row['id']}")
            records.append(record)
        summary[group] = records
    summary.update(manifest_file=path.name, manifest_sha256=digest(raw))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.output.open("x") as out:
        json.dump({path.stem: receipt(path) for path in args.manifests}, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
