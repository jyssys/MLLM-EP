"""Freeze output-only ablations and longer Poisson repeats using the same prompt IDs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from ..pd_sd_composability_discovery.workloads import arrivals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("frozen", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for tag, lengths in (("long", (16384, 128)), ("short", (4096, 256))):
        n_in, n_out = lengths
        source = (args.frozen / f"{n_in}x{n_out}-n128.json").read_bytes()
        whole = json.loads(source)
        lineage = sha256(source).hexdigest()

        def save(name, rows):
            path = args.out / name
            data = json.dumps(whole | {"requests": rows, "parent_sha256": lineage},
                              separators=(",", ":")).encode()
            path.write_bytes(data)
            manifest[name] = {"sha256": sha256(data).hexdigest(), "n": len(rows), "source_sha256": lineage}

        for size in (16, 64, 128, 256, 512):
            rows = [row | {"output_tokens": size} for row in whole["requests"]]
            save(f"{tag}-out{size}.json", rows)
        sequence = (row | {"request_id": f"repeat{repeat}/{row['request_id']}", "repeat": repeat}
                    for repeat in range(4) for row in whole["requests"])
        repeated = [row | {"arrival_unit_s": timestamp} for row, timestamp in zip(sequence, arrivals(260111))]
        save(f"{tag}-n512.json", repeated)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
