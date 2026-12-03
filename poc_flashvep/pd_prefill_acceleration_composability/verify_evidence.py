"""Recalculate saved end-to-end measurements from their per-request records."""

import argparse
import hashlib
import json
from pathlib import Path

from .benchmark import summarize


def verify(evidence):
    checked, failed, warmup_blocked = 0, 0, 0
    for path in sorted(evidence.rglob("*.json")):
        if any(part in ("frozen", "__pycache__") for part in path.relative_to(evidence).parts):
            continue
        raw = json.loads(path.read_text())
        if not isinstance(raw, dict) or not {"summary", "metrics_before", "zero", "rows"} <= raw.keys():
            continue
        if raw["summary"] is None:
            if raw["rows"]:
                raise ValueError(f"Missing metrics for populated raw results: {path}")
            warmup_blocked += 1
            continue
        result = summarize(raw["rows"], raw["zero"])
        if result != raw["summary"]:
            keys = set(result) | set(raw["summary"])
            different = sorted(key for key in keys if result.get(key) != raw["summary"].get(key))
            raise ValueError(f"Raw metric verification failed for {path}: {different}")
        checked += 1
        failed += result["failed"]
    if checked == 0:
        raise ValueError("No measurement records were found")
    return dict(measured_cohorts_recomputed=checked, failed_requests_retained=failed,
                warmup_blocked_cohorts=warmup_blocked)


def verify_manifests(receipts, manifests):
    count = 0
    for receipt in sorted(receipts.glob("*.json")):
        record = json.loads(receipt.read_text())
        path = manifests / receipt.name
        with path.open("rb") as source:
            observed = hashlib.file_digest(source, "sha256").hexdigest()
        if observed != record["frozen_manifest_sha256"]:
            raise ValueError(f"Frozen manifest hash mismatch: {path}")
        count += 1
    if count == 0:
        raise ValueError(f"No workload receipts found in {receipts}")
    return count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--full-dense-manifests", type=Path)
    args = cli.parse_args()
    result = verify(args.directory)
    if args.full_dense_manifests:
        result["dense_workload_hashes_verified"] = verify_manifests(
            args.directory / "workloads", args.full_dense_manifests
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
