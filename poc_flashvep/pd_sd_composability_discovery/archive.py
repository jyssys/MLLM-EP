"""Package experimental records, phase logs and hardware receipts."""

import argparse
import json
from pathlib import Path

from ..disaggregated_hybrid_inference_discovery.archive import hash_file, roll_archive


SUFFIXES = {".csv", ".json", ".jsonl", ".log", ".prom", ".txt"}


def paths(root):
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "state" / "environment.json").is_file():
            for child in sorted(path.rglob("*")):
                if (child.is_file() and not child.is_symlink() and child.suffix in SUFFIXES
                        and not child.name.startswith("restored_burner_gpu")):
                    yield child
        elif path.is_file() and (path.suffix == ".log" or path.name.startswith("practical-choice-") or path.name in {
            "environment.json", "final_gpu_state.json", "calibration_contract.json",
            "factorial_contract.txt", "factorial_cache_gib.tsv", "task-quality.json", "moe-calibration.json",
            "moe-eagle3-choice.json", "frozen_input_receipt.json",
        }):
            yield path
    yield from sorted((root / "model-assets").glob("*/checkpoint-receipt.json"))
    candidate = root / "runtime-candidates/sglang"
    for name in ("requirements.lock", "nixl-install.json", "router-install.json", "cuda130-install.json"):
        if (receipt := candidate / name).is_file():
            yield receipt
    if (manifest := root / "workloads/manifest.json").is_file():
        yield manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    sources = [(file, file.relative_to(args.root), hash_file(file)) for file in paths(args.root)]
    if not sources:
        raise ValueError("No evidence exists at the supplied root")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    roll_archive(sources, args.out)
    manifest = {"name": args.out.name, "sha256": hash_file(args.out),
                "files": [{"path": str(destination), "sha256": digest, "bytes": file.stat().st_size}
                          for file, destination, digest in sources]}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
