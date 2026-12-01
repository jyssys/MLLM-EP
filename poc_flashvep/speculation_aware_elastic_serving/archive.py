"""Preserve experiment evidence in verified volumes under the repository file limit."""

import argparse
import json
from pathlib import Path

from ..chunked_prefill_sd_coexecution.archive import pack
from ..disaggregated_hybrid_inference_discovery.archive import hash_file
from ..pd_sd_composability_discovery.archive import paths


def borrowed_inputs(root):
    server = root.parent
    folders = [server / name for name in ("h200_resource_pd_runs/frozen", "h200_composability_runs/workloads",
                                          "h200_chunked_sd_runs/workloads")]
    source_hashes = {}
    for control in root.glob("*/result/controller.json"):
        args = json.loads(control.read_text())["argv"]
        for index, name in enumerate(args):
            if name != "--case":
                continue
            case, path, _ = args[index + 1].split(":", 2)
            file = Path(path).resolve()
            if not any(file.is_relative_to(folder) for folder in folders):
                continue
            if file not in source_hashes:
                source_hashes[file] = hash_file(file)
            settings = control.parent / case / "run.json"
            if settings.is_file() and json.loads(settings.read_text())["trace_sha256"] != source_hashes[file]:
                raise ValueError(f"The archived workload differs from its serving receipt: {file}")
    return [(file, Path("inputs") / file.relative_to(server), sha) for file, sha in sorted(source_hashes.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    root = args.root.resolve()
    generated = {path for path in (root / "workloads").rglob("*.json") if path.is_file() and not path.is_symlink()}
    assets = sorted(generated.union(paths(root)))
    members = [(path, path.relative_to(root), hash_file(path)) for path in assets] + borrowed_inputs(root)
    manifest = pack(members, output, compressed_limit=48 * 2**20)
    (output / "raw.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
