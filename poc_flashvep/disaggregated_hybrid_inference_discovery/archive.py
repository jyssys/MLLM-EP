"""Archive the research receipts and reproducible raw records without model binaries."""

import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import tarfile


ALLOWED_SUFFIXES = {".json", ".jsonl", ".prom", ".csv", ".log", ".txt"}


def hash_file(path):
    with path.open("rb") as input_file:
        return file_digest(input_file, "sha256").hexdigest()


def files(root):
    for directory in sorted(root.iterdir()):
        if directory.is_dir() and directory.name.startswith(("campaign-", "pd-ordinary-", "physical-")):
            for item in sorted(directory.rglob("*")):
                if (item.is_file() and not item.is_symlink() and item.suffix in ALLOWED_SUFFIXES and
                        not item.name.startswith("restored_burner_gpu")):
                    yield item
        elif directory.is_file() and (directory.name.endswith((".launch.log", "-download.log")) or
                                      directory.name.startswith("quality-")):
            yield directory
    for item in sorted((root / "model-assets").glob("*/checkpoint-receipt.json")):
        yield item
    for name in ("runtime_environment.json", "inputs.json", "final_gpu_state.json", "verbatim-n64.json",
                 "moe-checkpoint-prefetch.log"):
        item = root / name
        if item.is_file():
            yield item


def roll_archive(sources, filename):
    with filename.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as archive:
            for source, name, expected in sources:
                if hash_file(source) != expected:
                    raise RuntimeError(f"Evidence file changed during collection: {name}")
                metadata = tarfile.TarInfo(str(name))
                metadata.size = source.stat().st_size
                metadata.mode = 0o644
                with source.open("rb") as stream:
                    archive.addfile(metadata, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    sources = [(source, source.relative_to(args.run_root), hash_file(source)) for source in files(args.run_root)]
    if not sources:
        raise ValueError("No run evidence found")
    roll_archive(sources, args.archive)
    records = [{"path": str(name), "sha256": sha, "bytes": source.stat().st_size}
               for source, name, sha in sources]
    index = {"archive": args.archive.name, "sha256": hash_file(args.archive), "members": records}
    args.archive.with_suffix(".manifest.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    main()
