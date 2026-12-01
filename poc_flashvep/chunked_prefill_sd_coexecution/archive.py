"""Preserve raw records in checksummed GitHub-sized volumes."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import tarfile

from ..disaggregated_hybrid_inference_discovery.archive import hash_file, roll_archive
from ..pd_sd_composability_discovery.archive import paths


LIMIT = 95 * 2**20


def groups(source, capacity):
    current, size = [], 0
    for item in source:
        value = item[0].stat().st_size
        if current and value + size > capacity:
            yield current
            current, size = [], 0
        current.append(item)
        size += value
    if current:
        yield current


def pack(entries, out, compressed_limit=LIMIT):
    if not entries:
        raise ValueError("Provide raw evidence from at least one experiment")
    pending = list(groups(entries, 330 * 2**20))
    manifest = []
    index = 1
    while pending:
        members = pending.pop(0)
        file = out / f"raw-{index:02}.tar.gz"
        roll_archive(members, file)
        if file.stat().st_size > compressed_limit:
            if len(members) == 1:
                raise ValueError(f"Single compressed receipt exceeds the checked size limit: {members[0][1]}")
            mid = len(members) // 2
            pending[0:0] = [members[:mid], members[mid:]]
            continue
        hashes = {str(relative): digest for _, relative, digest in members}
        with tarfile.open(file, "r|gz") as archive:
            for member in archive:
                content = archive.extractfile(member)
                if content is None or file_digest(content, "sha256").hexdigest() != hashes.pop(member.name):
                    raise RuntimeError(f"Archive verification failure at {member.name}")
        if hashes:
            raise RuntimeError(f"Archive verification is missing {len(hashes)} entries")
        manifest.append({
            "archive": file.name, "sha256": hash_file(file), "bytes": file.stat().st_size,
            "files": [{"path": str(relative), "sha256": digest, "bytes": source.stat().st_size}
                      for source, relative, digest in members],
        })
        index += 1
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    extras = [
        args.root / "workloads/sharegpt-natural.json",
        args.root / "workloads/long-out64.json",
        *(args.root / "workloads").glob("*-n512.json"),
        args.root / "phase-aware-selected.tsv",
        args.root / "phase-aware-promoted.tsv",
        *(args.root / "runtime-candidates/vllm034").glob("*"),
        *(args.root / "workloads").glob("divergence-*.json"),
    ]
    sources = sorted(set(paths(args.root)) | {p for p in extras if p.is_file()})
    entries = [(file, file.relative_to(args.root), hash_file(file)) for file in sources]
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = pack(entries, args.out)
    (args.out / "raw.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
