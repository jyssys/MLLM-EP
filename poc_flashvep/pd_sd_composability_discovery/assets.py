"""Materialize and verify the fixed public drafter checkpoints."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


DRAFTERS = {
    "dense-dflash": ("z-lab/Qwen3-8B-DFlash-b16", "9b41424b7109f9c5413454f481b09a82b85333f4"),
    "dense-sglang-eagle3": ("ernie-research/DCore-EAGLE3-Qwen3-8B", "b39f9a443752f02421c09e4487c3a4afc2fe5421"),
    "moe-dflash": ("RedHatAI/Qwen3-30B-A3B-speculator.dflash", "edcff83783141eb9383e2bd6c33610d9a3104288"),
    "moe-eagle3": ("RedHatAI/Qwen3-30B-A3B-speculator.eagle3", "6afc5aa2477b923467fb9a8d906782b984a9a6ba"),
}


def materialize(location, name):
    repo, revision = DRAFTERS[name]
    info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=False)
    if info.sha != revision:
        raise RuntimeError(f"Unexpected checkpoint revision for {repo}")
    path = location / name
    snapshot_download(repo, revision=revision, local_dir=path, token=False, max_workers=3,
                      allow_patterns=["*.safetensors", "*.json", "README.md"])
    records = []
    for weights in sorted(path.glob("*.safetensors")):
        remote = next(f for f in info.siblings if f.rfilename == weights.name)
        with weights.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if weights.stat().st_size != remote.size or not remote.lfs or remote.lfs.sha256 != digest:
            raise ValueError(f"Weight fingerprint mismatch for {repo}/{weights.name}")
        records.append({"name": weights.name, "size_bytes": remote.size, "sha256": digest})
    if not records:
        raise ValueError(f"No original safetensors found in {repo}")
    with (path / "config.json").open("rb") as stream:
        config_digest = file_digest(stream, "sha256").hexdigest()
    receipt = {"repo": repo, "revision": revision, "weights": records, "config_sha256": config_digest}
    (path / "checkpoint-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(name, revision, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("assets", nargs="+", choices=DRAFTERS)
    args = parser.parse_args()
    for name in args.assets:
        materialize(args.out, name)


if __name__ == "__main__":
    main()
