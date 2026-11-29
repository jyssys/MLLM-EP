"""Resolve the four tested draft checkpoint revisions for an offline GPU run."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


ASSETS = {
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "qwen3-8b-eagle3": ("RedHatAI/Qwen3-8B-speculator.eagle3", "08610ffa01dd9f16731fe8f627b85905b6aa51c4"),
    "qwen25-vl-3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3"),
    "qwen25-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--asset", action="append", choices=tuple(ASSETS))
    args = parser.parse_args()
    for name in args.asset or ASSETS:
        repo, revision = ASSETS[name]
        location = args.out / name
        snapshot_download(repo, revision=revision, local_dir=location,
                          allow_patterns=["*.safetensors", "*.json", "*.txt", "*.tiktoken", "*.jinja", "*.model", "*.py"])
        weights = [{"name": path.name, "bytes": path.stat().st_size} for path in sorted(location.glob("*.safetensors"))]
        if not weights:
            raise ValueError(f"Missing pinned weight shards for {repo}")
        (location / "checkpoint-receipt.json").write_text(json.dumps({
            "repo": repo, "revision": revision, "weights": weights,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
