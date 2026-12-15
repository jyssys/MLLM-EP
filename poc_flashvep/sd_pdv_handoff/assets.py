"""Fetch and check pinned model and LongBench inputs outside Git."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

from ..sd_pdv_phase7.common import digest, read


LOCK = read(Path(__file__).with_name("runtime_assets.json"))


def snapshot(cache, asset, kind="models"):
    return (cache / (kind + "--" + asset["repo"].replace("/", "--"))
            / "snapshots" / asset["revision"])


def check_packages():
    if sys.version_info[:2] != (3, 14):
        raise RuntimeError("Use CPython 3.14 for the pinned wheel set.")
    for package, expected in LOCK["versions"].items():
        try:
            actual = version(package)
        except PackageNotFoundError:
            actual = "not installed"
        if actual != expected:
            raise RuntimeError(f"{package}: need {expected}, found {actual}.")


def check_model(cache, label):
    asset = LOCK["models"][label]
    path = snapshot(cache, asset)
    if not (path / "config.json").is_file() or digest(path / "config.json") != asset["config_sha256"]:
        raise ValueError(f"Missing or mismatched {label} config: {path}")
    if label == "target" and not (path / "tokenizer.json").is_file():
        raise ValueError(f"Missing target tokenizer: {path}")
    indices = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
    index = next((path / name for name in indices if (path / name).is_file()), None)
    weights = set(read(index)["weight_map"].values()) if index else {
        f.name for pattern in ("*.safetensors", "pytorch_model*.bin") for f in path.glob(pattern)}
    if not weights or not all((path / name).is_file() and (path / name).stat().st_size > 0
                              for name in weights):
        raise ValueError(f"Missing model weights: {path}")
    return path


def check_dataset(cache):
    asset = LOCK["dataset"]
    path = snapshot(cache, asset, "datasets") / asset["filename"]
    if not path.is_file() or digest(path) != asset["sha256"]:
        raise ValueError(f"Missing or mismatched LongBench archive: {path}")
    return path


def download(cache, models, dataset):
    from huggingface_hub import hf_hub_download, snapshot_download

    for label in models:
        asset = LOCK["models"][label]
        snapshot_download(asset["repo"], revision=asset["revision"], cache_dir=cache,
                          allow_patterns=["*.json", "*.safetensors", "pytorch_model*.bin", "*.txt",
                                          "*.model", "*.jinja", "*.py", "README.md"])
    if dataset:
        asset = LOCK["dataset"]
        hf_hub_download(asset["repo"], asset["filename"], repo_type="dataset",
                        revision=asset["revision"], cache_dir=cache)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fetch", "check"))
    p.add_argument("--hub-cache", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=tuple(LOCK["models"]), default=["target", "eagle3"])
    p.add_argument("--no-dataset", action="store_true")
    a = p.parse_args()
    cache = a.hub_cache.resolve()
    check_packages()
    if a.action == "fetch":
        download(cache, a.models, not a.no_dataset)
    for label in a.models:
        print(label, check_model(cache, label))
    if not a.no_dataset:
        print("LongBench", check_dataset(cache))


if __name__ == "__main__":
    main()
