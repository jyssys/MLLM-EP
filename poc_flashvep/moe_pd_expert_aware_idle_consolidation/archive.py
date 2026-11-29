"""Package selected raw experiment receipts with reproducible archive checksums."""

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile


ONLINE = ("recovery", "online-clean", "online-ready", "online-cupti", "online-persistence",
          "reference-p8192", "reference-p16384", "reference-decode",
          "control-packed", "control-packed-high", "control-dp2", "control-ep2", "control-tp2",
          "natural-confirm", "online-cupti16")
PHYSICAL = ("prefill-clean", "routed-profiles-initial-assertion", "routed-profiles",
            "matched-clean", "matched-route-audit", "operator-audit", "operator-audit-buffer-exhausted", "causal-clean")
CONTROL_FILES = ("run.json", "requests.jsonl", "gpu.jsonl", "queues.jsonl", "study_config.json",
                 "warmup.json", "P0_command.json", "D0_command.json", "PREF0_command.json",
                 "activity_status.json", "host_ready.json", "complete.json", "failure.json",
                 "stopped_burners.json")
PART_BYTES = 48 * 1024 * 1024


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def make_tar(root, out, candidates):
    inputs = sorted(set(path for path in candidates if path.is_file()))
    details = []
    if not inputs:
        return None
    with out.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=6) as sink:
        with tarfile.open(mode="w|", fileobj=sink) as archive:
            for path in inputs:
                name = path.relative_to(root)
                info = tarfile.TarInfo(str(name))
                info.size = path.stat().st_size
                with path.open("rb") as file:
                    archive.addfile(info, file)
                details.append({"member": str(name), "bytes": info.size, "sha256": digest(path)})
    result = {"file": out.name, "bytes": out.stat().st_size, "sha256": digest(out), "members": details}
    if result["bytes"] > PART_BYTES:
        parts = []
        with out.open("rb") as source:
            while block := source.read(PART_BYTES):
                path = out.with_suffix(f".gz.part{len(parts):03}")
                path.write_bytes(block)
                parts.append({"file": path.name, "bytes": len(block), "sha256": hashlib.sha256(block).hexdigest()})
        result["parts"] = parts
        out.unlink()
    return result


def collect_all(root, out):
    online = [path for name in ONLINE for path in (root / name).rglob("*")
              if path.name in CONTROL_FILES or path.suffix == ".prom" or path.name in (
                  "d_steps.jsonl", "moe_layout.json", "kv_layout.json", "R0_command.json", "R1_command.json")
              or path.name.endswith(("_decode_calibration.json", "_nixl_reads.jsonl", "_nixl_reads.json"))]
    physical = [path for name in PHYSICAL for path in (root / name).rglob("*")
                if path.name in CONTROL_FILES or (path.parent.name == "measure"
                                                  and path.suffix in (".json", ".jsonl", ".npz"))]
    physical += [root / item for item in ("exact_state_audit.json", "matched_groups.json", "matched_groups.scoring.json",
                                          "causal_groups.json", "causal_replay.json", "software_host.json",
                                          "physical_queue.log", "physical_retry.log", "online_queue.log",
                                          "physical_remaining.log", "reference_queue.log", "control_queue.log",
                                          "natural-quality.json", "natural-quality-confirm-a1.json",
                                          "natural-quality-confirm-a3.json")]
    trace_dirs = [(f"{name}-{role}-activity", root / name / "online/activity" / role)
                  for name in ("online-cupti", "online-cupti16") for role in ("P0", "D0")]
    trace_dirs.append(("operator-activity", root / "operator-audit/measure/activity"))
    trace_groups = [(name, [path for path in directory.glob("worker-*") if path.suffix in (".json", ".csv")])
                    for name, directory in trace_dirs]
    archives = [make_tar(root, out / (name + ".tar.gz"), paths)
                for name, paths in (("online-raw", online), ("physical-raw", physical), *trace_groups)]
    manifest = [part for part in archives if part]
    (out / "archive-index.json").write_text(json.dumps(manifest, indent=2) + "\n")


@contextmanager
def open_archive(out, item):
    if "parts" not in item:
        with (out / item["file"]).open("rb") as source:
            yield source
        return
    with tempfile.TemporaryFile() as combined:
        for part in item["parts"]:
            path = out / part["file"]
            if path.stat().st_size != part["bytes"] or digest(path) != part["sha256"]:
                raise ValueError(f"Archive part changed at {path}")
            with path.open("rb") as source:
                shutil.copyfileobj(source, combined)
        combined.seek(0)
        yield combined


def check(out):
    manifest = json.loads((out / "archive-index.json").read_text())
    for item in manifest:
        with open_archive(out, item) as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Archive digest mismatch at {item['file']}")
            source.seek(0)
            check_members(source, item["members"])


def check_members(source, expected_members):
    with tarfile.open(fileobj=source, mode="r|gz") as archive:
        for actual, expected in zip(archive, expected_members, strict=True):
            if actual.name != expected["member"] or actual.size != expected["bytes"]:
                raise ValueError(f"Archive member changed at {actual.name}")
            with archive.extractfile(actual) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected["sha256"]:
                    raise ValueError(f"Archive member digest failed at {actual.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.check:
        collect_all(args.root, args.out)
    check(args.out)


if __name__ == "__main__":
    main()
