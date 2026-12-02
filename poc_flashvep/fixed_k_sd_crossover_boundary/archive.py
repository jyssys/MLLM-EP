"""Package the timing evidence and input receipts from the fixed-width campaign."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..chunked_prefill_sd_coexecution.archive import pack
from ..disaggregated_hybrid_inference_discovery.archive import hash_file
from ..pd_sd_composability_discovery.archive import paths
from .evidence import read, write


def timing_record(row):
    clean = dict(row)
    if (tokens := clean.pop("tokens", None)) is not None:
        clean["completion_tokens"] = len(tokens)
        clean["completion_sha256"] = sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        if (probe := clean.pop("p_probe_token", None)) is not None:
            clean["first_token_matches_probe"] = bool(tokens and probe == tokens[0])
    if clean.get("error"):
        clean["error"] = "recorded locally"
    return clean


def phase_receipt(row):
    tokens = row.get("prompt_token_ids")
    fields = ("id", "request_id", "arrival_unit_s", "output_tokens", "source_id", "source_row", "dataset", "fold",
              "document_sha256", "prompt_sha256", "source_turn", "source_dataset", "yield_stratum", "phase")
    sample = {key: row[key] for key in fields if key in row}
    if tokens is not None:
        sample["input_tokens"] = len(tokens)
        sample.setdefault("prompt_sha256", sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest())
    return sample


def stage_file(file, staged):
    if file.name == "requests.jsonl":
        staged.parent.mkdir(parents=True, exist_ok=True)
        with file.open() as origin, staged.open("w") as dest:
            for line in origin:
                dest.write(json.dumps(timing_record(json.loads(line)), separators=(",", ":")) + "\n")
        return staged
    if file.name.endswith(("-warmup.json", "-decode-capacity.json")):
        data = read(file)
        formatted = ([timing_record(row) for row in data] if isinstance(data, list)
                     else data | {"requests": [timing_record(row) for row in data["requests"]]})
        write(staged, formatted)
        return staged
    if file.name.endswith("-observer.json"):
        data = read(file)
        if not isinstance(data, dict):
            return file
        for workers in data.values():
            for worker in workers:
                geometry = worker.get("geometry", {})
                for events in geometry.get("tokens", {}).values():
                    for event in events:
                        if event[6] not in {151643, 151645} or event[5] != 0:
                            event[6] = None
                        if isinstance(event[7], str):
                            event[7] = "string stop reason"
        write(staged, data)
        return staged
    return file


def used_inputs(root):
    found = {}
    for receipt in sorted(root.glob("*/result/controller.json")):
        argv = read(receipt)["argv"]
        for i, arg in enumerate(argv):
            if arg != "--case":
                continue
            name, path, _ = argv[i + 1].split(":", 2)
            file = Path(path).resolve(strict=True)
            if file not in found:
                found[file] = hash_file(file)
            run = receipt.parent / name / "run.json"
            if run.is_file() and read(run)["trace_sha256"] != found[file]:
                raise ValueError(f"Frozen trace mismatch for {receipt.parent} and {name}")
    return found


def collect(root, output):
    packaged = set(paths(root))
    packaged.update(sorted(root.glob("*-plan.json")))
    packaged.update(sorted(root.glob("*-campaign.sh")))
    packaged.update(sorted(root.glob("*-failures.json")))
    packaged.update(sorted(root.glob("*-recovery.sh")))
    packaged.update(sorted(root.glob("workloads/*pools.json")))
    packaged.update(sorted(root.glob("workloads/**/*matching.json")))
    packaged.update(sorted(root.glob("analysis/*.json")))
    packaged.update(p for name in ("campaign_environment.json", "final_gpu_state.json", "RESUME.md")
                    if (p := root / name).is_file())
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="fixed-k-boundary-archive-") as folder:
        workspace = Path(folder)
        members = []
        external = []
        for file in sorted(packaged):
            relative = file.relative_to(root)
            archived = stage_file(file, workspace / relative)
            members.append((archived, relative, hash_file(archived)))
            if archived != file:
                external.append({"file": str(relative), "local_sha256": hash_file(file)})
        for count, (file, checksum) in enumerate(used_inputs(root).items()):
            original = read(file)
            target = Path("inputs") / f"{count:03d}-{file.stem}.json"
            file_meta = {k: v for k, v in original.items() if k != "requests"}
            write(workspace / target, file_meta | {"requests": [phase_receipt(row) for row in original["requests"]],
                                                  "local_trace_sha256": checksum, "source": str(file)})
            members.append((workspace / target, target, hash_file(workspace / target)))
        divergence = root / "workloads/new-govreport-divergence.json"
        if divergence.is_file():
            target = Path("inputs/govreport-teacher-forced.json")
            records = []
            for case in read(divergence):
                original_prompt = case["prompt"]
                records.append({"request": case["request"], "position": case["position"],
                                "input_tokens": len(original_prompt),
                                "prompt_sha256": sha256(json.dumps(original_prompt, separators=(",", ":")).encode()).hexdigest(),
                                "observed_pd_token": case["observed_ar"], "observed_dp_token": case["observed_sd"]})
            write(workspace / target, {"requests": records, "local_sha256": hash_file(divergence)})
            members.append((workspace / target, target, hash_file(workspace / target)))
        manifest = pack(members, output, compressed_limit=85 * 2**20)
        write(output / "raw.manifest.json", {"volumes": manifest, "full_local_root": str(root),
                                             "local_record_sha256": external,
                                             "distribution": "timing ledgers, sequence hashes, EOS and rounds; original corpus and completion tokens remain local"})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    collect(args.root.resolve(), args.out)


if __name__ == "__main__":
    main()
