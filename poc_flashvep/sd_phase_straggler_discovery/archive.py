"""Preserve auditable serving, physical replay and delivery evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..chunked_prefill_sd_coexecution.archive import pack
from ..disaggregated_hybrid_inference_discovery.archive import hash_file
from ..fixed_k_sd_crossover_boundary.archive import phase_receipt, stage_file, timing_record, used_inputs
from ..pd_sd_composability_discovery.archive import paths
from .analyze import load


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def record_for_archive(file, target):
    if file.parent.name == "workloads" and file.name.endswith("-divergence.json"):
        cases = load(file)
        write(target, [{key: row[key] for key in ("request", "position", "prompt_sha256")}
                       | {"draft_tokens": len(row["draft"]),
                          "draft_sha256": sha256(json.dumps(row["draft"], separators=(",", ":")).encode()).hexdigest()}
                       for row in cases])
        return target
    if file.name.endswith("-delivery.json"):
        data = load(file)
        for receipt in data.values():
            for stage in receipt["events"].values():
                for request in stage.values():
                    for record in request:
                        record[1] = None
        write(target, data)
        return target
    if file.name not in {"requests.jsonl", "physical.jsonl"}:
        return stage_file(file, target)

    target.parent.mkdir(parents=True, exist_ok=True)
    with file.open() as origin, target.open("w") as destination:
        for line in origin:
            row = json.loads(line)
            if file.name == "requests.jsonl":
                row = timing_record(row)
                for record in row.get("delivery_transport", []):
                    record[1] = None
            elif row.get("kind") == "iteration":
                if (outputs := row.pop("per_decoder_output", None)) is not None:
                    row["per_decoder_output_sha256"] = sha256(json.dumps(outputs).encode()).hexdigest()
                for key in ("decoder_state", "prefill_state"):
                    for state in row[key]:
                        proposals = state[3]
                        state[3] = {"count": len(proposals), "sha256": sha256(json.dumps(proposals).encode()).hexdigest()}
            elif row.get("kind") == "divergence" and "draft" in row:
                row["draft_sha256"] = sha256(json.dumps(row.pop("draft")).encode()).hexdigest()
            destination.write(json.dumps(row, separators=(",", ":")) + "\n")
    return target


def verify_sources(root, inputs):
    for result in root.glob("*/result/controller.json"):
        args = load(result)["argv"]
        for index, flag in enumerate(args):
            if flag != "--case":
                continue
            name, source, _ = args[index + 1].split(":", 2)
            expected = inputs[Path(source).resolve()]
            for suffix in ("", "_clean_before", "_observer", "_clean_after"):
                receipt = result.parent / (name + suffix) / "run.json"
                if receipt.is_file() and load(receipt)["trace_sha256"] != expected:
                    raise ValueError(f"Frozen trace differs from benchmark receipt {receipt}")


def collect(root, out):
    contents = {f for f in paths(root) if f.name not in {"checkout.log", "sparse-reapply.log"}}
    contents.update(root.glob("*.json"))
    contents.update(root.glob("*-receipts.jsonl"))
    contents.update(root.glob("analysis/*.json"))
    contents.update(root.glob("workloads/*-divergence.json"))
    if (reduction := root / "reduce-final.sh").is_file():
        contents.add(reduction)
    out.mkdir(parents=True, exist_ok=True)
    inputs = used_inputs(root)
    verify_sources(root, inputs)
    with TemporaryDirectory(prefix="phase-straggler-archive-") as text:
        workspace = Path(text)
        records, exact = [], []
        for file in sorted(contents):
            relative = file.relative_to(root)
            packed = record_for_archive(file, workspace / relative)
            records.append((packed, relative, hash_file(packed)))
            if packed != file:
                exact.append({"file": str(relative), "local_sha256": hash_file(file)})
        for i, (file, checksum) in enumerate(inputs.items()):
            relative = Path("inputs") / f"{i:03}-{file.stem}.json"
            source = load(file)
            source["requests"] = [phase_receipt(row) | {key: row[key] for key in ("corpus_extensions", "repeat") if key in row}
                                  for row in source["requests"]]
            write(workspace / relative, source | {"local_trace_sha256": checksum, "source": str(file)})
            records.append((workspace / relative, relative, hash_file(workspace / relative)))
        volumes = pack(records, out, compressed_limit=85 * 2**20)
        write(out / "raw.manifest.json", {"volumes": volumes, "full_local_root": str(root),
                                          "retained_locally": exact,
                                          "distribution": "Exact clocks, shapes, counts, hashes and input receipts. "
                                          "Full prompts, completions and proposal sequences are retained on the experiment host."})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    collect(args.root.resolve(strict=True), args.out)


if __name__ == "__main__":
    main()
