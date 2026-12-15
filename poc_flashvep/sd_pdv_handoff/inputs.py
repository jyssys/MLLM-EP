"""Rebuild frozen Phase XIII input banks from source IDs and prompt hashes."""

import argparse
from functools import cache as memoize
from hashlib import sha256
import json
from pathlib import Path
import re
from unittest.mock import patch
from zipfile import ZipFile

from ..pd_prefill_acceleration_composability.benchmark import prompt_hash
from ..sd_pdv_phase7.common import digest, fingerprint, read, write
from .assets import check_dataset, check_model


RECIPE = Path(__file__).with_name("input_recipe.json")
PHASE13 = ("mixed.exact.json", "i16k128.phase13hold.json", "i1k512.phase13hold.json",
           "i8k512.phase13hold.json", "longbench.phase13hold.json")
PHASE12 = ("i8k512.development.json", "i32k128.development.json")
FIELDS = {"document_group", "domain", "id", "natural", "output_tokens", "prompt", "prompt_sha256",
          "source", "source_input_tokens", "source_prompt_sha256", "workload_class"}


def freeze(phase13_inputs, phase12_inputs, out):
    """Save metadata only. Do not include source text, prompts, or outputs."""
    banks = {}
    for root, names in ((phase13_inputs, PHASE13), (phase12_inputs, PHASE12)):
        for name in names:
            source = root / name
            bank = read(source)
            templates, order, known = [], [], {}
            for row in bank.pop("rows"):
                if row.keys() - FIELDS or not re.fullmatch(r"longbench/[a-z0-9_-]+/\d+", row["source"]):
                    raise ValueError(f"Unexpected input fields in {name}.")
                metadata = {k: v for k, v in row.items() if k not in ("prompt", "id")}
                metadata["length"] = len(row["prompt"])
                key = fingerprint(metadata)
                if key not in known:
                    known[key] = len(templates)
                    templates.append(metadata)
                order.append([row["id"], known[key]])
            banks[name] = dict(header=bank, rows=templates, order=order, original_sha256=digest(source))
    write(out, dict(format=1, banks=banks), compact=True)


def restore(hub, names, out):
    from transformers import AutoTokenizer
    from ..sd_pdv_motivation_discovery import prepare

    recipe = read(RECIPE)
    if recipe["format"] != 1:
        raise ValueError("Unexpected input recipe format.")
    selected = {}
    for name in names:
        dest = out / name
        bank = recipe["banks"][name]
        if dest.exists():
            if digest(dest) != bank["original_sha256"]:
                raise ValueError(f"Existing input differs from the locked bank: {dest}")
            print(f"Checked {name}: {bank['original_sha256']}", flush=True)
        else:
            selected[name] = bank
    if not selected:
        return

    archive = check_dataset(hub)
    tok = AutoTokenizer.from_pretrained(str(check_model(hub, "target")), local_files_only=True)
    needed = {r["source"] for bank in selected.values() for r in bank["rows"]}
    # Reuse the source formatter from the recorded experiment.
    with patch.object(prepare, "ZipFile", lambda _: ZipFile(archive)):
        records = {row[0]: row for split in ("holdout", "screen")
                   for row in prepare.load_sources(split) if row[0] in needed}
    if records.keys() != needed:
        raise ValueError("The archive does not contain every locked source.")

    @memoize
    def tokens(source, length, natural, short_qa):
        name = "w6" if natural else "handoff_fixed"
        record = records[source]
        if short_qa:
            # Phase II's p32_short bank adds this instruction before formatting.
            key, domain, request, context = record
            record = (key, domain, "Give a short answer phrase without explanation.\n" + request, context)
        with patch.dict(prepare.WORKLOADS, {"handoff_fixed": (length, 1, 1.0)}):
            return prepare.pools(tok, [record], 1, [name])[name][0]["prompt"]

    for name, bank in selected.items():
        rows = []
        for template in bank["rows"]:
            row = dict(template)
            length = row.pop("length")
            short_qa = length == 32768 and "source_prompt_sha256" in row
            ids = tokens(row["source"], length, row["natural"], short_qa)
            if len(ids) != length or prompt_hash(ids) != row["prompt_sha256"]:
                raise ValueError(f"Prompt mismatch: {name}: {row['source']}")
            rows.append(row | {"prompt": ids})
        value = bank["header"] | {"rows": [rows[i] | {"id": key} for key, i in bank["order"]]}
        content = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
        if sha256(content).hexdigest() != bank["original_sha256"]:
            raise ValueError(f"Full bank SHA-256 mismatch: {name}")
        out.mkdir(parents=True, exist_ok=True)
        with (out / name).open("xb") as f:
            f.write(content)
        print(f"Restored {name}: {len(value['rows'])} rows, {bank['original_sha256']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    export = sub.add_parser("freeze")
    export.add_argument("--phase13-inputs", type=Path, required=True)
    export.add_argument("--phase12-inputs", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    build = sub.add_parser("restore")
    build.add_argument("--hub-cache", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--banks", nargs="+", choices=PHASE13 + PHASE12, default=list(PHASE13))
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.phase13_inputs, a.phase12_inputs, a.out)
    else:
        restore(a.hub_cache.resolve(), a.banks, a.out)


if __name__ == "__main__":
    main()
