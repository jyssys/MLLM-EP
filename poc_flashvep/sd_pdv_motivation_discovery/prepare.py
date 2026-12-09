"""Build disjoint prompt pools from pinned, cached public datasets."""

import argparse
import json
from pathlib import Path
import random
from zipfile import ZipFile

from transformers import AutoTokenizer

from ..pd_prefill_acceleration_composability.benchmark import prompt_hash
from .config import TARGET_REPO, WORKLOADS, snapshot


LONG = ("THUDM/LongBench", "5e628be450b7e67fb7ae6e201bd6d8f7056f7672")
LONG_DOMAINS = {
    "gov_report": "long_summary", "qmsum": "long_summary",
    "multi_news": "long_summary", "qasper": "long_qa",
    "narrativeqa": "long_qa", "hotpotqa": "long_qa",
    "multifieldqa_en": "long_qa", "2wikimqa": "long_qa",
    "triviaqa": "long_qa", "lcc": "code_completion", "repobench-p": "code_completion",
    "samsum": "conversation_summary",
}
SEED = 43981


def load_sources(shard):
    records = []
    with ZipFile(snapshot(LONG, "datasets") / "data.zip") as archive:
        for task, family in LONG_DOMAINS.items():
            key = f"data/{task}.jsonl"
            if key not in archive.namelist():
                continue
            with archive.open(key) as source:
                for index, line in enumerate(source):
                    row = json.loads(line)
                    if not row.get("context"):
                        continue
                    if family == "code_completion":
                        request = "Continue the code below. Output only code.\n"
                    elif row.get("input"):
                        request = "Answer the question using the context.\nQuestion: " + row["input"] + "\nContext:\n"
                    else:
                        request = "Summarize the following material.\n"
                    records.append((f"longbench/{task}/{index}", family, request, row["context"]))
    random.Random(SEED).shuffle(records)
    # Split by source record before selecting lengths. All budgets use the same split.
    return records[::5] if shard == "holdout" else [
        rec for idx, rec in enumerate(records) if idx % 5 != 0
    ]


def pools(tokenizer, records, count, workloads):
    results = {name: [] for name in workloads}
    usable = set()
    for source, family, request, context in records:
        if all(len(rows) >= count for rows in results.values()):
            break
        if source in usable:
            continue
        # Final template suffix preserves the assistant boundary after cropping.
        sentinel = "SDPDVCONTENTPLACEHOLDER"
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": request + sentinel}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prefix, suffix = rendered.split(sentinel)
        left = tokenizer.encode(prefix, add_special_tokens=False)
        right = tokenizer.encode(suffix, add_special_tokens=False)
        body = tokenizer.encode(context, add_special_tokens=False)
        total = len(left) + len(body) + len(right)
        for name, rows in results.items():
            if len(rows) >= count:
                continue
            length, budget, _ = WORKLOADS[name]
            if name == "w6":
                if not 256 <= total <= 16384:
                    continue
                ids = left + body + right
                budget = {"code_completion": 512, "long_summary": 384,
                          "conversation_summary": 256}.get(family, 128)
            else:
                if total < length or len(left) + len(right) >= length:
                    continue
                ids = left + body[: length - len(left) - len(right)] + right
            rows.append(dict(id=source, domain=family, prompt=ids, source_input_tokens=total,
                             prompt_sha256=prompt_hash(ids), output_tokens=budget,
                             natural=name == "w6", source=source))
        usable.add(source)
    for name, rows in results.items():
        if len(rows) < count:
            raise ValueError(f"{name}: collected {len(rows)} of {count} distinct qualified prompts")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--split", choices=("screen", "holdout"), default="screen")
    p.add_argument("--workloads", default=",".join(WORKLOADS))
    p.add_argument("--exclude-screen", action="store_true",
                   help="Exclude all frozen screen sources. Admit unused sources after the default holdout.")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(snapshot(TARGET_REPO), local_files_only=True)
    a.out.mkdir(parents=True, exist_ok=True)
    records = load_sources(a.split)
    reserved = []
    if a.exclude_screen:
        if a.split != "holdout":
            p.error("screen exclusion applies to holdout only")
        for path in sorted(a.out.glob("*.screen.json")):
            reserved.extend(row["id"] for row in json.loads(path.read_text())["rows"])
        if not reserved:
            p.error("screen source exclusion requires frozen screen pools")
        excluded = set(reserved)
        records = [row for row in records + load_sources("screen") if row[0] not in excluded]
    for name, rows in pools(tok, records, a.n, a.workloads.split(",")).items():
        data = dict(workload=name, split=a.split, selection_seed=SEED,
                    dataset=LONG, tokenizer=TARGET_REPO,
                    excluded_frozen_screen_sources=len(set(reserved)),
                    construction="Natural LongBench content. Fixed shapes crop content to budget. No padding.",
                    rows=rows)
        with (a.out / f"{name}.{a.split}.json").open("x") as stream:
            json.dump(data, stream, separators=(",", ":"))
        print(name, a.split, len(rows), flush=True)


if __name__ == "__main__":
    main()
