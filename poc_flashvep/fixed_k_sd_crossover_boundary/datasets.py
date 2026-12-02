"""Freeze source-ordered, unpadded prompts with document-disjoint splits."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from random import Random
import re
from statistics import median
from zipfile import ZipFile

from ..speculation_aware_elastic_serving.fixed_workloads import digest, save


LONG_BENCH = ("qasper", "narrativeqa", "qmsum", "gov_report", "lcc", "repobench-p")
CONTEXTS = ((4096, 8192), (8192, 16384), (16384, 24576), (24576, 32768), (32768, 39937))
COMPLETION_CAPS = {"qasper": 128, "narrativeqa": 128, "qmsum": 512, "gov_report": 1024,
                   "lcc": 128, "repobench-p": 128, "govreport": 1024, "repo-issues": 1024,
                   "repocod": 512, "wildchat": 1024, "agentic-code": 512}
GOV_PROMPT = "Summarize the following government report in about one page.\n\n{document}"
BENIGN_REPOS = {"sympy/sympy", "matplotlib/matplotlib", "scikit-learn/scikit-learn",
                "sphinx-doc/sphinx", "pydata/xarray", "pandas-dev/pandas", "astropy/astropy"}
SECURITY_TASK = re.compile(r"\b(?:cve-\d+|vulnerabilit\w*|credential theft|remote code execution|exploit\w*|"
                           r"sql injection|privilege escalation|bypass authentication)\b", re.IGNORECASE)
CONTACT = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE)


def fingerprint(content):
    return sha256(content.encode()).hexdigest()


def longbench(server):
    base = server / "h200_eada_runs/longbench"
    templates = json.loads((base / "dataset2prompt.json").read_text())
    with ZipFile(base / "data.zip") as archive:
        for subset in LONG_BENCH:
            with archive.open(f"data/{subset}.jsonl") as rows:
                for index, line in enumerate(rows):
                    row = json.loads(line)
                    if subset in {"lcc", "repobench-p"} and SECURITY_TASK.search(row["input"]):
                        continue
                    yield subset, index, row.get("_id", str(index)), templates[subset].format(**row), row["context"], {}


def parquet_rows(path, columns):
    import polars as pl

    return pl.read_parquet(path, columns=columns).iter_rows(named=True)


def govreport(path, subset):
    for index, row in enumerate(parquet_rows(path, ["report"])):
        report = row["report"]
        yield subset, index, f"{path.stem}/{index}", GOV_PROMPT.format(document=report), report, {}


def issues(path):
    columns = ["repo", "instance_id", "problem_statement", "text"]
    for index, row in enumerate(parquet_rows(path, columns)):
        if row["repo"] not in BENIGN_REPOS or SECURITY_TASK.search(row["problem_statement"]):
            continue
        yield "repo-issues", index, row["instance_id"], row["text"], row["instance_id"], {}


def repocod(path):
    columns = ["repository", "target_module_path", "function_name", "prompt"]
    for index, row in enumerate(parquet_rows(path, columns)):
        if not SECURITY_TASK.search(row["prompt"]):
            document = "/".join(row[key] for key in ("repository", "target_module_path"))
            yield "repocod", index, f"{document}/{row['function_name']}", row["prompt"], document, {}


def wildchat(path, corpus):
    import polars as pl

    # Keep historical input turns in their original order. The assistant's
    # following response is withheld and supplies only its recorded end time.
    candidates = (pl.scan_parquet(path).with_row_index("source_row")
                  .filter((pl.col("language") == "English") & ~pl.col("toxic") & ~pl.col("redacted"))
                  .select("source_row", "conversation_hash", "conversation").collect())
    for row in candidates.iter_rows(named=True):
        messages = []
        size = 0
        turns = row["conversation"]
        for index, turn in enumerate(turns):
            content = turn["content"]
            if not content or turn["role"] not in {"user", "assistant"} or turn["redacted"] or turn["toxic"]:
                break
            if CONTACT.search(content) or SECURITY_TASK.search(content):
                break
            messages.append({"role": turn["role"], "content": content})
            size += len(content)
            if turn["role"] != "user" or size < 8192 or index + 1 == len(turns):
                continue
            response = turns[index + 1]
            if response["role"] != "assistant" or response["timestamp"] is None:
                continue
            document = row["conversation_hash"]
            yield corpus, row["source_row"], f"{path.stem}/{row['source_row']}/{index}", messages.copy(), document, {
                "source_completion_utc": response["timestamp"].isoformat(), "source_turn": index,
            }


def agentic(path):
    columns = ["source_dataset", "source_id", "messages_json"]
    repos = tuple(repo.replace("/", "__").lower() for repo in BENIGN_REPOS)
    for source_row, row in enumerate(parquet_rows(path, columns)):
        identifier = row["source_id"]
        if not identifier.lower().startswith(repos):
            continue
        history = []
        size = 0
        messages = json.loads(row["messages_json"])
        for index, message in enumerate(messages):
            role, content = message["role"], message["content"]
            if role not in {"user", "assistant", "system"} or not content or message.get("tool_calls_json"):
                break
            if SECURITY_TASK.search(content) or CONTACT.search(content):
                break
            history.append({"role": role, "content": content})
            size += len(content)
            if role != "user" or size < 8192 or index + 1 == len(messages):
                continue
            if messages[index + 1]["role"] != "assistant":
                continue
            yield "agentic-code", source_row, f"{source_row}/{index}", history.copy(), identifier.rsplit(".", 1)[0], {
                "source_turn": index, "source_dataset": row["source_dataset"],
            }


def render(tokenizer, source, minimum, maximum):
    for rows in iter(lambda: list(islice(source, 48)), []):
        histories = [row[3] if isinstance(row[3], list) else [{"role": "user", "content": row[3]}] for row in rows]
        contents = [tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False) for history in histories]
        tokens = tokenizer(contents, add_special_tokens=False, truncation=True, max_length=maximum + 1).input_ids
        for (corpus, index, key, _prompt, document, metadata), prompt in zip(rows, tokens, strict=True):
            cap = COMPLETION_CAPS.get(corpus, COMPLETION_CAPS["govreport"])
            if len(prompt) + cap > maximum or len(prompt) < minimum:
                continue
            doc = fingerprint(document.strip())
            fold = "calibration" if int(doc[:8], 16) % 5 < 2 else "heldout"
            yield {"request_id": f"{corpus}/{key}", "source_id": key, "source_row": index, "dataset": corpus,
                   "document_sha256": doc, "prompt_sha256": fingerprint(json.dumps(prompt, separators=(",", ":"))),
                   "fold": fold, "prompt_token_ids": prompt, "input_tokens": len(prompt), "output_tokens": cap} | metadata


def arrival_rows(rows, seed):
    rng = Random(seed)
    offset = 0.0
    for row in rows:
        offset += rng.expovariate(1)
        yield row | {"arrival_unit_s": offset}


def prepare(args):
    from transformers import AutoTokenizer

    server = args.server.resolve()
    root = args.root.resolve()
    model = server / "h200_resource_pd_runs/models/qwen3-8b"
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    pools, probes = root / "workloads" / "pools", root / "workloads" / "profile"
    pools.mkdir(parents=True, exist_ok=True)
    probes.mkdir(parents=True, exist_ok=True)
    sources = root / "sources"
    if args.agentic:
        file = sources / "agentic-sessions.parquet"
        streams = [(file, agentic(file))]
        name = "agentic-pools"
    elif args.sessions:
        files = sorted(sources.glob("wildchat-train-*.parquet"))
        if not files:
            raise FileNotFoundError("No pinned WildChat shards were saved")
        streams = [(path, wildchat(path, args.session_corpus)) for path in files]
        name = "session-pools" if args.session_corpus == "wildchat" else f"{args.session_corpus}-pools"
    elif args.repocod:
        file = sources / "repocod-test.parquet"
        streams = [(file, repocod(file))]
        name = "repocod-pools"
    elif args.govreport_train:
        files = [(path, govreport, "govreport-train") for path in sorted(sources.glob("govreport-train-*.parquet"))]
        if not files:
            raise FileNotFoundError("No pinned GovReport train shards were saved")
        streams = [(path, reader(path, subset)) for path, reader, subset in files]
        name = "training-pools"
    elif args.extra:
        files = [(sources / "govreport-test.parquet", govreport, "govreport"),
                 (sources / "swe-bm25-test.parquet", issues, None)]
        streams = [(path, reader(path, subset) if subset else reader(path)) for path, reader, subset in files]
        name = "extra-pools"
    else:
        streams = [(server / "h200_eada_runs/longbench/data.zip", longbench(server))]
        name = "longbench-pools"

    groups = defaultdict(list)
    counts = Counter()
    seen = set()
    for _path, feed in streams:
        for item in render(tokenizer, iter(feed), args.minimum_input, args.max_model_len):
            corpus = item["dataset"]
            if item["prompt_sha256"] in seen or counts[corpus] >= args.limit_per_source:
                continue
            seen.add(item["prompt_sha256"])
            counts[corpus] += 1
            groups[corpus, item["fold"]].append(item)

    inventory = []
    for (corpus, fold), rows in sorted(groups.items()):
        order = "published split row order"
        if corpus.startswith("wildchat"):
            rows.sort(key=lambda row: (row["source_completion_utc"], row["source_turn"], row["source_id"]))
            order = "recorded assistant completion chronology, original in-session input history"
        file = pools / f"{corpus}-{fold}.json"
        save(file, list(arrival_rows(rows, 26_120_201)), corpus=corpus, fold=fold, ordering=order)
        inventory.append({"dataset": corpus, "fold": fold, "n": len(rows), "median_input": median(r["input_tokens"] for r in rows),
                          "file": str(file.relative_to(root)), "sha256": digest(file)})

    cases = []
    for (corpus, fold), rows in sorted(groups.items()):
        if fold != "calibration" or corpus.endswith("-train"):
            continue
        for low, high in CONTEXTS:
            basin = [r for r in rows if low <= r["input_tokens"] < high]
            if len(basin) < 12:
                continue
            keep = min(len(basin), args.profile_n)
            selected = [basin[i * len(basin) // keep] for i in range(keep)]
            label = f"{corpus}-{low // 1024}k"
            file = probes / f"{label}.json"
            save(file, list(arrival_rows(selected, 26_120_202)), corpus=corpus, natural=True, input_interval=[low, high])
            center = median(r["input_tokens"] for r in selected)
            # Keep calibration below the independent packed-context prefill reference.
            qps = round(min(4.0, 38000 / center), 3)
            cases.append({"name": label, "dataset": corpus, "path": str(file.relative_to(root)), "n": keep,
                          "median_input": center, "qps": qps})
    receipt = {"sources": [{"name": path.name, "sha256": digest(path)} for path, _ in streams],
               "max_model_len": args.max_model_len, "minimum_input": args.minimum_input,
               "split": "stable document SHA256 2/5 calibration",
               "inventory": inventory, "profile_cases": cases}
    (root / "workloads" / f"{name}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"source_counts": dict(counts), "profile_cases": len(cases)}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--server", type=Path, required=True)
    sources = cli.add_mutually_exclusive_group()
    sources.add_argument("--extra", action="store_true")
    sources.add_argument("--govreport-train", action="store_true")
    sources.add_argument("--sessions", action="store_true")
    sources.add_argument("--repocod", action="store_true")
    sources.add_argument("--agentic", action="store_true")
    cli.add_argument("--session-corpus", choices=("wildchat", "wildchat-expanded"), default="wildchat")
    cli.add_argument("--minimum-input", type=int, default=4096)
    cli.add_argument("--max-model-len", type=int, default=40960)
    cli.add_argument("--profile-n", type=int, default=24)
    cli.add_argument("--limit-per-source", type=int, default=4200)
    prepare(cli.parse_args())


if __name__ == "__main__":
    main()
