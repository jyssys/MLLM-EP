"""Freeze ordered natural arrivals and pre-calibrated yield-change controls."""

import argparse
from hashlib import file_digest
from itertools import accumulate
import json
from pathlib import Path
from random import Random


def read(file):
    return json.loads(file.read_text())


def digest(file):
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(file, requests, **info):
    file.write_text(json.dumps(info | {"requests": requests}, separators=(",", ":")) + "\n")


def controlled(folder, out, method, offered, start_fast=False):
    sources = {tag: folder / f"{method}-{tag}.json" for tag in ("slow", "fast")}
    pools = {tag: read(file)["requests"] for tag, file in sources.items()}
    # Source membership comes from a separate completed calibration. Each phase
    # keeps the original selected prompt tokens, output budget and arrival law.
    rng = Random(20261206)
    block, requests = 60, []
    for i, t in enumerate(accumulate(rng.expovariate(1) for _ in range(4096))):
        phase = int(t / offered // block)
        if phase >= 4:
            break
        group = "fast" if (phase % 2 == 1) != start_fast else "slow"
        pool = pools[group]
        source = pool[i % len(pool)]
        requests.append(source | {"request_id": f"{i:04d}/{source['request_id']}", "arrival_unit_s": t,
                                  "source_id": source["request_id"], "yield_stratum": group, "phase": phase})
    if len({(len(r["prompt_token_ids"]), r["output_tokens"]) for r in requests}) != 1:
        raise ValueError("Controlled trace must have one input/output shape")
    save(out, requests, regime="independent calibration strata in ordered epochs", block_s=block, offered=offered,
         source_sha256={tag: digest(file) for tag, file in sources.items()}, seed=20261206)


def natural(pages, model, out):
    from transformers import AutoTokenizer

    files = sorted(pages.glob("rows-*.json"), key=lambda file: int(file.stem.split("-")[-1]))
    reader = AutoTokenizer.from_pretrained(model, local_files_only=True)
    event_rng = Random(90213)
    arrival, requests, seen = 0.0, [], set()
    translation = {"human": "user", "gpt": "assistant", "chatgpt": "assistant", "system": "system"}
    for file in files:
        for entry in read(file)["rows"]:
            row = entry["row"]
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            dialogue = []
            for pos, utterance in enumerate(row["conversations"]):
                role = translation.get(utterance["from"])
                if role is None or not isinstance(utterance["value"], str):
                    break
                dialogue.append({"role": role, "content": utterance["value"]})
                if role != "user":
                    continue
                try:
                    prompt = reader.apply_chat_template(dialogue, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False)
                except ValueError:
                    break
                tokens = reader(prompt, add_special_tokens=False).input_ids
                if not 0 < len(tokens) <= 32256:
                    continue
                arrival += event_rng.expovariate(1)
                ident = f"{row['id']}/{pos}"
                requests.append({"request_id": f"{len(requests):04d}/{ident}", "source_id": ident,
                                 "prompt_token_ids": tokens, "input_tokens": len(tokens),
                                 "output_tokens": 512, "arrival_unit_s": arrival})
                if len(requests) == 704:
                    break
            if len(requests) == 704:
                break
        if len(requests) == 704:
            break
    if len(requests) < 384:
        raise ValueError(f"Ordered local ShareGPT pages only supply {len(requests)} requests")
    save(out, requests, regime="ShareGPT source page order and conversation turn order, natural EOS",
         source_pages={file.name: digest(file) for file in files}, seed=90213)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reverse-dflash", action="store_true")
    args = parser.parse_args()
    work = args.root / "workloads"
    out = work / "fixed-k"
    out.mkdir(parents=True, exist_ok=True)
    if args.reverse_dflash:
        controlled(work, out / "dflash-controlled-reverse.json", "dflash", 1.85, start_fast=True)
        return
    middle = work / "middle-yield"
    if not (middle / "eagle3-selection.json").is_file():
        raise FileNotFoundError("The independent 8K yield calibration must finish first")
    controlled(middle, out / "eagle3-controlled.json", "eagle3", 4.30)
    controlled(work, out / "dflash-controlled.json", "dflash", 1.85)
    target = out / "sharegpt-ordered.json"
    if not target.is_file():
        natural(args.server / "h200_loopcache_runs/sharegpt_source",
                args.server / "h200_resource_pd_runs/models/qwen3-8b", target)


if __name__ == "__main__":
    main()
