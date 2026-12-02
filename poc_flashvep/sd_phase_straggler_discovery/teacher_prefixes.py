"""Freeze real common prefixes immediately before native output divergences."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from ..disaggregated_hybrid_inference_discovery.analyze import rows
from .analyze import load
from .compare import matched


def physical_prefixes(file, width):
    trials = rows(file)
    prompts = load(Path(trials[0]["options"]["trace"]))["requests"]
    pairs = {}
    for row in trials[1:]:
        if row["arm"] == "mixed" and row["chunk"] in (0, 128) and not row["warmup"] and not row["traced"]:
            pairs.setdefault((row["context"], row["decoders"], row["replicate"]), {})[row["chunk"]] = row
    cases = []
    for (context, count, _), pair in pairs.items():
        if set(pair) != {0, 128}:
            continue
        a, b = (pair[chunk]["per_decoder_output"] for chunk in (0, 128))
        if a["prior"] != b["prior"] or len(a["step"]) != count or len(b["step"]) != count:
            continue
        for index, (before, after) in enumerate(zip(a["step"], b["step"], strict=True)):
            point = next((i for i, (x, y) in enumerate(zip(before, after)) if x != y), None)
            if point is None:
                continue
            original = prompts[index + 1]["prompt_token_ids"][:context]
            common = original + a["prior"][index] + before[:point]
            cases.append({"request": index, "position": len(a["prior"][index]) + point, "prompt": common[:-1],
                          "seed": common[-1], "observed_ar": before[point], "observed_sd": after[point],
                          "draft": (after[point:] + pair[128]["decoder_state"][index][3])[:width],
                          "prompt_sha256": sha256(json.dumps(common[:-1], separators=(",", ":")).encode()).hexdigest()})
        if cases:
            break
    return cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before", type=Path)
    cli.add_argument("--after", type=Path)
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--physical", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--count", type=int, default=8)
    cli.add_argument("--draft-tokens", type=int, default=15)
    args = cli.parse_args()
    if args.physical:
        save_cases(args.out, physical_prefixes(args.physical, args.draft_tokens), cli)
        return
    if not all((args.before, args.after, args.trace)):
        cli.error("Provide either a native physical record or two serving ledgers and their frozen trace")
    prompts = load(args.trace)["requests"]
    cases = []
    for old, new in matched(rows(args.before), rows(args.after)):
        a, b = old["tokens"], new["tokens"]
        if old["status"] != "OK" or new["status"] != "OK" or a == b:
            continue
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        if not 0 < at < len(a) or len(b) < at + args.draft_tokens:
            continue
        index = old["study_request_index"]
        prompt = prompts[index]
        if prompt["request_id"] != old["id"]:
            raise ValueError("The comparison outputs belong to a different input trace")
        common = prompt["prompt_token_ids"] + a[:at - 1]
        cases.append({"request": index, "position": at, "prompt": common, "seed": a[at - 1],
                      "draft": b[at:at + args.draft_tokens], "observed_ar": a[at], "observed_sd": b[at],
                      "prompt_sha256": sha256(json.dumps(common, separators=(",", ":")).encode()).hexdigest()})
        if len(cases) == args.count:
            break
    save_cases(args.out, cases, cli)


def save_cases(path, cases, cli):
    if not cases:
        cli.error("The records contain no common prefix with a full divergent continuation")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as target:
        json.dump(cases, target, separators=(",", ":"))
        target.write("\n")


if __name__ == "__main__":
    main()
