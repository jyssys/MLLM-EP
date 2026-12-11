"""Build blind document groups and create inputs without future output labels."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
from time import time

from .common import digest, origin, read, stable_rank, write


SHAPES = {"p32_short": (32768, 64), "w1": (16384, 128), "w3": (4096, 256),
          "w4": (1024, 512), "w5": (1024, 1024), "w6": (None, None),
          "natural": (None, None), "mixed": (None, None)}


def catalog(paths):
    sources, hashes, manifests = set(), set(), {}
    for p in sorted(set(paths)):
        rows = read(p)["rows"]
        if not rows or not all("prompt_sha256" in r for r in rows):
            raise ValueError(f"Invalid prior bank: {p}")
        sources.update(origin(r) for r in rows)
        hashes.update(r["prompt_sha256"] for r in rows)
        manifests[str(p)] = digest(p)
    return sources, hashes, manifests


def used_banks(roots):
    # Read the inference plan, not any historical outcome or held-out timing.
    for root in roots:
        for path in sorted((Path(root)/"runs").glob("*/*/plan.json")):
            plan=read(path)
            for candidate in plan.get("pool", ()):
                bank=Path(candidate)
                if bank.is_file():
                    yield bank


def assign(groups, salt):
    """Stratify the split by domain and length. Select exact 10% overall."""
    all_groups = sorted(set(groups))
    bins = defaultdict(list)
    for group, stratum in all_groups:
        bins[stratum].append(group)
    if len(all_groups) != len({g for g, _ in all_groups}):
        raise ValueError("A document cannot belong to more than one stratum.")
    for ids in bins.values():
        ids.sort(key=lambda g: stable_rank(salt, g))
    sizes = {key: len(ids)//10 for key, ids in bins.items()}
    budget = round(len(all_groups) / 10) - sum(sizes.values())
    for key in sorted(bins, key=lambda s: (-(len(bins[s]) % 10), s))[:budget]:
        sizes[key] += 1
    test = {g for key, ids in bins.items() for g in ids[:sizes[key]]}
    assigned = {g: ("test" if g in test else "fit") for g, _ in all_groups}
    if not test or len(test) == len(all_groups):
        raise ValueError("The grouped split requires separate fit and test sources.")
    return assigned


def text_group(text):
    clean = re.sub(r"\s+", " ", text).strip()
    return sha256(clean.encode()).hexdigest()


def make_split(out, prior, seed, include_natural):
    from transformers import AutoTokenizer
    from ..pd_prefill_acceleration_composability.benchmark import prompt_hash
    from ..sd_pdv_motivation_discovery.config import TARGET_REPO, snapshot
    from ..sd_pdv_motivation_discovery.prepare import LONG, load_sources
    from ..sd_pdv_phase2.prepare import MATH, SHARE, draw_natural

    seen_sources, seen_prompts, manifests = catalog(prior)
    tok = AutoTokenizer.from_pretrained(snapshot(TARGET_REPO), local_files_only=True)
    records = load_sources("screen") + load_sources("holdout")
    long_groups = {rid: text_group(context) for rid, _, _, context in records}
    excluded = {group for rid, group in long_groups.items() if rid in seen_sources}
    eligible = defaultdict(list)
    for rid, domain, request, context in records:
        group = long_groups[rid]
        if group not in excluded:
            eligible[group].append((rid, domain, request, context))

    # Use document metadata to split before creating any inference receipt.
    picks = {}
    for group, options in eligible.items():
        picks[group] = sorted(options, key=lambda r: (stable_rank(seed, r[0]), r[0]))[0]
    groups = [(group, domain + ":" + str(min(12, (len(context)//128+1).bit_length())))
              for group, (_, domain, _, context) in picks.items()]
    natural = {}
    if include_natural:
        for row in draw_natural(tok, 560, seen_sources):
            prompt = row["prompt_sha256"]
            if prompt not in seen_prompts:
                natural.setdefault(prompt, row)
        groups.extend((key, row["domain"] + ":natural") for key, row in natural.items())
    assignment = assign(groups, seed)
    banks = defaultdict(list)
    prompt_groups = {}
    dropped_hash = 0

    def append(workload, group, item):
        nonlocal dropped_hash
        side = assignment[group]
        h = item["prompt_sha256"]
        if h in seen_prompts or prompt_groups.get(h, side) != side:
            dropped_hash += 1
            return
        bank = banks[side, workload]
        # Leave a large source pool for sustained repeats. Do not pad prompts.
        if len(bank) >= (240 if side == "fit" else 384):
            return
        prompt_groups[h] = side
        bank.append(item | {"document_group": group})

    for group in sorted(picks, key=lambda x: stable_rank(seed+1, x)):
        rid, domain, request, context = picks[group]
        marker = "SDPDVPHASE7DOCUMENT"
        if marker in request:
            raise ValueError("The template marker occurs in a question.")
        templated = tok.apply_chat_template([{"role": "user", "content": request+marker}],
                                           tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        left, right = (tok.encode(s, add_special_tokens=False) for s in templated.split(marker))
        body = tok.encode(context, add_special_tokens=False)
        total = len(left) + len(body) + len(right)
        for name, (length, cap) in SHAPES.items():
            if name == "natural":
                continue
            natural_eos = name in {"p32_short", "w6"}
            if name == "p32_short" and domain != "long_qa":
                continue
            if name == "w6":
                if not 256 <= total <= 16384:
                    continue
                length = total
                cap = {"code_completion": 512, "long_summary": 384,
                       "conversation_summary": 256}.get(domain, 128)
            elif name == "mixed":
                opts = [(1024, 512), (4096, 256), (8192, 128), (16384, 64)]
                length, cap = opts[int(stable_rank(seed+2, group)[:4], 16) % len(opts)]
            if not len(left)+len(right)<length<=total:
                continue
            ids = left + body[:length-len(left)-len(right)] + right
            append(name, group, dict(id=rid, source=rid, domain=domain, prompt=ids,
                                     source_input_tokens=total, prompt_sha256=prompt_hash(ids),
                                     output_tokens=cap, natural=natural_eos))
    for group, row in natural.items():
        append("natural", group, row)

    entries = []
    for (side, name), rows in sorted(banks.items()):
        tier = "fit" if side == "fit" else "test"
        split = "screen" if side == "fit" else "confirm"
        path = out / tier / f"{name}.{split}.json"
        ordered = sorted(rows, key=lambda r: stable_rank(seed+3, r["document_group"]))
        data = dict(dataset=LONG if name!="natural" else [MATH, SHARE], split=split, workload=name,
                    tokenizer=TARGET_REPO, construction="Exact crops of real text. No padding.",
                    rows=ordered)
        write(path, data, compact=True)
        entries.append(dict(tier=tier, workload=name, file=str(path), sha256=digest(path),
                            count=len(ordered), sources=[origin(r) for r in ordered],
                            documents=[r["document_group"] for r in ordered],
                            prompt_sha256=[r["prompt_sha256"] for r in ordered]))
    train = [e for e in entries if e["tier"]=="fit"]
    test = [e for e in entries if e["tier"]=="test"]
    for key in ("sources", "documents", "prompt_sha256"):
        if {x for e in train for x in e[key]} & {x for e in test for x in e[key]}:
            raise ValueError("The blinded split overlaps by " + key)
    holdout_sources = {x for e in test for x in e["sources"]}
    holdout_hashes = {x for e in test for x in e["prompt_sha256"]}
    if holdout_sources & seen_sources or holdout_hashes & seen_prompts:
        raise ValueError("The holdout overlaps an earlier source or prompt hash.")
    write(out / "split_manifest.json", dict(
        epoch=time(), split_seed=seed, target=TARGET_REPO, prior_manifests=manifests,
        n_assigned_fit=sum(side=="fit" for side in assignment.values()),
        n_assigned_test=sum(side=="test" for side in assignment.values()),
        n_prior_document_groups_excluded=len(excluded), n_prompt_collision_rows=dropped_hash,
        entries=entries, guard="Document, canonical source, and exact prompt hash disjoint.",
        document_rule="LongBench normalized full context. Math/Chat identical templated tokens.",
        scope="The group ratio precedes workload eligibility and per-bank count caps."))
    print({f"{e['tier']}/{e['workload']}":e["count"] for e in entries}, flush=True)


def frozen_bank(source, destination, n, warm, seed):
    """Keep separate warm sources, then use registered repeats if necessary."""
    bank = read(source)
    rows = bank["rows"]
    if len(rows) < warm + min(8, n):
        raise ValueError(f"Too few independent sources in {source} for this contract.")
    ready, available = rows[:warm], rows[warm:]
    measured = []
    block = 0
    while len(measured) < n:
        for item in sorted(available, key=lambda r: stable_rank(seed+block, r["document_group"])):
            if len(measured) >= n:
                break
            row = item if block==0 else item | {"id":f"{item['id']}/phase7-repeat-{block}"}
            measured.append(row)
        block += 1
    write(destination, bank | dict(rows=ready+measured, bank_parent_sha256=digest(source),
                                    sequence_seed=seed,
                                    unique_measured_prompts=len({r["prompt_sha256"] for r in measured})),
          compact=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=Path, nargs="+", required=True)
    p.add_argument("--prior-runs", type=Path, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=771071)
    p.add_argument("--without-math-chat", action="store_true")
    a = p.parse_args()
    make_split(a.out, a.prior+list(used_banks(a.prior_runs)), a.seed,
               not a.without_math_chat)


if __name__ == "__main__":
    main()
