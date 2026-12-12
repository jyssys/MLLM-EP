"""Build independent LongBench inputs from the pinned source release."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from ..sd_pdv_motivation_discovery.config import TARGET_REPO, snapshot
from ..sd_pdv_motivation_discovery.prepare import LONG, load_sources, pools
from ..sd_pdv_phase7.common import digest, fingerprint, origin, read, stable_rank, write
from ..sd_pdv_phase7.history_builder import frozen_bank
from ..sd_pdv_phase7.test_contracts import scheduled


def counter_key(row):
    length = len(row["prompt"])
    edge = next(x for x in (1024, 4096, 8192, 16384) if length <= x)
    return row["domain"], edge


def stratified(rows, reference, total, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[counter_key(row)].append(row)
    for group in groups.values():
        group.sort(key=lambda r: stable_rank(seed, origin(r)))
    template = Counter(counter_key(r) for r in reference)
    target_n = sum(template.values())
    consumed = Counter()
    selected = []
    for step in range(1, total+1):
        live = [k for k, pool in groups.items() if pool]
        if not live:
            raise ValueError("Insufficient unique held-out sources.")
        key = max(live, key=lambda k: (template[k]*step / target_n - consumed[k], k))
        selected.append(groups[key].pop(0))
        consumed[key] += 1
    return sorted(selected, key=lambda r: stable_rank(seed+1, origin(r)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--exclude-bank", type=Path, action="append", default=[])
    p.add_argument("--exclude-split", type=Path, action="append", default=[])
    p.add_argument("--exclude-history", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=571534)
    p.add_argument("--pool-seed", type=int, default=290819)
    p.add_argument("--warm", type=int, default=12)
    p.add_argument("--n", type=int, default=1280)
    p.add_argument("--documents", type=int, default=60)
    p.add_argument("--qps", type=float, default=6.4)
    a = p.parse_args()
    reference = {origin(r): r for r in read(a.reference)["rows"]}
    bank_files = {a.reference, *a.exclude_bank}
    blocked, prompts = set(), set()
    for path in sorted(bank_files):
        for row in read(path)["rows"]:
            blocked.add(origin(row))
            prompts.add(row["prompt_sha256"])
    for path in a.exclude_split:
        for entry in read(path)["entries"]:
            blocked.update(entry["sources"])
            prompts.update(entry["prompt_sha256"])
    # The split files do not cover older online cohorts used in the
    # frozen fit. Check both the fitted prompt and its original source.
    history_sources = set()
    for path in a.exclude_history:
        for cohort in read(path):
            prompts.update(row[9] for row in cohort["rows"])
            history_sources.add(Path(cohort["path"]))
    for path in sorted(history_sources):
        blocked.update(origin(row) for row in read(path)["rows"])
    tok = AutoTokenizer.from_pretrained(snapshot(TARGET_REPO), local_files_only=True)
    records = [r for r in load_sources("holdout") + load_sources("screen") if r[0] not in blocked]
    records.sort(key=lambda r: stable_rank(a.pool_seed, r[0]))
    n_candidate = min(200, len(records)//2)
    if n_candidate < a.warm+a.documents:
        raise ValueError("Too few unreserved source records for the test bank.")
    candidates = [r for r in pools(tok, records, n_candidate, ["w6"])["w6"]
                  if r["prompt_sha256"] not in prompts]
    selection = stratified(candidates, reference.values(), a.warm+a.documents, a.pool_seed)
    for row in selection:
        row["document_group"] = origin(row)
    parent = a.out/"unique"/"w6.confirm.json"
    write(parent, dict(dataset=LONG, tokenizer=TARGET_REPO, workload="w6", split="confirm",
                       construction="New source IDs and prompt hashes. Stratify only by input size and task.",
                       rows=selection), compact=True)
    bank = a.out/"banks"/"w6.confirm.json"
    frozen_bank(parent, bank, a.n, a.warm, a.pool_seed)
    arrivals = scheduled(a.n, a.qps, "poisson", a.seed)
    write(a.out/"test_inputs.json", dict(status="INPUTS_ONLY", bank=str(bank), bank_sha256=digest(bank),
        seed=a.seed, qps=a.qps, n=a.n, warm=a.warm, arrival="poisson", arrival_schedule=arrivals,
        distinct_measured_documents=a.documents, arrival_window_s=arrivals[-1],
        document_hashes=[fingerprint(origin(r)) for r in selection[a.warm:]],
        prompt_hashes=[r["prompt_sha256"] for r in selection[a.warm:]],
        excluded_sources=len(blocked), excluded_prompt_hashes=len(prompts),
        excluded_actual_history_cohorts=len(history_sources),
        excluded_files={str(f):digest(f)
                        for f in sorted(bank_files|set(a.exclude_split)|set(a.exclude_history))}))
    print("New LongBench test documents:", a.documents, "scheduled seconds:", arrivals[-1], flush=True)


if __name__ == "__main__":
    main()
