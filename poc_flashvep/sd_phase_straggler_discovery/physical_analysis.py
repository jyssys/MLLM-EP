"""Reduce matched native iterations and freeze a deadline-control cost table."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..disaggregated_hybrid_inference_discovery.analyze import rows, summary


def reduce(path):
    data = rows(path)
    contract = data[0]
    grouped = defaultdict(list)
    for row in data[1:]:
        if not row["warmup"]:
            grouped[row["context"], row["decoders"], row["arm"], row["chunk"]].append(row)
    method = contract["options"]["method"]
    comparisons = []
    for (context, active, arm, chunk), group in sorted(grouped.items()):
        clean = [row for row in group if not row["traced"]]
        observed = [row for row in group if row["traced"]]
        fingerprint = {str(row["decoder_state"]) for row in group}
        prefill = {str(row["prefill_state"]) for row in group}
        base = summary(row["wall_ms"] for row in clean)
        traced = summary(row["wall_ms"] for row in observed)
        drift = {p: abs(traced[p] / base[p] - 1) for p in ("p50", "p95") if traced[p] is not None and base[p]}
        scoped = defaultdict(list)
        for entry in observed:
            for component, duration in entry["scope_ms"].items():
                scoped[component].append(duration)
        comparisons.append({"context": context, "active": active, "arm": arm, "chunk": chunk,
                            "clean_wall_ms": base, "scoped_wall_ms": traced, "observer_shift": drift,
                            "online_step_cost_ms": base["p95"], "scopes_ms": {k: summary(v) for k, v in scoped.items()},
                            "wall_evidence": "MEASURED_PHYSICAL" if len(fingerprint) == len(prefill) == 1 else "DIAGNOSTIC",
                            "scope_evidence": "MEASURED_PHYSICAL" if drift and max(drift.values()) <= .05
                            and len(fingerprint) == len(prefill) == 1 else "DIAGNOSTIC",
                            "decoder_state_variants": len(fingerprint), "prefill_state_variants": len(prefill),
                            "committed": summary(row["committed"] for row in clean),
                            "greedy_outputs_unique": len({row["decode_outputs_sha256"] for row in clean})})
    matched = []
    for context, active in sorted({(x["context"], x["active"]) for x in comparisons}):
        arms = {(x["arm"], x["chunk"]): x for x in comparisons
                if (x["context"], x["active"]) == (context, active)}
        keys = [("mixed", 0), ("mixed", 128), ("pure", 8064), ("pure", 8192)]
        if any(key not in arms for key in keys):
            continue
        clean = {(row["replicate"], row["arm"], row["chunk"]): row for key in keys
                 for row in grouped[context, active, *key] if not row["traced"]}
        paired = []
        for rep in sorted({key[0] for key in clean}):
            if any((rep, *key) not in clean for key in keys):
                continue
            dec, mix, pure_short, pure_long = (clean[rep, *key] for key in keys)
            states = [row["decoder_state"] for row in (dec, mix, pure_short, pure_long)]
            prefill = [row["prefill_state"] for row in (dec, mix, pure_short, pure_long)]
            strict = states.count(states[0]) == prefill.count(prefill[0]) == 4
            extra = mix["wall_ms"] - dec["wall_ms"]
            marginal = pure_long["wall_ms"] - pure_short["wall_ms"]
            amortized = pure_long["wall_ms"] / 64
            paired.append({"replicate": rep, "equivalent_start_state": strict,
                           "canonical_output_order": "decode_output_counts" in dec and "decode_output_counts" in mix,
                           "equal_decode_outputs": dec["decode_outputs_sha256"] == mix["decode_outputs_sha256"],
                           "mixed_over_decode_ms": extra, "pure_128_marginal_ms": marginal,
                           "pure_128_amortized_ms": amortized,
                           "possible_step_saving_marginal_ms": extra - marginal,
                           "possible_step_saving_amortized_ms": extra - amortized})
        matched.append({"context": context, "active": active, "pairs": paired,
                        "evidence": "MEASURED_PHYSICAL" if all(p["equivalent_start_state"] for p in paired)
                        else "DIAGNOSTIC"})
    return {"method": method, "contract": contract, "comparisons": comparisons, "matched": matched, "source": str(path)}


def table(record):
    bands = defaultdict(list)
    for row in record["comparisons"]:
        if row["arm"] == "mixed" and row["wall_evidence"] == "MEASURED_PHYSICAL":
            bands[row["active"], row["context"]].append((row["chunk"], row["online_step_cost_ms"]))
    columns = []
    for (active, context), entries in sorted(bands.items()):
        upper = 0.0
        frontier = []
        for chunk, time in sorted(entries):
            upper = max(upper, time)
            frontier.append([chunk, upper])
        columns.append({"active": active, "context": context, "frontier": frontier})
    return {"method": record["method"], "calibration": record["source"], "bands": columns,
            "engine_deadline_ms": 34, "server_reserve_ms": 4, "max_zero_prefill_ms": 150}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    results = [reduce(path) for path in sorted(args.root.glob("native-state-*/physical.jsonl"))
               if (path.parent / "state/complete.json").is_file()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "physical.json").write_text(json.dumps(results, separators=(",", ":")) + "\n")
    for record in results:
        if Path(record["source"]).parent.name == f"native-state-{record['method']}":
            (args.out / f"deadline-{record['method']}.json").write_text(json.dumps(table(record), indent=2) + "\n")
    print(f"{len(results)} physical replay campaigns")


if __name__ == "__main__":
    main()
