"""Freeze the online load and common EAGLE3 budget from independent calibration."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean

from ..disaggregated_hybrid_inference_discovery.analyze import rows, summary
from .analyze import all_slo, decode_pass


def stage(root, lane, case, method="ar", family="dense"):
    path = root / f"{family}-{lane}-{method}-calibration" / "result" / case / "requests.jsonl"
    records = rows(path)
    if len(records) != 64 or any(r["status"] != "OK" for r in records):
        raise RuntimeError(f"Unqualified finite-stage reference {path}")
    return len(records) / (max(r["finish"] for r in records) - min(r["arrival"] for r in records))


def tune(root):
    results = {}
    for budget in (3, 5):
        arms = {}
        for arch in ("dp", "pd"):
            file = root / f"dense-{arch}-eagle3-k{budget}/result/tune/requests.jsonl"
            if not file.exists():
                continue
            requests = rows(file)
            done = [r for r in requests if r["status"] == "OK"]
            decode = sum(r["tpot_ms"] <= 33 and max(r["itl_ms"], default=0) <= 34 for r in done)
            arms[arch] = {"completed": len(done), "decode_pass": decode,
                          "e2e_p95_ms": summary(1000 * (r["finish"] - r["arrival"]) for r in done)["p95"]}
        results[budget] = arms
    eligible = {k: geometric_mean(arm["e2e_p95_ms"] for arm in arms.values())
                for k, arms in results.items()
                if len(arms) == 2 and all(x["completed"] == 32 and x["decode_pass"] >= 31 for x in arms.values())}
    return min(eligible, key=eligible.get) if eligible else 3, results


def match_target_cache(root):
    paths = {"ar": root / "dense-prefill-ar-calibration/result/kv_layout.json"}
    for method in ("eagle3", "dflash"):
        paths[method] = root / f"dense-pd-{method}-smoke-v2/result/kv_layout.json"
    layouts = {}
    for method, file in paths.items():
        if not file.exists():
            continue
        sample = next(iter(json.loads(file.read_text()).values()))[0]
        if len(sample["cache_groups"]) == 1 and sample["cache_groups"][0]["class"] == "FullAttentionSpec":
            layouts[method] = sample
    target = min(l["cache_num_blocks"] for l in layouts.values())
    budgets = {}
    for method, layout in layouts.items():
        block = layout["allocated_cache_bytes"] // layout["cache_num_blocks"]
        budgets[method] = {"budget_bytes": target * block, "target_blocks": target,
                           "target_block_tokens": layout["cache_groups"][0]["block_tokens"]}
    (root / "factorial_cache_gib.tsv").write_text("".join(
        f"{method} {data['budget_bytes'] / 2**30} {data['target_blocks']}\n" for method, data in budgets.items()))
    return budgets


def moe_eagle_choice(root):
    candidates = {}
    for budget in (1, 3):
        arms = {}
        for arch in ("dp", "pd"):
            folder = root / f"moe-{arch}-eagle3-k{budget}-calibration" / "result" / "tune16"
            if not (folder / "requests.jsonl").exists():
                break
            records = rows(folder / "requests.jsonl")
            if len(records) != 24 or any(r["status"] != "OK" for r in records):
                break
            arms[arch] = {"decode": sum(map(decode_pass, records)), "joint": sum(map(all_slo, records)),
                          "e2e_p95_ms": summary(1000 * (r["finish"] - r["arrival"]) for r in records)["p95"]}
        if len(arms) == 2:
            candidates[budget] = arms

    def objective(arms):
        return (arms["pd"]["decode"] >= 23, sum(a["joint"] for a in arms.values()),
                -geometric_mean(a["e2e_p95_ms"] for a in arms.values()))

    width = max(candidates, key=lambda k: objective(candidates[k])) if len(candidates) == 2 else 3
    (root / "moe-eagle3-choice.json").write_text(json.dumps({"selected_width": width, "candidates": candidates,
                                                           "paired_complete": len(candidates) == 2}, indent=2) + "\n")
    return width


def practical_choice(root, arch, method):
    candidates = []
    for budget in (4096, 8192, 16384):
        folder = root / f"dense-{arch}-{method}-b{budget}-practical-calibration" / "result"
        cohorts = []
        for case in ("tune4", "tune16"):
            if not (data := folder / case / "requests.jsonl").exists():
                break
            requests = rows(data)
            if len(requests) != 24 or any(r["status"] != "OK" for r in requests):
                break
            decode = [r for r in requests if r["tpot_ms"] <= 33 and max(r["itl_ms"], default=0) <= 34]
            e2e = summary(1000 * (r["finish"] - r["arrival"]) for r in requests)["p95"]
            cohorts.append({"case": case, "absolute_decode": len(decode),
                            "joint": sum(r["arrival_ttft_ms"] <= 5000 for r in decode), "e2e_p95_ms": e2e})
        if len(cohorts) == 2:
            candidates.append({"batch_tokens": budget, "cohorts": cohorts})

    def objective(candidate):
        arms = candidate["cohorts"]
        return (all(r["absolute_decode"] >= 23 for r in arms), sum(r["joint"] for r in arms),
                -geometric_mean(r["e2e_p95_ms"] for r in arms))

    selected = max(candidates, key=objective)["batch_tokens"] if candidates else 8192
    path = root / f"practical-choice-{arch}-{method}.json"
    path.write_text(json.dumps({"evidence": "MEASURED_ONLINE" if candidates else "NOT_RUN",
                               "selected_batch_tokens": selected, "candidates": candidates}, indent=2) + "\n")
    return selected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    selectors = cli.add_mutually_exclusive_group()
    selectors.add_argument("--relative", nargs=2, metavar=("ARCH", "METHOD"))
    selectors.add_argument("--practical", nargs=2, metavar=("ARCH", "METHOD"))
    selectors.add_argument("--moe-near", action="store_true")
    selectors.add_argument("--moe-eagle", action="store_true")
    args = cli.parse_args()
    root = args.root
    if args.practical:
        print(practical_choice(root, *args.practical))
        return
    if args.moe_eagle:
        print(moe_eagle_choice(root))
        return
    if args.moe_near:
        rates = {}
        for method in ("ar", "eagle3", "dflash"):
            try:
                rates[method] = stage(root, "prefill", "sat16", method=method, family="moe")
            except (OSError, RuntimeError):
                continue
        reference = round(.94 * rates["ar"], 4)
        (root / "moe-calibration.json").write_text(json.dumps(
            {"reference": "Independent finite 16K P-only BF16 reference", "P_requests_per_s": rates,
             "fixed_pair_near_qps": reference, "fraction_of_AR_stage": .94}, indent=2) + "\n")
        print(f"{reference:.4f}")
        return
    if args.relative:
        arch, method = args.relative
        if arch == "pd":
            path = root / f"dense-pd-{method}-bursts/result/burst4-b32-decode-capacity.json"
            burst = json.loads(path.read_text())
            rate = min(stage(root, "prefill", "sat4", method), burst["n"] / burst["elapsed_s"])
        else:
            rate = stage(root, "dp", "sat4", method)
        print(f"{0.60*rate:.4f}")
        return
    rates = {f"{role}_{case}": stage(root, role, case) for role in ("prefill", "dp")
             for case in ("sat4", "sat16")}
    reference = min(rates["prefill_sat4"], rates["dp_sat4"])
    mid, upper = .60 * reference, .90 * reference
    budget, observations = tune(root)
    cache = match_target_cache(root)
    (root / "factorial_contract.txt").write_text(f"{mid:.4f} {upper:.4f} {budget}\n")
    (root / "calibration_contract.json").write_text(json.dumps(
        {"measured_finite_request_rates": rates, "offered_qps_4k": [round(mid, 4), round(upper, 4)],
         "historical_16k_rates": [.80, 1.85, 2.60], "eagle3_budget": budget, "calibration_arms": observations,
         "controlled_cache": cache},
        indent=2) + "\n")


if __name__ == "__main__":
    main()
