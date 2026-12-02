"""Compare matched clean cohorts and protect the all-offered SLO contract."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random

from ..disaggregated_hybrid_inference_discovery.analyze import quantile, rows, summary
from ..pd_sd_composability_discovery.analyze import all_slo, decode_pass, success
from .analyze import compare_outputs, load


def bootstrap_paired(left, right, statistic=.95):
    if not left:
        return {"delta_ms": None, "ci95_ms": [None, None]}
    difference = quantile(right, statistic) - quantile(left, statistic)
    window = min(len(left), 8)
    rng = Random(71941)
    deltas = []
    for _ in range(800):
        blocks = rng.choices(range(len(left) - window + 1), k=(len(left) + window - 1) // window)
        indices = [i for start in blocks for i in range(start, start + window)][:len(left)]
        deltas.append(quantile((right[i] for i in indices), statistic) - quantile((left[i] for i in indices), statistic))
    return {"delta_ms": difference, "ci95_ms": [quantile(deltas, .025), quantile(deltas, .975)]}


def matched(left, right):
    left = sorted(left, key=lambda r: r["study_request_index"])
    right = sorted(right, key=lambda r: r["study_request_index"])
    if len(left) != len(right):
        raise ValueError("Offered cohorts differ")
    origin_a, origin_b = left[0]["arrival"], right[0]["arrival"]
    for a, b in zip(left, right, strict=True):
        if (a["id"], a["input"], a["expected_output"]) != (b["id"], b["input"], b["expected_output"]) or abs(
                a["arrival"] - origin_a - b["arrival"] + origin_b) > 1e-5:
            raise ValueError("Cohort identity, lengths, or arrival offsets differ")
    return list(zip(left, right, strict=True))


@lru_cache(maxsize=8)
def strata(path):
    return {index: request["yield_stratum"] for index, request in enumerate(load(path)["requests"])
            if "yield_stratum" in request}


def group_metrics(pairs, groups):
    output = {}
    for stratum in sorted(set(groups.values())):
        band = [(a, b) for a, b in pairs if groups.get(a["study_request_index"]) == stratum]
        if not band:
            continue
        endpoints = []
        for group in zip(*band, strict=True):
            valid = [r for r in group if success(r)]
            endpoints.append({"offered": len(group), "completed": len(valid), "decode": sum(map(decode_pass, group)),
                              "joint": sum(map(all_slo, group)), "ttft_ms": summary(r["arrival_ttft_ms"] for r in valid),
                              "tpot_ms": summary(r["tpot_ms"] for r in valid),
                              "positive_gap_ms": summary(x for r in valid for x in r["itl_ms"] if x > 0),
                              "e2e_ms": summary(1000 * (r["finish"] - r["arrival"]) for r in valid)})
        output[stratum] = endpoints
    return output


def compare(root, base, probe):
    left = rows(root / base["root"] / "requests.jsonl")
    right = rows(root / probe["root"] / "requests.jsonl")
    all_pairs = matched(left, right)
    paired = [(a, b) for a, b in all_pairs if success(a) and success(b)]
    contrast = {key: bootstrap_paired([metric(a) for a, _ in paired], [metric(b) for _, b in paired]) for key, metric in (
        ("ttft", lambda r: r["arrival_ttft_ms"]), ("tpot", lambda r: r["tpot_ms"]),
        ("e2e", lambda r: (r["finish"] - r["arrival"]) * 1000),
        ("request_max_gap", lambda r: max(r["itl_ms"], default=0)),
    )}
    eps = {"ttft_p95": ("ttft_ms", "p95"), "tpot_p95": ("tpot_ms", "p95"),
           "positive_p99": ("positive_gap_ms", "p99"), "e2e_p95": ("e2e_ms", "p95")}
    ratio = {key: probe[name][tail] / base[name][tail] if base[name][tail] and probe[name][tail] is not None else None
             for key, (name, tail) in eps.items()}
    entering = sorted(right, key=lambda r: r["arrival"])
    quartiles = [entering[i * len(entering) // 4:(i + 1) * len(entering) // 4] for i in range(4)]
    fairness = {}
    if "mixed512" in base["name"]:
        case = base["name"].removesuffix("_clean_before")
        folder = (root / base["root"]).parent
        arguments = load(folder / "controller.json")["argv"]
        file, = [Path(arguments[i + 1].split(":", 2)[1]) for i, arg in enumerate(arguments)
                 if arg == "--case" and arguments[i + 1].startswith(case + ":")]
        fairness = group_metrics(all_pairs, strata(file))
    return {"evidence": "MEASURED_ONLINE", "base": base["root"], "probe": probe["root"], "method": probe["method"],
            "qps": probe["qps"], "n": len(all_pairs),
            "completed_pairs": len(paired), "paired_p95_on_completed": contrast, "ratio_of_tails": ratio,
            "all_offered_decode": [base["decoded_pass"], probe["decoded_pass"]],
            "all_offered_joint": [base["joint_pass"], probe["joint_pass"]],
            "goodput": [base["goodput"], probe["goodput"]],
            "committed_tokens_s": [base["output_tokens_per_s"], probe["output_tokens_per_s"]],
            "case_pass_changes": {
                "decode_gained": sum(decode_pass(b) and not decode_pass(a) for a, b in all_pairs),
                "decode_lost": sum(decode_pass(a) and not decode_pass(b) for a, b in all_pairs),
                "joint_gained": sum(all_slo(b) and not all_slo(a) for a, b in all_pairs),
                "joint_lost": sum(all_slo(a) and not all_slo(b) for a, b in all_pairs)},
            "arrival_quartile_ttft_p95": [quantile((r["arrival_ttft_ms"] for r in band if success(r)), .95)
                                          for band in quartiles],
            "frozen_yield_stratum_metrics": fairness,
            "sequence_comparison": compare_outputs(left, right)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("online", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--only", default="")
    args = cli.parse_args()
    groups = defaultdict(list)
    for arm in load(args.online)["online"]:
        label = arm["name"].removesuffix("_clean_before")
        if not label.endswith(("_clean_after", "_observer")) and arm["n"] >= 24:
            groups[arm["gpus"], arm["method"], arm["trace_sha256"], arm["qps"], arm["n"], arm["natural"]].append(arm)
    output = []
    for arms in groups.values():
        refs = [r for r in arms if r["epoch"].startswith(("pressure-dp", "placement-dp"))
                and r["routing"] == "least-requests"]
        if refs:
            for probe in arms:
                if probe is not refs[0] and args.only in probe["epoch"]:
                    output.append(compare(args.root, refs[0], probe))
        controls = {r["routing"]: r for r in arms if r["routing"] in {"spread", "paired-completion"}}
        service = [r for r in arms if r["routing"] == "service-time"]
        if {"spread", "paired-completion"} <= controls.keys() and args.only in controls["paired-completion"]["epoch"]:
            output.append(compare(args.root, controls["spread"], controls["paired-completion"]))
            output.extend(compare(args.root, reference, controls["paired-completion"]) for reference in service)
        if mean_only := next((r for r in service if "service-mean-only" in r["epoch"]), None):
            for domain in service:
                if (domain is not mean_only and args.only in domain["epoch"]
                        and domain["controller"] == mean_only["controller"]
                        and domain["mixed_cap"] == mean_only["mixed_cap"]):
                    output.append(compare(args.root, mean_only, domain)
                                  | {"comparison_objective": "service_cost_feature_ablation"})
        existing = [r for r in arms if r["controller"] != "bounded-drain" and r["routing"] != "paired-completion"
                    and r["decoded_pass"] / r["n"] >= .95]
        if not existing:
            continue
        best = {"slo_feasible_e2e": min(existing, key=lambda r: r["e2e_ms"]["p95"]),
                "slo_feasible_goodput": max(existing, key=lambda r: r["goodput"])}
        for probe in arms:
            if args.only in probe["epoch"] and (probe["controller"] == "bounded-drain" or probe["routing"] == "paired-completion"):
                for objective, ref in best.items():
                    output.append(compare(args.root, ref, probe) | {"comparison_objective": objective})
    args.out.write_text(json.dumps(output, separators=(",", ":")) + "\n")
    print(f"{len(output)} clean paired policy contrasts")


if __name__ == "__main__":
    main()
