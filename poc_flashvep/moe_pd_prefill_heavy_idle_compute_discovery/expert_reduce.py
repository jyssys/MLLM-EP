"""Reduce transported expert- and row-split physical measurements."""

import argparse
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import median


MODES = ("expert", "expert_rows", "token")
MODE_LABELS = ("Whole experts", "Rows within experts", "Whole token rows")
COLORS = ("#287297", "#d07724", "#438257")


def read_trials(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def p50(arm, name="cuda_ms"):
    return arm["timing"][name]["p50"]


def measured_enclosures(rows):
    measured = []
    for case in rows:
        tokens = case["geometry"][0]
        for name, arm in case["arms"].items():
            if not arm["numerical_gate_pass"]:
                continue
            mode = next(mode for mode in reversed(MODES) if name.startswith(mode + "_"))
            samples = sorted(sample["P_to_D_cuda_ms"] + sample["D_work_cuda_ms"] for sample in arm["raw_timing"])
            measured.append({
                "workload": case["source"].get("workload") or "Captured",
                "context": case["source"].get("context"), "query_rows": tokens,
                "arm": name, "mode": mode, "samples": len(samples),
                "D_enclosure_p50_ms": median(samples), "D_enclosure_p95_ms": samples[ceil(.95 * len(samples)) - 1],
                "P_full_path_p95_ms": arm["timing"]["cuda_ms"]["p95"],
                "D_assigned_route_rows": arm["plan"]["D_route_assignments"],
                "D_assignment_fraction": arm["plan"]["D_route_fraction"],
                "D_unique_inputs": arm["plan"]["D_unique_token_rows"],
                "D_unique_input_fraction": arm["plan"]["D_unique_token_rows"] / tokens,
                "round_trip_bytes": arm["P_to_D_logical_bytes"] + arm["D_to_P_logical_bytes"],
                "matched_token_arm": arm.get("route_count_matched_generic_control"),
            })
    return {
        "evidence": "MEASURED_PHYSICAL",
        "D_enclosure": "Same D stream from P-to-D input-copy begin to D expert completion.",
        "scope": "Physical standalone replay. A user-specified time budget is not a prediction of safe online D idle. "
                 "D-to-P return and P-side join are included separately in the full P path.",
        "p95": "Nearest-rank per configuration. With 14 measured repeats p95 equals the largest observed sample.",
        "arms": measured,
    }


def useful_work(arms, budget):
    return max((arm["D_assigned_route_rows"] for arm in arms if arm["D_enclosure_p95_ms"] <= budget), default=0)


def reduce(rows):
    records = []
    for case in rows:
        baseline = case["native"]["cuda_ms"]["p50"]
        all_arms = case["arms"]
        lower_bound = baseline + case["source"].get("post_attention_norm_cuda_ms", 0.)
        best = {}
        for mode in MODES:
            eligible = {
                name: arm for name, arm in all_arms.items()
                if name.startswith(mode + "_") and arm["numerical_gate_pass"] and (
                    mode != "expert" or not name.startswith("expert_rows_")
                )
            }
            if not eligible:
                continue
            candidate, arm = min(eligible.items(), key=lambda item: p50(item[1]))
            cost = p50(arm)
            comparison = arm.get("route_count_matched_generic_control")
            generic_lead = 1 - cost / p50(all_arms[comparison]) if comparison else None
            best[mode] = {
                "arm": candidate, "expert_path_cuda_ms": cost, "host_ms": p50(arm, "host_ms"),
                "native_expert_path_reduction": 1 - cost / baseline,
                "optimistic_block_path_reduction": (baseline - cost) / lower_bound,
                "matched_generic_reduction": generic_lead,
                "matched_generic_arm": comparison,
                "relative_l2": arm["correctness"]["relative_l2"],
                "P_to_D_bytes": arm["P_to_D_logical_bytes"], "D_to_P_bytes": arm["D_to_P_logical_bytes"],
                "D_route_fraction": arm["plan"]["D_route_fraction"],
                "D_unique_token_rows": arm["plan"]["D_unique_token_rows"],
                "D_unchanged_experts": arm["plan"]["D_active_experts"],
            }
        records.append({"name": case["name"], "layer": case["layer"], "workload": case["source"].get("workload"),
                        "rows": case["geometry"][0], "context": case["source"].get("context"),
                        "source": case["source"].get("source"), "native_expert_cuda_ms": baseline,
                        "native_expert_host_ms": case["native"]["host_ms"]["p50"],
                        "numerical_gate_total_pass": sum(row["numerical_gate_pass"] for row in all_arms.values()),
                        "measured_arms": len(all_arms), "best": best})
    return {"evidence": "MEASURED_PHYSICAL", "scope": "One MoE block and actual P/D peer transfers."
            " Block estimates omit known non-expert costs and are optimistic when positive."
            " Whole-model and online effectiveness require separate evidence.", "cases": records}


def draw(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, tx) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    records = sorted(summary["cases"], key=lambda row: (
        row["workload"] or "", row["context"] or 0, row["rows"]))
    large = [row for row in records if row["rows"] >= 8192]
    records = large or records
    positions = list(range(len(records)))
    labels = []
    for row in records:
        size = f"{row['context'] // 1024}K ctx" if row["context"] else "Captured"
        workload = row["workload"] or ""
        labels.append(f"{row['rows']:,} rows\n{size}\n{'Natural' if workload.startswith('long') else 'Fixed'}")
    for col, mode, label in zip(COLORS, MODES, MODE_LABELS, strict=True):
        values = [row["best"].get(mode, {}) for row in records]
        compare = [100 * value["native_expert_path_reduction"] if value else float("nan") for value in values]
        ab = [100 * value["matched_generic_reduction"] if value and value["matched_generic_reduction"] is not None
              else float("nan") for value in values]
        ax.plot(positions, compare, marker="o", lw=1.7, color=col, label=label)
        if mode != "token":
            tx.plot(positions, ab, marker="o", lw=1.7, color=col, label=label)
    for panel, title, ylabel in (
        (ax, "Physical expert critical path", "Reduction vs native P-only (%)"),
        (tx, "Equal assigned route work", "Reduction vs whole-token control (%)"),
    ):
        panel.axhline(0, color="#515860", lw=1)
        panel.axhline(10, color="#515860", lw=1, linestyle="--", alpha=.7)
        panel.set_title(title, loc="left", fontweight="bold")
        panel.set_ylabel(ylabel)
        panel.set_xlabel("Prefill query rows and original causal context")
        panel.set_xticks(positions, labels, fontsize=8)
        panel.grid(axis="y", alpha=.2)
        panel.spines[["top", "right"]].set_visible(False)
        panel.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def draw_budget(evidence, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    target = [row for row in evidence["arms"] if row["query_rows"] == row["context"] == 16384]
    workloads = sorted({row["workload"] for row in target})
    if not workloads:
        raise ValueError("The D useful-work figure requires the measured 16K query fixtures")
    maximum = ceil(2 * max(row["D_enclosure_p95_ms"] for row in target)) / 2
    fig, axes = plt.subplots(1, len(workloads), figsize=(5.8 * len(workloads), 4.25),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    for ax, workload in zip(axes[0], workloads, strict=True):
        for mode, label, color in zip(MODES, MODE_LABELS, COLORS, strict=True):
            cells = [row for row in target if row["workload"] == workload and row["mode"] == mode]
            budgets = sorted({0, maximum, *(arm["D_enclosure_p95_ms"] for arm in cells)})
            completed = [useful_work(cells, budget) for budget in budgets]
            ax.step(budgets, completed, where="post", lw=2, color=color, label=label)
        title = "Captured input" if workload == "Captured" else (
            "Natural document" if workload.startswith("long") else "Fixed-length document")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Hypothetical D time budget (ms)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Most original expert assignments completed")
    axes[0][0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("Useful expert work at a 16K query · measured D input transfer + execution", fontweight="bold")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def draw_assignments(evidence, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = [row for row in evidence["arms"] if row["query_rows"] == row["context"] == 16384]
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(11.6, 4.35), layout="constrained")
    for mode, label, color in zip(MODES, MODE_LABELS, COLORS, strict=True):
        cells = [row for row in target if row["mode"] == mode]
        natural = [row for row in cells if row["workload"].startswith("long")]
        fixed = [row for row in cells if not row["workload"].startswith("long")]
        for panel, key, factor in ((ax, "D_unique_input_fraction", 100), (tx, "round_trip_bytes", 1e-6)):
            panel.scatter([100 * row["D_assignment_fraction"] for row in fixed],
                          [factor * row[key] for row in fixed], color=color, label=label, s=26, alpha=.75)
            panel.scatter([100 * row["D_assignment_fraction"] for row in natural],
                          [factor * row[key] for row in natural], facecolors="none", edgecolors=color, s=30)
    ax.set_title("How many original rows must move?", loc="left", fontweight="bold")
    tx.set_title("How much payload must travel?", loc="left", fontweight="bold")
    ax.set_ylabel("Unique input rows copied to D (%)")
    tx.set_ylabel("Total dispatch and return payload (MB)")
    for panel in (ax, tx):
        panel.set_xlabel("Original expert assignments executed on D (%)")
        panel.grid(alpha=.18)
        panel.spines[["top", "right"]].set_visible(False)
    tx.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Measured 16K query allocations · solid fixed, open natural", fontweight="bold")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--budget-data", type=Path)
    parser.add_argument("--budget-plot", type=Path)
    parser.add_argument("--assignment-plot", type=Path)
    args = parser.parse_args()
    rows = read_trials(args.trials)
    result = reduce(rows)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(result, indent=2) + "\n")
    if args.plot and result["cases"]:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        draw(result, args.plot)
    if args.budget_data or args.budget_plot or args.assignment_plot:
        enclosures = measured_enclosures(rows)
        if args.budget_data:
            args.budget_data.parent.mkdir(parents=True, exist_ok=True)
            args.budget_data.write_text(json.dumps(enclosures, indent=2) + "\n")
        for output, renderer in ((args.budget_plot, draw_budget), (args.assignment_plot, draw_assignments)):
            if output:
                output.parent.mkdir(parents=True, exist_ok=True)
                renderer(enclosures, output)


if __name__ == "__main__":
    main()
