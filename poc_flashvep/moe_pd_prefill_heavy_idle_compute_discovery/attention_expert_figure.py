"""Render measured C replay wall times without relabeling serial gains as native gains."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.raw.read_text())
    cases = [row for row in record["cases"] if row["correctness_gate"] and row.get("wall_ms")]
    if not cases:
        raise ValueError("No correctness-qualified physical measurements")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = (
        ("native_large", "Native batched"), ("native_micro2", "Local 2"), ("native_micro4", "Local 4"),
        ("dp2_micro2", "DP2 × 2"), ("dp2_micro4", "DP2 × 4"),
        ("serial2", "Serial peer 2"), ("serial4", "Serial peer 4"),
        ("pipeline2", "Pipeline 2"), ("pipeline4", "Pipeline 4"),
    )
    colors = ("#456481", "#5e88a0", "#a2bac7", "#255a4a", "#7db09a", "#c9b7aa", "#a47c61", "#e4a641", "#bb5b2b")
    fig, ax = plt.subplots(figsize=(max(8, 2 * len(cases) + 3), 4.75), layout="constrained")
    width = 0.086
    for offset, ((key, label), color) in enumerate(zip(methods, colors, strict=True)):
        data = [(i + width * (offset - 4), row["wall_ms"][key]["p50"])
                for i, row in enumerate(cases) if key in row["wall_ms"]]
        if data:
            x, y = zip(*data)
            ax.bar(x, y, width, label=label, color=color)
    labels = [f"{g['batch']} × {g['query']:,} queries\n{g['past']:,} cached / req"
              for g in (row["geometry"] for row in cases)]
    ax.set(xticks=range(len(cases)), xticklabels=labels, ylabel="Paired physical median wall time (ms)",
           title=f"Attention–Expert pipeline on H200 · {len(record['layers'])} original decoder layers")
    ax.legend(ncols=3, frameon=False)
    ax.grid(axis="y", alpha=.2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)


if __name__ == "__main__":
    main()
