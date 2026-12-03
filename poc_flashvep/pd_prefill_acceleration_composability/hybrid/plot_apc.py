"""Plot independent paired APC starts for the fixed repeated-prefix trace."""

import argparse
import json
from pathlib import Path


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    measured = json.loads(args.stats.read_text())
    if len(measured["starts"]) != 6:
        raise ValueError("Expected 3 independent OFF/ON pairs")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), layout="constrained")
    columns = (("ttft_p95_ms", "TTFT p95 (ms)"), ("tbt_p99_ms", "Positive delivery gap p99 (ms)"),
               ("d_interarrival_p05_ms", "D submission interval p05 (ms)"))
    for axis, (key, ylabel) in zip(axes, columns, strict=True):
        pairs = zip(measured["starts"][::2], measured["starts"][1::2], strict=True)
        for pair, (off, on) in enumerate(pairs, start=1):
            if off["arm"] != "off" or on["arm"] != "on" or off["start_pair"] != on["start_pair"]:
                raise ValueError("The paired starts are not aligned")
            x_offset = (pair - 2) * .045
            axis.plot([0 + x_offset, 1 + x_offset], [off[key], on[key]], marker="o", label=f"Pair {pair}")
        axis.set(xlim=(-.25, 1.25), xticks=[0,1], xticklabels=["APC off", "APC on"], ylabel=ylabel)
        axis.grid(axis="y", alpha=.25)
    axes[-1].legend(frameon=False)
    fig.suptitle("Native hybrid PD · 16K repeated-prefix control · 32 requests per start")
    for extension in ("png", "pdf"):
        with args.output.with_suffix(f".{extension}").open("xb") as out:
            fig.savefig(out, format=extension, dpi=160)


if __name__ == "__main__":
    main()
