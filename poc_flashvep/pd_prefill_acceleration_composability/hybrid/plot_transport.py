"""Generate a connector telemetry figure and its CSV from raw Track A screens."""

import argparse
import csv
import json
from pathlib import Path

from .compare import connector_deltas


def records(track):
    for version, run, cases in (("0.26", "pd026_ds", (4096, 16384, 32768)),
                                ("0.32", "pd032_off", (4096, 16384))):
        for length in cases:
            path = track / run / f"screen{length // 1024}k.json"
            result = json.loads(path.read_text())
            metrics = connector_deltas(result)
            prefix = "vllm:nixl_"
            requests = result["summary"]["completed"]
            count = metrics[f"{prefix}bytes_transferred_count"]
            if count != requests:
                raise ValueError(f"Transfer count is not one per request: {path}")
            yield dict(runtime=version, input_tokens=length, transfer_count=int(count),
                       payload_mib=metrics[f"{prefix}bytes_transferred_sum"] / count / 2**20,
                       connector_transfer_mean_ms=1e3 * metrics[f"{prefix}xfer_time_seconds_sum"] / count,
                       connector_post_mean_ms=1e3 * metrics[f"{prefix}post_time_seconds_sum"] / count,
                       descriptor_mean=metrics[f"{prefix}num_descriptors_sum"] / count, evidence=str(path))


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="File stem for PNG, PDF and CSV")
    args = parser.parse_args()
    rows = list(records(args.track))
    with args.output.with_suffix(".csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.4), layout="constrained")
    fields = (("payload_mib", "Payload (MiB per pull)"),
              ("connector_transfer_mean_ms", "Mean transfer duration (ms)"))
    for axis, (key, label) in zip(axes, fields, strict=True):
        for version, marker, color in (("0.26", "o", "#2b6cb0"), ("0.32", "s", "#c05621")):
            points = [row for row in rows if row["runtime"] == version]
            axis.plot([row["input_tokens"] / 1024 for row in points], [row[key] for row in points],
                      linestyle="none", marker=marker, color=color, fillstyle="none", label=f"vLLM {version}")
        axis.set(xlabel="Prompt length (Ki tokens)", ylabel=label, xticks=[4, 16, 32])
        axis.grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False)
    fig.suptitle("Qwen3.5-9B native PD · NIXL telemetry · H100 × 2 · single-start screen")
    for extension in ("png", "pdf"):
        with args.output.with_suffix(f".{extension}").open("xb") as out:
            fig.savefig(out, format=extension, dpi=160)


if __name__ == "__main__":
    main()
