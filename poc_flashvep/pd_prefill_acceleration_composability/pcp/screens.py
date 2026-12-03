#!/usr/bin/env python3
"""Export comparable PCP screen metrics and label incomplete runs."""
import argparse
import csv
import json
from pathlib import Path
import re

from .compare import crosscheck, describe


HERE = Path(__file__).resolve().parent


def scope(arm):
    if "audit" in arm:
        return "CORRECTNESS_ONLY"
    return "MEASURED_ONLINE_SCREEN"


def unified_rows(arms, reference):
    for arm, directory in arms.items():
        for path in sorted(directory.glob("online*.json")):
            if not re.fullmatch(r"online\d+\.json", path.name):
                continue
            raw = json.loads(path.read_text())
            input_key = Path(raw["manifest_path"]).stem
            receipt = json.loads((HERE / "workloads" / f"{input_key}.json").read_text())
            if raw["manifest_sha256"] != receipt["frozen_manifest_sha256"]:
                raise ValueError(f"Manifest receipt hash mismatch for {path}")
            actual = describe(raw)
            stats = actual["summary"] or {}
            completed = stats.get("completed", 0)
            valid = completed == len(receipt["rows"])
            counterpart = reference.get(raw["manifest_sha256"])
            matching = crosscheck(counterpart, raw).get("matched") if counterpart else None
            p_times, d_times = (actual["counter_deltas"].get(role, {}) for role in ("p", "d"))
            yield {
                "arm": arm, "source": str(path.relative_to(HERE)), "case": input_key,
                "scope": scope(arm) if valid else "FAILED_EXECUTION", "input_tokens": receipt["input_tokens"],
                "output_tokens": receipt["output_tokens"], "nominal_qps": receipt["nominal_req_s"],
                "realized_qps": stats.get("realized_offered_req_s"), "completed": completed,
                "offered": len(receipt["rows"]), "strict_output_matches_vs_reference": matching,
                "ttft_p50_ms": stats.get("ttft_ms", {}).get("p50") if valid else None,
                "ttft_p95_ms": stats.get("ttft_ms", {}).get("p95") if valid else None,
                "tpot_p95_ms": stats.get("tpot_ms", {}).get("p95") if valid else None,
                "positive_tbt_p99_ms": stats.get("positive_delivery_gap_ms", {}).get("p99") if valid else None,
                "decode_attainment": stats.get("decode_attainment"), "joint_output_tok_s": stats.get("joint_output_tok_s"),
                "p_http_mean_ms": actual["mean_host_envelopes"].get("p_http_envelope_ms") if valid else None,
                "d_first_http_mean_ms": actual["mean_host_envelopes"].get("d_http_to_first_envelope_ms") if valid else None,
                "p_engine_prefill_seconds_sum": p_times.get("request_prefill_time_seconds_sum"),
                "p_engine_prefill_count": p_times.get("request_prefill_time_seconds_count"),
                "p_engine_queue_seconds_sum": p_times.get("request_queue_time_seconds_sum"),
                "p_engine_queue_count": p_times.get("request_queue_time_seconds_count"),
                "d_nixl_bytes": d_times.get("nixl_bytes_transferred_sum"),
                "d_nixl_transfers": d_times.get("nixl_bytes_transferred_count"),
                "d_nixl_xfer_seconds_sum": d_times.get("nixl_xfer_time_seconds_sum"),
                "d_nixl_post_seconds_sum": d_times.get("nixl_post_time_seconds_sum"),
                "d_nixl_descriptors_sum": d_times.get("nixl_num_descriptors_sum"),
            }


def plot(rows, arms, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lengths = sorted({row["input_tokens"] for row in rows if row["arm"] in arms})
    fig, axes = plt.subplots(2, len(lengths), figsize=(8.8, 5.7), squeeze=False, layout="constrained")
    for column, length in enumerate(lengths):
        top, bottom = axes[0][column], axes[1][column]
        for arm in arms:
            measured = sorted((row for row in rows if row["arm"] == arm and row["input_tokens"] == length
                               and row["scope"] == "MEASURED_ONLINE_SCREEN"), key=lambda row: row["realized_qps"])
            if measured:
                arrival = [row["realized_qps"] for row in measured]
                top.plot(arrival, [row["ttft_p95_ms"] for row in measured], marker="o", label=arm)
                bottom.plot(arrival, [100 * row["decode_attainment"] for row in measured], marker="o", label=arm)
        top.set(title=f"{length:,} input tokens", ylabel="TTFT p95 (ms)")
        bottom.axhline(95, color="0.5", linestyle="--", linewidth=0.8)
        bottom.set(xlabel="Realized offered requests/s", ylabel="Decode SLO pass (%)", ylim=(0, 105))
        for axis in (top, bottom):
            axis.grid(alpha=0.23)
    axes[0][0].legend(frameon=False)
    fig.suptitle("Physical H100 PCP screen, one start per point\nFixed 16-token output; strict parity remains unresolved",
                 fontsize=11)
    fig.savefig(output.with_suffix(".png"), dpi=160)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="ARM=evidence-directory")
    parser.add_argument("--reference", required=True, help="One of the run labels")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--plot-arm", action="append", default=[])
    args = parser.parse_args()
    arms = {label: Path(directory).resolve() for label, directory in (arg.split("=", maxsplit=1) for arg in args.run)}
    reference = {}
    for path in arms[args.reference].glob("online*.json"):
        if re.fullmatch(r"online\d+\.json", path.name):
            raw = json.loads(path.read_text())
            reference[raw["manifest_sha256"]] = raw
    rows = list(unified_rows(arms, reference))
    with args.output.open("x", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        plot(rows, args.plot_arm or list(arms), args.plot)


if __name__ == "__main__":
    main()
