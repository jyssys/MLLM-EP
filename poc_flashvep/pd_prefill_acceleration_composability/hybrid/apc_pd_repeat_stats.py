"""Calculate paired start-level statistics for exactly three native PD APC pairs."""

import argparse
import csv
import json
from math import exp, log, sqrt
from pathlib import Path
from statistics import mean, stdev

from .apc_tail import timeline
from .compare import connector_deltas
from .compare_apc import matched_token_count


def logratio_ci(ratios):
    if len(ratios) != 3 or any(value is None or value <= 0 for value in ratios):
        return None
    logarithms = list(map(log, ratios))
    # Student t 97.5th percentile for 2 degrees of freedom.
    bound = 4.302652729696142 * stdev(logarithms) / sqrt(3)
    center = mean(logarithms)
    return dict(estimate=exp(center), ci95=[exp(center-bound), exp(center+bound)], independent_pairs=3)


def one_start(path, reference, partner):
    run = json.loads(path.read_text())
    launch = json.loads((path.parent / "launch.json").read_text())
    if [item["role"] for item in launch] != ["kv_producer", "kv_consumer"]:
        raise ValueError(f"Not a native physical PD launch: {path}")
    if run["manifest_sha256"] != reference["manifest_sha256"]:
        raise ValueError(f"Unmatched manifest: {path}")
    metrics = run["summary"]
    if metrics is None or metrics["failed"]:
        raise ValueError(f"Invalid launch or incomplete cohort: {path}")
    tail = timeline(run)
    transfers = connector_deltas(run)
    count = transfers.get("vllm:nixl_bytes_transferred_count", 0)
    return dict(path=str(path), start_pair=partner,
                p_server_pid=launch[0]["pid"], d_server_pid=launch[1]["pid"],
                p_gpu_uuid=launch[0]["uuid"], d_gpu_uuid=launch[1]["uuid"],
                completed=metrics["completed"], matched_to_agg_off=matched_token_count(reference,run),
                ttft_p95_ms=metrics["ttft_ms"]["p95"], tbt_p99_ms=metrics["positive_delivery_gap_ms"]["p99"],
                tpot_p95_ms=metrics["tpot_ms"]["p95"], max_gap_ms=metrics["positive_delivery_gap_ms"]["max"],
                absolute_decode_pass=metrics["decode_success"], joint_pass=metrics["joint_success"],
                joint_goodput_output_tok_s=metrics["joint_output_tok_s"],
                d_interarrival_p05_ms=tail["d_submission_interarrival_ms"]["p05"],
                emitter_to_first_p95_ms=metrics["emitter_to_first_ms"]["p95"], p_http_p95_ms=metrics["p_http_ms"]["p95"],
                nixl_mib_per_pull=transfers["vllm:nixl_bytes_transferred_sum"] / count / 2**20 if count else None,
                nixl_mean_transfer_ms=1e3 * transfers["vllm:nixl_xfer_time_seconds_sum"] / count if count else None,
                max_gap_overlapping_d_prefirst=(len(tail["largest_gaps"][0]["other_d_pre_first_overlaps"])
                                                if tail["largest_gaps"] else None))


def compare(track):
    control = json.loads((track / "agg032_off/apc16k_reuse.json").read_text())
    starts = []
    name = "apc16k_reuse.json"
    for pair in (1,2,3):
        for arm in ("off", "on"):
            parent = track / f"pd032_{arm}" if pair == 1 else track / f"independent_pd032/pair{pair}_{arm}"
            starts.append(dict(arm=arm, **one_start(parent / name, control, pair)))
    if len({row[key] for row in starts for key in ("p_server_pid", "d_server_pid")}) != 12:
        raise ValueError("Server starts reused a recorded server process")
    if len({(row["p_gpu_uuid"], row["d_gpu_uuid"]) for row in starts}) != 1:
        raise ValueError("GPU pair identity changed across starts")
    keys = ("ttft_p95_ms", "tbt_p99_ms", "tpot_p95_ms", "joint_goodput_output_tok_s", "d_interarrival_p05_ms",
            "emitter_to_first_p95_ms", "p_http_p95_ms", "nixl_mib_per_pull", "nixl_mean_transfer_ms")
    ratios = {key: [on[key]/off[key] if off[key] is not None and off[key] > 0 and on[key] is not None else None
                    for off, on in zip(starts[::2], starts[1::2], strict=True)] for key in keys}
    cis = {key:logratio_ci(ratio) for key,ratio in ratios.items()}
    exact = all(row["matched_to_agg_off"] == row["completed"] for row in starts)
    return dict(evidence="MEASURED_ONLINE_MATCHED_REPEATED_PREFIX", starts=starts, ratio_on_over_off=ratios,
                paired_log_t_interval=cis, repeated_prefix_exact=exact,
                absolute_decode_attainment_pass_per_start=[row["absolute_decode_pass"] / row["completed"] >= .95
                                                            for row in starts],
                decode_relative_5pct_pass=all(cis[key] is not None and cis[key]["ci95"][1] <= 1.05
                                             for key in ("tbt_p99_ms", "tpot_p95_ms")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Stem for JSON and CSV")
    args = parser.parse_args()
    summary = compare(args.track)
    with args.output.with_suffix(".json").open("x") as out:
        json.dump(summary, out, indent=2, allow_nan=False)
        out.write("\n")
    with args.output.with_suffix(".csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary["starts"][0]))
        writer.writeheader()
        writer.writerows(summary["starts"])


if __name__ == "__main__":
    main()
