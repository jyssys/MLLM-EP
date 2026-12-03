"""Render the measured dense screening figures from dense_attribution.json."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ARMS = ("A0", "A1", "P0", "P1")
COLOR = {"A0": "#65758b", "A1": "#2063a8", "P0": "#ad733b", "P1": "#c84030",
         "PX0": "#79589c", "PX1": "#645633", "Pcache": "#118966", "Dcache": "#687919",
         "PB0": "#11798b", "PB1": "#658550"}
LABEL = {"A0": "Agg / APC off", "A1": "Agg / APC on", "P0": "PD / APC off", "P1": "PD / APC on"}


def save(figure, output, name):
    figure.savefig(output / f"{name}.png", dpi=140, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def good_rows(values):
    return [r for r in values if r.get("failed") == 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", default="screen2")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    raw = json.loads(args.analysis.read_text())
    warm = [r for r in good_rows(raw["rows"]) if r["start"] == args.start
            and r["workload"].startswith("warm_16k16_q") and r["arm"] in ARMS]
    if warm:
        figure, axes = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
        for arm in ARMS:
            rows = sorted((r for r in warm if r["arm"] == arm), key=lambda r: r["realized_offered_req_s"])
            if not rows:
                continue
            offered = [r["realized_offered_req_s"] for r in rows]
            style = dict(color=COLOR[arm], marker="o", label=LABEL[arm])
            axes[0].plot(offered, [r["ttft_ms_p95"] / 1e3 for r in rows], **style)
            axes[1].plot(offered, [r["joint_goodput_req_s"] for r in rows], **style)
            axes[2].scatter([r["tpot_ms_p95"] for r in rows],
                            [r["positive_delivery_gap_ms_p99"] for r in rows], color=COLOR[arm], s=40)
        axes[0].set(ylabel="TTFT p95 (s)", xlabel="Realized offered rate (req/s)")
        axes[1].set(ylabel="Joint goodput (req/s)", xlabel="Realized offered rate (req/s)")
        axes[2].set(ylabel="Positive delivery gap p99 (ms)", xlabel="TPOT p95 (ms)")
        axes[0].legend(frameon=False, fontsize=8)
        figure.suptitle("Qwen3-8B, 16K / 16, shared prefix; online screening by load")
        save(figure, args.output, "dense_apc_load_pareto")

    phase = [r for r in good_rows(raw["rows"]) if r["workload"] == "warm_16k16_q3"
             and r["arm"] in COLOR and (r["start"] == args.start or r["arm"] not in ARMS)]
    if phase:
        arms = sorted(phase, key=lambda r: (r["start"], r["arm"]))
        names = [f'{r["arm"]}\n{r["start"]}' for r in arms]
        x = list(range(len(arms)))
        figure, axes = plt.subplots(1, 2, figsize=(max(10, len(x) * 1.45), 4), layout="constrained")
        layers = (("dispatch", "Scheduled → send"), ("route_to_agg", "Route to Agg"),
                  ("route_to_p", "Route to P"), ("p_http", "P HTTP (host)"),
                  ("route_to_d", "Route to D"), ("emitter_to_first", "Emitter HTTP → first"))
        bottom = [0.0] * len(arms)
        for key, title in layers:
            y = [r.get(f"stage_{key}_mean_ms", 0) for r in arms]
            if any(y):
                axes[0].bar(x, y, bottom=bottom, label=title)
            bottom = [a + b for a, b in zip(bottom, y)]
        xs = [i for i, r in enumerate(arms) if r.get("d_nixl_xfer_time_mean_ms") is not None]
        axes[1].bar(xs, [arms[i]["d_nixl_xfer_time_mean_ms"] for i in xs],
                    color=[COLOR[arms[i]["arm"]] for i in xs])
        axes[0].set_ylabel("Mean request TTFT boundaries (ms)")
        axes[1].set_ylabel("Mean NIXL telemetry (ms / recorded transfer)")
        axes[0].legend(frameon=False, fontsize=8)
        for axis in axes:
            axis.set_xticks(x, names, fontsize=8)
        figure.suptitle("16K / 16 repeated-prefix screen; host timing is not GPU kernel time")
        save(figure, args.output, "dense_host_connector_boundaries")

    factorial = [r for r in raw["factorial"] if r["workload"] == "warm_16k16_q3"
                 or r["feature"] == "flash_attention"]
    if factorial:
        figure, axis = plt.subplots(figsize=(max(6, len(factorial) * 1.4), 3.6), layout="constrained")
        for index, row in enumerate(factorial):
            hatch = "" if row["all_exact_tokens"] else "///"
            axis.bar(index - .17, row["g_agg"], .32, color="#2063a8", hatch=hatch,
                     label="Agg" if index == 0 else None)
            axis.bar(index + .17, row["g_pd"], .32, color="#c84030", hatch=hatch,
                     label="PD" if index == 0 else None)
        axis.set_xticks(range(len(factorial)), [
            f'{r["feature"]}\n{r["start"]}\n{r["workload"]}' for r in factorial
        ], fontsize=7)
        axis.set_ylabel("TTFT p95 gain vs same architecture")
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.axhline(0, color="#424242", linewidth=.7)
        axis.legend(frameon=False)
        axis.set_title("Measured screening points; hatching denotes incomplete token parity")
        save(figure, args.output, "dense_factorial_interaction")

    packed = [r for r in good_rows(raw["rows"]) if r["start"] in ("native032_layout", "native032_block128")
              and r["workload"] == "warm_16k16_q3" and r["arm"] in ("P0", "P1", "PB0", "PB1")]
    if packed:
        figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
        fields = (("d_nixl_num_descriptors_mean", "NIXL descriptors per pull", 1),
                  ("d_nixl_post_time_mean_ms", "NIXL post time (ms)", 1),
                  ("d_nvlink_rx_kib_incl_warmup", "D NVLink RX incl. warm-up (GiB)", 2**20))
        for axis, (key, label, scale) in zip(axes, fields, strict=True):
            points = [r for r in packed if r.get(key) is not None]
            axis.bar([f'{r["arm"]}\nB{128 if r["start"] == "native032_block128" else 16}' for r in points],
                     [r[key] / scale for r in points],
                     color=[COLOR[r["arm"]] for r in points])
            axis.set_ylabel(label)
        figure.suptitle("Physical link counts and connector telemetry — vLLM 0.32, N32")
        save(figure, args.output, "dense_native_layout_transport")


if __name__ == "__main__":
    main()
