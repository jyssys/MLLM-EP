"""Render figures from the reduced measurements and the recorded serving timelines."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NATIVE = "#236482"
HELP = "#a3501d"
EXPERT = "#477044"
CONTROL = "#695d8b"

plt.rcParams.update({
    "font.size": 10, "axes.spines.right": False, "axes.spines.top": False,
    "axes.labelcolor": "#22272b", "axes.titlesize": 12, "axes.grid": True, "grid.alpha": .19,
    "figure.facecolor": "white", "savefig.bbox": "tight", "savefig.dpi": 175,
})


def finish(fig, output, label):
    fig.savefig(output / (label + ".png"))
    plt.close(fig)


def prefill_figures(body, output):
    lengths = list(body)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    normalized = []
    for key in lengths:
        values = [r["gpu_ms"] for r in body[key]["per_request"]]
        med = float(np.median(values))
        normalized.append(np.array(values) / med * 100 - 100)
        axes[1].scatter([r["effective_experts"] for r in body[key]["per_request"]],
                        normalized[-1], s=16, alpha=.78, label=f"{int(key)//1024}K")
    axes[0].boxplot(normalized, tick_labels=[f"{int(length)//1024}K" for length in lengths])
    axes[0].set(xlabel="Prompt tokens", ylabel="Native prefill duration vs. length median (%)")
    axes[1].set(xlabel="Effective expert count (per-layer mean)",
                ylabel="Native prefill duration vs. length median (%)")
    axes[1].legend(frameon=False)
    fig.suptitle("Physical single-request forwards, three repeated runs per prompt")
    finish(fig, output, "01-prefill-cost-and-expert-geometry")


def locality_figures(body, output, predictions=None):
    keys = list(body)
    x = np.arange(len(keys))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.3), sharex=True, layout="constrained")
    for i, (arm, label, color) in enumerate((("high", "High overlap", EXPERT), ("random", "Random", CONTROL),
                                            ("low", "Low overlap", HELP))):
        pos = x + (i - 1) * .24
        union = [body[k]["physical"][arm]["observed_union"]["mean"] for k in keys]
        p50 = [body[k]["physical"][arm]["cuda_forward_ms"]["p50"] for k in keys]
        p95 = [body[k]["physical"][arm]["cuda_forward_ms"]["p95"] for k in keys]
        axes[0].bar(pos, union, .23, label=label, color=color)
        axes[1].bar(pos, p50, .23, yerr=[np.zeros(len(keys)), np.array(p95) - p50],
                    label=label, color=color, capsize=2)
    axes[0].legend(ncol=3, frameon=False)
    axes[0].set_ylabel("Observed expert union")
    axes[1].set(ylabel="Native GPU forward (ms)", title="Measured forward time · whisker tops show p95")
    axes[1].set_xticks(x, [f"{int(k.split('/')[0])//1024}K / B{k.split('/')[1]}" for k in keys])
    fig.suptitle("Matched prompts and KV length · grouping selected using future routes")
    finish(fig, output, "02-matched-decode-expert-locality")

    if predictions:
        fig, axis = plt.subplots(figsize=(8, 3.3), layout="constrained")
        bodies = [s["mean_union"] for s in predictions]
        sizes = (2, 4, 8)
        labels = ["full", "eldr_last_idf", "last", "future_pair_oracle"]
        legend = ["Whole prompt", "ELDR-style suffix IDF", "128-token suffix", "Future routing oracle"]
        for i, (tag, name) in enumerate(zip(labels, legend, strict=True)):
            gain = [100 * float(np.mean([1 - s[f"{size}/{tag}"] / s[f"{size}/fifo"] for s in bodies]))
                    for size in sizes]
            axis.bar(np.arange(len(sizes)) + (i - 1.5) * .18, gain, .16, label=name)
        axis.set_xticks(np.arange(len(sizes)), [f"B{size}" for size in sizes])
        axis.set(ylabel="Mean expert union reduction vs. FIFO (%)",
                 title="Held-out route replay with all selected requests ready")
        axis.legend(ncol=2, frameon=False, fontsize=9)
        finish(fig, output, "03-causal-expert-feature-ablation")


def idle_figures(cases, output):
    ordered = [label for label in ("native_16", "native_32", "native_64", "native_128", "native_256",
                                    "native_natural", "high_64", "high_128") if label in cases]
    if not ordered:
        return
    clean_labels = [label.replace("native_", "").replace("high_", "") + (" high" if label.startswith("high") else "")
                    for label in ordered]
    x = np.arange(len(ordered))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    axes[0].bar(x, [100 * cases[k]["http_d_request_free"]["fraction"] for k in ordered],
                color=NATIVE, label="D HTTP request-free")
    axes[0].bar(x, [100 * cases[k]["http_d_request_free_p_backlog_proxy"]["fraction"] for k in ordered],
                color=EXPERT, label="Also P backlog proxy")
    axes[0].set(ylabel="Arrival ROI fraction (%)", xlabel="Output tokens and load", ylim=(0, 100))
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].bar(x, [cases[k].get("scheduler", {}).get("multiple_request_step_pct", np.nan) for k in ordered],
                color=CONTROL)
    axes[1].set(ylabel="Observed D steps with multiple post-first-token rows (%)",
                xlabel="Output tokens and load")
    for axis in axes:
        axis.set_xticks(x, clean_labels, rotation=25, ha="right")
    fig.suptitle("Measured Native PD opportunity and Decode batching")
    finish(fig, output, "04-output-length-and-batching")

    clean = [k for k in ordered if not k.startswith("high")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    bands = [("p50", "Median", NATIVE), ("p95", "p95", HELP), ("max", "Maximum", CONTROL)]
    for p, label, color in bands:
        y = [cases[k]["http_d_request_free"]["length_ms"].get(p, 0) for k in clean]
        axes[0].plot([k.removeprefix("native_") for k in clean], y, ".-", label=label, color=color)
    axes[0].set(xlabel="Output tokens", ylabel="D request-free window (ms)")
    axes[0].legend(frameon=False)
    for k in ("native_16", "native_64", "native_128", "native_256"):
        if k in cases:
            counts = cases[k]["http_d_request_free_p_backlog_proxy"]["accepts_quantum_once"]
            axes[1].plot([int(key) for key in counts], list(counts.values()), ".-", label=k.removeprefix("native_"))
    axes[1].set(xlabel="Hypothetical Prefill quantum (ms)", ylabel="Qualifying HTTP windows with P backlog proxy")
    axes[1].legend(frameon=False, title="Output tokens")
    fig.suptitle("Request-free intervals and observed opportunity ceiling")
    finish(fig, output, "05-idle-windows-and-quantum-fit")


def causal_grouping_figure(cases, output):
    if not cases:
        return
    fig, axis = plt.subplots(figsize=(7.3, 3.3), layout="constrained")
    groups = list(cases)
    ticks = np.arange(len(groups))
    for index, (field, label, color) in enumerate((
        ("last_vs_fifo_pct", "vs FIFO", NATIVE), ("last_vs_eldr_pct", "vs ELDR-style", EXPERT),
    )):
        observations = [np.array([row[field] for row in case["paired_group_medians_ms"]])
                        for case in cases.values()]
        midpoint = np.array([np.median(values) for values in observations])
        limits = [midpoint - np.array([values.min() for values in observations]),
                  np.array([values.max() for values in observations]) - midpoint]
        axis.errorbar(ticks + (index - .5) * .15, midpoint, yerr=limits, fmt="o",
                      capsize=4, color=color, label=label)
    axis.axhline(0, color="#9b9b9b", linewidth=1)
    axis.set_xticks(ticks, [f"B{key}" for key in groups])
    axis.set(ylabel="Last-prompt Expert policy · GPU forward change (%)",
             title="Held-out groups · physical median and range of three repeats")
    axis.legend(frameon=False)
    finish(fig, output, "12-causal-grouping-physical-gain")


def timeline(root, output):
    clean = root / "online-clean/online"
    arms = [("native_16", "NativeStrong"), ("fifo_16", "Protected FIFO")]
    if not all((clean / name / "run.json").is_file() for name, _ in arms):
        return
    fig, axes = plt.subplots(2, 1, figsize=(11, 3.7), sharex=True, layout="constrained")
    for ax, (arm, label) in zip(axes, arms, strict=True):
        rows = [json.loads(line) for line in (clean / arm / "requests.jsonl").read_text().splitlines()]
        first = min(row["arrival"] for row in rows)
        for row in rows:
            if row["status"] != "OK":
                continue
            if row.get("p_finish"):
                left = row.get("dispatch_at", row["start"]) - first
                ax.broken_barh([(left, row["p_finish"] - first - left)], (19, 6), facecolor=NATIVE, alpha=.26)
            left = row["d_submit"] - first
            helper = row["execution"] == "D_local_prefill"
            right = row.get("d_stream_finish", row["finish"]) - first
            ax.broken_barh([(left, right - left)], (6, 6), facecolor=HELP if helper else EXPERT, alpha=.8)
        ax.set(yticks=[9, 22], yticklabels=["D HTTP", "P outstanding"], title=label, xlim=(0, 11), ylim=(2, 29))
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Seconds from first scheduled arrival · orange marks D-local requests")
    finish(fig, output, "06-native-and-fifo-serving-timeline")


def pareto(cases, output):
    for length in (16, 64, 128):
        records = [(k, cases[k]) for k in
                   (f"native_{length}", f"fifo_{length}", f"credit_{length}",
                    f"fifo_{length}_cap2", f"fifo_{length}_cap4") if k in cases]
        if len(records) < 2:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        labels = ["Native" if label.startswith("native_") else "Cap1 only" if label.startswith("credit_")
                  else f"FIFO / cap{label[-1]}" if "_cap" in label else "FIFO / cap1"
                  for label, _ in records]
        for axis, field, percentile, name in zip(axes, ("tpot_ms", "tbt_ms"), ("p95", "p99"),
                                                 ("TPOT p95", "TBT p99"), strict=True):
            threshold = records[0][1][field][percentile] * 1.05
            axis.axhline(threshold, lw=1, color="#999999", ls="--")
            for i, ((label, row), point) in enumerate(zip(records, labels, strict=True)):
                x = row["ttft_ms"]["p95"] / 1000
                y = row[field][percentile]
                axis.scatter(x, y, color=(NATIVE if i == 0 else CONTROL if label.startswith("credit_") else HELP),
                             marker=("o", "s", "v", "^", "D")[i], label=point)
            axis.set(xlabel="TTFT p95 (s)", ylabel=f"{name} (ms)")
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Actual 16K / Fixed{length} N64 at offered 2.314 req/s")
        finish(fig, output, f"07-online-pareto-output{length}")


def useful_work(cases, output):
    labels = [length for length in (16, 32, 64, 128, 256, "natural") if f"fifo_{length}" in cases]
    if not labels:
        return
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    axes[0].bar(x, [cases[f"fifo_{k}"]["local_input_tokens"] / 1000 for k in labels], color=HELP)
    axes[0].set(ylabel="D-local completed Prefill (K tokens)")
    axes[1].bar(x, [cases[f"fifo_{k}"]["native_p_to_d_submit_ms"]["p95"] for k in labels], color=CONTROL)
    axes[1].set(ylabel="Native P-complete → D-submit p95 (ms)")
    for ax in axes:
        ax.set_xticks(x, [str(label) for label in labels])
        ax.set_xlabel("Output tokens")
    fig.suptitle("Measured assistance and native handoff delay")
    finish(fig, output, "08-useful-work-and-handoff")


def kernel_timeline(cupti, output):
    if not cupti or not (idle := cupti.get("idle")):
        return
    points = idle["joint_bins"]
    fig, axis = plt.subplots(figsize=(10, 3.4), layout="constrained")
    timestamps = [row["t_s"] for row in points]
    for label, color in (("P kernel", NATIVE), ("D kernel", HELP),
                         ("D proxy-free kernel idle", EXPERT)):
        if label in points[0]:
            axis.plot(timestamps, [row[label] * 100 for row in points], label=label, lw=1.1, color=color)
    title = f"CUPTI · {cupti['evidence']} · Fixed{cupti['outputs'][0]} N{cupti['count']} Native PD"
    axis.set(xlabel="Seconds from central ROI start", ylabel="Kernel activity or idle (%)", ylim=(-1, 101), title=title)
    axis.legend(ncol=3, frameon=False)
    finish(fig, output, "10-kernel-and-request-free-trace")


def aggregate_controls(runs, output):
    clean = runs.get("online-clean", {})
    if "native_16" not in clean:
        return
    measured = [("Native PD", clean["native_16"]), ("PD + FIFO", clean["fifo_16"])]
    for name in ("dp2", "ep2", "tp2"):
        cases = runs.get(f"control-{name}", {})
        if "near16" in cases:
            measured.append((name.upper() if name != "ep2" else "DP2/EP2", cases["near16"]))
    if len(measured) == 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    for ax, metric, statistic in zip(axes, ("tpot_ms", "tbt_ms"), ("p95", "p99"), strict=True):
        for i, (name, case) in enumerate(measured):
            ax.scatter(case["ttft_ms"]["p95"] / 1000, case[metric][statistic],
                       label=name, marker=("o", "s", "^", "D", "v")[i],
                       color=(NATIVE, EXPERT, HELP, CONTROL, "#785b3d")[i])
        ax.set(xlabel="TTFT p95 (s)", ylabel=f"{'TPOT' if metric == 'tpot_ms' else 'TBT'} {statistic} (ms)")
        ax.set_yscale("log")
    axes[-1].legend(frameon=False, fontsize=9)
    fig.suptitle("Two H200 GPUs · same 16K / Fixed16 N64 trace at offered 2.314 req/s")
    finish(fig, output, "11-aggregate-practical-pareto")


def verdict(verdicts, output):
    if not verdicts:
        return
    fig, ax = plt.subplots(figsize=(10, 2.2), layout="constrained")
    ax.axis("off")
    table = ax.table(cellText=[[entry["direction"], entry["evidence"], entry["verdict"]] for entry in verdicts],
                     colLabels=["Direction", "Strongest evidence", "Verdict"], colLoc="left",
                     cellLoc="left", loc="center", colWidths=[.28, .29, .43])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.7)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d8dce0")
        cell.set_facecolor("#e8edf0" if not row else "#f8f9fa" if row % 2 else "white")
    finish(fig, output, "09-candidate-verdicts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--verdicts", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    body = json.loads(args.data.read_text())
    if "prefill" in body:
        prefill_figures(body["prefill"], args.output)
    if "matched_decode" in body:
        predictions = json.loads(args.predictions.read_text()) if args.predictions else None
        locality_figures(body["matched_decode"], args.output, predictions)
    causal_grouping_figure(body.get("causal_gpu_grouping", {}), args.output)
    traces = body["online"].get("online-ready", {})
    idle_figures(traces, args.output)
    controls = body["online"].get("online-clean", {})
    pareto(controls, args.output)
    useful_work(controls, args.output)
    timeline(args.raw, args.output)
    captures = sorted(body.get("cupti", {}).values(), key=lambda row: row["evidence"] == "TRACE_ANALYSIS", reverse=True)
    if capture := next((row for row in captures if row.get("idle")), None):
        kernel_timeline(capture, args.output)
    aggregate_controls(body["online"], args.output)
    if args.verdicts:
        verdict(json.loads(args.verdicts.read_text()), args.output)


if __name__ == "__main__":
    main()
