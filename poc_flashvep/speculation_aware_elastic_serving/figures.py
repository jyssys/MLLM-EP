"""Render figures only for recorded experiments and fitted comparisons."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .analyze import clean, read


COLORS = {"dp": "#168578", "pd": "#9e5928", "hybrid": "#6862a3"}
METHODS = {"eagle3": "EAGLE3", "dflash": "DFlash", "ar": "AR"}
ARCH = {"dp": "Agg", "pd": "Packed PD", "hybrid": "Static hybrid"}


def save(fig, out, name, title, contract, bottom=.07):
    fig.suptitle(title, weight="bold", fontsize=14)
    fig.text(.5, .018, contract, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, bottom, 1, .93))
    fig.savefig(out / (name + ".png"), dpi=175, bbox_inches="tight")
    plt.close(fig)


def paired_crossover(data, out):
    online = clean(data["online"])
    main = [r for r in online if r["series"] == "primary" and r["name"] == "long" and r["decoder"] == "eagle3"]
    if len(main) < 4:
        return
    fields = [("ttft_ms", "p95", "TTFT p95 (s)", 1000), ("e2e_ms", "p95", "E2E p95 (s)", 1000),
              ("tpot_ms", "p95", "TPOT p95 (ms)", 1), ("positive_gap_ms", "p99", "Positive delivery-gap p99 (ms)", 1)]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.1), sharex=True)
    for ax, (field, q, ylabel, scale) in zip(axes.flat, fields):
        for mode in ("dp", "pd"):
            arms = sorted((r for r in main if r["mode"] == mode), key=lambda r: r["width"])
            x = [r["accepted_plus_seed_per_round"] for r in arms]
            y = [r[field][q] / scale for r in arms]
            ax.plot(x, y, "o-", color=COLORS[mode], label=ARCH[mode])
            for a, b, r in zip(x, y, arms):
                ax.annotate(f"K{r['width']}", (a, b), xytext=(5, 4), textcoords="offset points", fontsize=7)
        ax.set(ylabel=ylabel)
        ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel("Native accepted tokens + target token per verify")
    axes[0][0].legend(frameon=False)
    save(fig, out, "01_same_workload_crossover", "Same-checkpoint speculation changes architecture costs",
         "Qwen3-8B BF16 · H200 × 2 · 16K input / 128 output · N128 · 1.85 req/s · MEASURED_ONLINE")

    all_pairs = [r for r in data["paired"] if r["series"] == "primary" and r["method"] == "eagle3" and "primary-tuned" not in r["pd"]]
    if all_pairs:
        groups = sorted({r["case"] for r in all_pairs})
        fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 3.9), squeeze=False, sharey=True)
        for ax, case in zip(axes.flat, groups):
            pairs = sorted((r for r in all_pairs if r["case"] == case), key=lambda r: r["width"])
            for r in pairs:
                delta = r["delta_dp_minus_pd_ms"]["e2e_ms"] / 1000
                limits = r["e2e_p95_delta_ci95_ms"]
                if limits:
                    ax.vlines(r["width"], *(v / 1000 for v in limits), color="#507b91", lw=2)
                ax.scatter(r["width"], delta, facecolor="#507b91" if len(r["valid_architectures"]) == 2 else "white",
                           edgecolor="#507b91", zorder=3)
            ax.axhline(0, color="#737679", lw=1)
            ax.set(xticks=[r["width"] for r in pairs], title=case, xlabel="EAGLE3 proposal width")
        axes[0][0].set_ylabel("Agg minus PD E2E p95 (s)")
        save(fig, out, "02_architecture_rank", "Paired architecture advantage by requested proposal width",
             "Qwen3-8B BF16 · H200 × 2 · 16K/64–128 at 1.85, 4K/256 at 5.912 req/s · N128 · Filled = both pass decode SLO · MEASURED_ONLINE")


def prefill_geometry(data, out):
    records = [r for r in data["observers"] if r["mode"] == "dp" and r["case"] == "long"]
    if not records:
        return
    records.sort(key=lambda r: (r["decoder"] != "ar", r["decoder"] != "eagle3", r["width"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, r in enumerate(records):
        large = r["large_pure_share"]
        pure = r["pure_prefill_share"]
        hatch = None if r["evidence"] == "TRACE_ANALYSIS" else "///"
        for level, height, color in ((0, large, "#198e79"), (large, pure - large, "#7abeaf"), (pure, 1 - pure, "#edb67f")):
            axes[0].bar(i, 100 * height, bottom=100 * level, color=color, edgecolor="white", hatch=hatch)
        for role, info in r["roles"].items():
            if (value := info["pure_spells_ms"]["p95"]) is not None:
                axes[1].scatter(i, value, c="white" if hatch else "#198e79", edgecolors="#198e79")
    labels = [f"{METHODS[r['decoder']]} K{r['width']}\n{100*max(r['guards'].values()):.1f}% shift" for r in records]
    for ax, ylabel in zip(axes, ("Share of retired prompt rows (%)", "Pure prefill span p95 (ms), per worker")):
        ax.set(xticks=range(len(records)), xticklabels=labels, ylabel=ylabel)
        ax.tick_params(axis="x", rotation=18, labelsize=8)
    axes[0].legend(handles=[Patch(color=color, label=label) for color, label in
                           (("#198e79", "Large pure"), ("#7abeaf", "Small pure"), ("#edb67f", "Mixed"))],
                   fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3)
    save(fig, out, "03_pure_prefill", "Retired prompt rows and uninterrupted prefill spans",
         "Qwen3-8B · DP2 H200 · 16K/128 at 1.85 req/s · Large pure / small pure / mixed · Hatched or hollow = DIAGNOSTIC")


def middle_confirmation(data, out):
    pairs = [r for r in data["paired"] if r["method"] == "eagle3" and r["qps"] == 3.70
             and r["case"] in {"middle", "middle-heldout"}
             and (r["series"] == "secondary" or r["series"].startswith("mid-r"))]
    if not pairs:
        return
    groups = defaultdict(list)
    for r in pairs:
        tuned = " P K1" if "-tuned-" in r["pd"] else ""
        label = ("Pilot" if r["series"] == "secondary" else r["series"]) + tuned
        groups[(r["case"], label)].append(r)
    fig, ax = plt.subplots(figsize=(max(8, len(groups) * 1.1), 4.4))
    colors = {1: "#168578", 3: "#9865a1", 5: "#b47541"}
    for i, records in enumerate(groups.values()):
        for r in records:
            width = r["width"]
            pos = i + (width - 3) * .095
            score = r["delta_dp_minus_pd_ms"]["e2e_ms"]
            if limits := r["e2e_p95_delta_ci95_ms"]:
                ax.vlines(pos, *limits, color=colors[width], lw=1.55)
            ax.scatter(pos, score, color=colors[width], zorder=3)
    ax.axhline(0, color="gray", lw=.8)
    tick_labels = [f"{label}\nN{records[0]['n']}" + (" held-out" if case.endswith("heldout") else "")
                   for (case, label), records in groups.items()]
    ax.set(xticks=range(len(groups)), xticklabels=tick_labels,
           ylabel="Agg minus packed PD E2E p95 (ms)")
    ax.tick_params(axis="x", labelsize=8, rotation=20)
    ax.legend(handles=[Patch(color=color, label=f"Width {k}") for k, color in colors.items()],
              frameon=False, fontsize=8)
    save(fig, out, "02b_middle_context_confirmation", "Architecture ranking near the 8K boundary",
         "Qwen3-8B BF16 · H200 × 2 · 8K/128 · 3.70 req/s · Paired arrival-block intervals · MEASURED_ONLINE")


def loaded_crossover(data, out):
    pairs = [r for r in data["paired"] if r["evidence"] == "MEASURED_ONLINE" and "-tuned-" not in r["pd"]
             and (r["series"] in {"mid-pressure", "pressure-r2"}
                  or (r["series"] == "pressure-fixedc256" and r["pd"].startswith("pressure-r2-dense-pd-")))]
    if not pairs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1), sharey=True)
    colors = {"mid-pressure": "#168578", "pressure-r2": "#9865a1", "pressure-fixedc256": "#9e5928"}
    for ax, qps in zip(axes, (4.10, 4.30)):
        for series, dx in (("mid-pressure", -.075), ("pressure-r2", 0), ("pressure-fixedc256", .075)):
            rows = sorted((r for r in pairs if r["series"] == series and r["qps"] == qps), key=lambda r: r["width"])
            positions = [r["width"] + dx for r in rows]
            values = [r["delta_dp_minus_pd_ms"]["e2e_ms"] / 1000 for r in rows]
            ax.plot(positions, values, color=colors[series], lw=1.2)
            for x, y, r in zip(positions, values, rows):
                if interval := r["e2e_p95_delta_ci95_ms"]:
                    ax.vlines(x, *(v / 1000 for v in interval), color=colors[series], lw=1.5)
                ax.scatter(x, y, facecolor=colors[series] if len(r["valid_architectures"]) == 2 else "white",
                           edgecolor=colors[series], zorder=3)
        ax.axhline(0, color="#6c7278", lw=.8)
        ax.set(title=f"{qps:.2f} req/s", xticks=[1, 3], xlabel="EAGLE3 proposal width")
    axes[0].set_ylabel("Agg minus packed PD E2E p95 (s)")
    axes[1].legend(handles=[Patch(color=colors[k], label=label) for k, label in
                           (("mid-pressure", "Phase-aware original"), ("pressure-r2", "Phase-aware restart"),
                            ("pressure-fixedc256", "Fixed C256 vs restart PD"))
                           if any(r["series"] == k for r in pairs)], frameon=False, fontsize=8)
    save(fig, out, "02c_loaded_context_crossover", "The loaded crossover depends on the aggregate chunk policy",
         "Qwen3-8B BF16 · H200 × 2 · 8K/128 · N128 · Hollow = at least one misses decode gate · MEASURED_ONLINE")


def capacity(data, out):
    prefill = [r for r in data["online"] if r["mode"] == "prefill" and r["series"] == "capacity" and r["name"] == "long" and r["finished"]]
    decode = [r for r in data["decode_bursts"] if r["case"].startswith("long-") and r["evidence"] == "MEASURED_PHYSICAL"]
    if not prefill or not decode:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    labels = [f"{METHODS[r['decoder']]} K{r['width']}" for r in prefill]
    axes[0].bar(labels, [r["request_throughput"] for r in prefill], color="#8cb5bf")
    axes[0].tick_params(axis="x", rotation=28)
    axes[0].set(ylabel="P-only requests/s at saturated offer")
    groups = defaultdict(list)
    for r in decode:
        if r["epoch"].startswith("capacity-"):
            groups[r["epoch"].split("-pd-")[1]].append(r)
    for epoch, values in sorted(groups.items()):
        values.sort(key=lambda r: r["n"])
        axes[1].plot([r["n"] for r in values], [r["tps"] for r in values], "o-", label=epoch)
    axes[1].set(xlabel="Real remote-KV requests in decode burst", ylabel="Output tokens/s, includes first handoff")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, out, "04_stage_capacity", "Independent prefill supply and decode service",
         "Qwen3-8B BF16 · H200 · 16K context · P-only offered at 10 req/s · D uses actual prefiller KV · MEASURED_PHYSICAL")


def prediction(data, out):
    methods = data["comparison"]
    if not methods:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    labels = {"queue": "Queue", "workload": "Workload", "ar": "AR cost", "sd": "SD cost",
              "yield_calibrated": "SD + yield", "specific": "SD-specific", "recent": "Recent"}
    for ax, names, label in zip(axes, (("ttft_ms", "e2e_ms"), ("tpot_ms", "stall_ms")),
                               ("TTFT and E2E prediction MAE (ms)", "TPOT and stall prediction MAE (ms)")):
        for index, name in enumerate(names):
            ax.bar(np.arange(len(methods)) + index * .35, [m["mae"][name] for m in methods.values()], .35, label=name)
        ax.set(xticks=np.arange(len(methods)) + .175, xticklabels=[labels[k] for k in methods], ylabel=label)
        ax.tick_params(axis="x", labelsize=8, rotation=20)
        ax.legend(frameon=False)
    contract = "Qwen3-8B BF16 · H200 × 2 · Independent stage profiles, held-out static continuations · TRACE_ANALYSIS"
    save(fig, out, "05_cost_model_error", "Calibrated cost prediction on unseen conditions", contract)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    ticks = [labels[k] for k in methods]
    x = np.arange(len(ticks))
    axes[0].bar(x - .17, [r["accuracy"] * 100 for r in methods.values()], .34, color="#168578", label="Joint SLO first")
    axes[0].bar(x + .17, [r["latency_accuracy"] * 100 for r in methods.values()], .34, color="#6862a3", label="E2E first")
    axes[0].set(xticks=x, xticklabels=ticks, ylabel="Architecture decision accuracy (%)", ylim=(0, 109))
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].bar(ticks, [r["e2e_regret_ms"] for r in methods.values()], color="#b77c50")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8, rotation=20)
    axes[1].axhline(0, color="gray", lw=.7)
    axes[1].set(ylabel="Mean E2E p95 difference vs SLO-ranked choice (ms)")
    save(fig, out, "06_decision_regret", "Decision error relative to paired measured choices", contract)


def switching(data, out):
    trials = [r for r in data["switches"] if "-eagle3-" in r["epoch"]]
    if not trials:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    observed = [(r, "Resident" if r["resident"] else "Restart") for r in trials]
    for ax, name in zip(axes, ("Resident", "Restart")):
        subset = sorted((r for r, kind in observed if kind == name), key=lambda r: r["index"])
        if not subset:
            ax.axis("off")
            continue
        bottom = np.zeros(len(subset))
        for field, label, color in (("drain_s", "Drain", "#8db6b8"), ("cleanup_s", "Cleanup or route", "#9865a1"),
                                    ("startup_s", "Health ready", "#cc8750"), ("layout_s", "Layout receipt", "#527990")):
            values = [r[field] for r in subset]
            ax.bar(range(len(subset)), values, bottom=bottom, color=color, label=label)
            bottom += values
        ax.scatter(range(len(subset)), [r["queued_ttft_ms"] / 1000 for r in subset], color="black", s=21, label="Client first token")
        labels = ["Agg→PD" if r["direction"] == "dp-to-pd" else "PD→Agg" for r in subset]
        ax.set(xticks=range(len(subset)), xticklabels=labels, title=name, ylabel="Seconds since admission closed")
        ax.tick_params(axis="x", labelsize=7, rotation=24)
        ax.legend(frameon=False, fontsize=7)
    save(fig, out, "07_switching_cost", "Drained route change and process restart costs",
         "Qwen3-8B EAGLE3 K3 · H200 × 2 · Two submitted 16K/128 requests · Fixed phase probe · MEASURED_PHYSICAL")

    fig, ax = plt.subplots(figsize=(8, 4.3))
    intervals = np.array([1, 5, 10, 30, 60, 120])
    for label, resident, color in (("Resident", True, "#168578"), ("Restart", False, "#9e5928")):
        delays = [r["admission_delay_s"] for r in trials if r["resident"] == resident]
        if delays:
            ax.plot(intervals, 100 * np.minimum(1, median(delays) / intervals), "o-", label=label, color=color)
    ax.set(xscale="log", xticks=intervals, xticklabels=intervals, xlabel="Period between changes (s)",
           ylabel="Share of period with admissions closed (%)", ylim=(0, 105))
    ax.legend(frameon=False)
    ax.grid(alpha=.18)
    save(fig, out, "08_break_even_cost", "Admission time consumed if the measured switch is repeated",
         "Qwen3-8B EAGLE3 K3 · H200 × 2 · Projection from measured drain, ignoring queue recovery · TRACE_ANALYSIS")

    resident = [r for r in trials if r["resident"]]
    if resident:
        fig, ax = plt.subplots(figsize=(9.4, 4.8))
        for i, r in enumerate(sorted(resident, key=lambda r: r["index"])):
            drain = r["drain_s"]
            ready = r["admission_delay_s"]
            ttft = r["queued_ttft_ms"] / 1000
            ax.barh(i, drain, color="#9cbfbe", height=.5)
            ax.barh(i, max(0, ttft - ready), left=ready, color=COLORS[r["direction"].split("-to-")[1]], height=.5)
            ax.scatter(ttft, i, color="black", s=18, zorder=3)
        ax.set(xlabel="Seconds since admission closed", yticks=range(len(resident)),
               yticklabels=["Agg → PD" if v["direction"] == "dp-to-pd" else "PD → Agg" for v in sorted(resident, key=lambda r: r["index"])])
        ax.legend(handles=[Patch(color="#9cbfbe", label="Drain"), Patch(color=COLORS["dp"], label="Agg to first token"),
                           Patch(color=COLORS["pd"], label="PD to first token")], frameon=False, fontsize=8)
        save(fig, out, "11_resident_switch_timeline", "Forced route changes on the same engine PIDs",
             "Qwen3-8B BF16 · H200 × 2 · EAGLE3 K3 · Two active 16K/128 requests · MEASURED_PHYSICAL")


def workload_and_speculation(data, out):
    pairs = [r for r in data["paired"] if r["series"] == "domains" and r["qps"] == 1.85]
    if not pairs:
        return
    pairs += [r for r in data["paired"] if r["series"] == "primary" and r["method"] == "eagle3"
              and r["width"] == 3 and r["case"] in {"long", "short"} and "primary-tuned" not in r["pd"]]
    fig, ax = plt.subplots(figsize=(10, 4.3))
    for i, r in enumerate(pairs):
        delta = r["delta_dp_minus_pd_ms"]["e2e_ms"] / 1000
        support = r["e2e_p95_delta_ci95_ms"]
        color = "#7464a7" if r["series"] == "domains" else "#228c77"
        if support:
            ax.vlines(i, *(v / 1000 for v in support), color=color, lw=1.7)
        ax.scatter(i, delta, color=color)
    ax.set(xticks=range(len(pairs)), xticklabels=[f"{METHODS[r['method']]}\n{r['case']} · {r['qps']} req/s" for r in pairs],
           ylabel="Agg minus PD E2E p95 (s)")
    ax.axhline(0, color="gray", lw=.7)
    save(fig, out, "09_speculation_vs_workload", "Natural yield groups at fixed shape and different workload shapes",
         "Qwen3-8B BF16 · H200 × 2 · Purple = equal-domain 16K/128 groups · Green = different workload · MEASURED_ONLINE")


def scale(data, out):
    trials = [r for r in clean(data["online"]) if r["name"] == "long4" and r["gpus"] == 4]
    if not trials:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.4))
    layouts = {"DP4": "#168578", "1P3D": "#414a93", "2P2D": "#b87832", "3P1D": "#aa4d52", "Static hybrid": "#8a659f"}
    markers = {0: "o", 1: "s", 3: "D", 5: "p", 15: "^"}
    placement = {"scale": "DP4", "scale-p1d3": "1P3D", "scale-p2d2": "2P2D", "scale-p3d1": "3P1D", "hybrid": "Static hybrid"}
    used = set()
    for r in trials:
        label = placement[r["series"]]
        used.add(label)
        color = layouts[label]
        for ax, right in zip(axes, (r["positive_gap_ms"]["p99"], r["goodput"])):
            ax.scatter(r["e2e_ms"]["p95"] / 1000, right, marker=markers[r["width"]],
                       facecolor=color if r["decode_fraction"] >= .95 else "white", edgecolor=color)
    for ax, ylabel in zip(axes, ("Positive delivery-gap p99 (ms)", "Joint goodput (req/s)")):
        ax.set(xlabel="E2E p95 (s)", ylabel=ylabel, xscale="log")
        ax.grid(alpha=.2)
    axes[0].legend(handles=[Patch(color=color, label=label) for label, color in layouts.items() if label in used],
                   frameon=False, fontsize=7, ncols=2)
    method_labels = {0: "AR", 1: "EAGLE3 K1", 3: "EAGLE3 K3", 5: "EAGLE3 K5", 15: "DFlash K15"}
    widths = {r["width"] for r in trials}
    axes[1].legend(handles=[Line2D([], [], color="#57585b", marker=marker, linestyle="none", label=method_labels[k])
                            for k, marker in markers.items() if k in widths], frameon=False, fontsize=7, ncols=2)
    save(fig, out, "10_four_gpu_controls", "Resource-matched static aggregation, PD and hybrid controls",
         "Qwen3-8B BF16 · H200 × 4 · 16K/128 · 3.70 req/s · N128 · Filled = ≥95% decode · MEASURED_ONLINE")


def persistence(data, out):
    online = clean(data["online"])
    arms = [r for r in online if r["series"].startswith("persistence-") and r["name"] == "long512"]
    name = "12_same_trace_n512"
    title = "Independent large-cohort comparison at the same serving load"
    contract = "Qwen3-8B BF16 · H200 × 2 · 16K/128 · N512 · 1.85 req/s offered · MEASURED_ONLINE"
    if not arms:
        arms = [r for r in online if r["series"] == "fixed-long" and r["name"] == "natural"]
        name = "12_ordered_natural_n704"
        title = "Online latency and goodput with fixed-width speculation"
        contract = "Qwen3-8B BF16 · H200 × 2 · Ordered ShareGPT · Natural EOS · N704 · 4.0 req/s offered · MEASURED_ONLINE"
    if not arms:
        return
    arms.sort(key=lambda r: (r["width"], r["mode"]))
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    plots = [("TTFT p95 (s)", [r["ttft_ms"]["p95"] / 1000 for r in arms]),
             ("TPOT p95 (ms)", [r["tpot_ms"]["p95"] for r in arms]),
             ("Positive delivery-gap p99 (ms)", [r["positive_gap_ms"]["p99"] for r in arms]),
             ("E2E p95 (s)", [r["e2e_ms"]["p95"] / 1000 for r in arms]),
             ("Joint goodput (req/s)", [r["goodput"] for r in arms]),
             ("Requests meeting decode SLO (%)", [100 * r["decode_fraction"] for r in arms])]
    labels = [f"{ARCH[r['mode']]}\n{METHODS[r['decoder']]} K{r['width']}" for r in arms]
    for ax, (metric, values) in zip(axes.flat, plots):
        bars = ax.bar(labels, values, color=[COLORS[r["mode"]] for r in arms])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        ax.tick_params(axis="x", labelsize=7)
        ax.set(ylabel=metric, ylim=(0, 1.15 * max(values)))
    axes[1][2].axhline(95, color="gray", ls="--", lw=.7)
    save(fig, out, name, title, contract)


def matrix(path, out):
    if path is None or not path.is_file():
        return
    records = read(path)
    fig, ax = plt.subplots(figsize=(12, max(3.7, len(records) * .46)))
    ax.axis("off")
    table = ax.table(cellText=[[fill(r["track"], 21), r["verdict"], r["evidence"].replace(" / ", "\n"),
                                fill(r["basis"], 59)] for r in records],
                     colLabels=["Question", "Verdict", "Evidence", "Basis"], colWidths=[.15, .29, .19, .37],
                     loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 2.0)
    save(fig, out, "14_verdict_matrix", "Evidence and promotion decisions",
         "Qwen3 BF16 · H200 · Scope and measurement contracts are listed in the study report")


def fixed_histograms(data, out):
    records = [p for p in data["profiles"] if p["epoch"].startswith("fixed-data")]
    if not records:
        return
    names = {"sharegpt": "ShareGPT", "longbench": "LongBench", "govreport": "GovReport",
             "gsm8k": "GSM8K", "humaneval": "HumanEval"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, speculator in zip(axes, ("eagle3", "dflash")):
        selected = [p for p in records if p["method"] == speculator]
        if not selected:
            ax.axis("off")
            continue
        width = selected[0]["width"]
        x = list(range(1, width + 2))
        for record in selected:
            h = record["ordinary_full_round_histogram"]
            total = sum(h.values())
            if total:
                ax.plot(x, [100 * h.get(str(v), 0) / total for v in x], "o-", ms=3, label=names[record["case"]])
        ax.set(xlabel="Engine tokens committed per full nonterminal round", title=f"{METHODS[speculator]} K{width}",
               ylabel="Share of measured rounds (%)", xticks=x if width <= 4 else [1, 4, 8, 12, 16])
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=7)
    save(fig, out, "15_fixed_k_dataset_round_histograms", "Actual speculative round outcomes by dataset",
         "Qwen3-8B BF16 · H200 DP2 · Natural EOS · Full nonterminal, padding-free rounds · Instrumented counts")


def fixed_timeline(data, out):
    for method in ("eagle3", "dflash"):
        comparisons = {r["case"]: r for r in data["comparisons"] if r["method"] == method and r["gpus"] == 2}
        if not comparisons:
            continue
        profiles = [r for r in data["profiles"] if r["method"] == method and r["epoch"].startswith("fixed-long")]
        width = 3 if method == "eagle3" else 15
        fig, axes = plt.subplots(3, 2, figsize=(12, 7.1), sharex="col")
        for column, label in enumerate(("natural", "controlled")):
            ax, gap, pure = axes[:, column]
            if label not in comparisons:
                for panel in (ax, gap, pure):
                    panel.axis("off")
                continue
            trial = comparisons[label]
            for p in profiles:
                if p["case"] != label:
                    continue
                cells = p["series"]["5"]["rolling"]
                values = [c for c in cells if c["rounds"] and c["start_s"] % 2 == 0]
                syntax = "-" if p["evidence"] == "TRACE_ANALYSIS" else "--"
                mode = "dp" if p["architecture"] == "dp2" else "pd"
                ax.plot([c["start_s"] + 2.5 for c in values], [c["yield"] for c in values], syntax,
                        color=COLORS[mode], label=ARCH[mode], lw=1.25)
                if mode == "dp":
                    pure.plot([c["start_s"] + 2.5 for c in values],
                              [100 * c["large_pure_share"] if c["large_pure_share"] is not None else np.nan for c in values],
                              syntax, color=COLORS["dp"], lw=1.2)
            span = 30 if method == "dflash" and label == "controlled" else 10
            alternative = []
            for r in trial["windows"][str(span)]["windows"]:
                first, second = r["costs"]["dp2"], r["costs"]["1p1d"]
                if first["e2e"] is None or second["e2e"] is None:
                    continue
                score = (first["e2e"] - second["e2e"]) / 1000
                ranked = r["monitored_pair_e2e_rank"]
                color = COLORS["dp" if ranked == "dp2" or (ranked is None and score < 0) else "pd"]
                gap.scatter(r["start_s"] + span / 2, score, edgecolors=color, s=20,
                            facecolors=color if ranked is not None else "none")
                if (fixed := r["costs"].get("dp2-c256")) and fixed["e2e"] is not None:
                    alternative.append((r["start_s"] + span / 2, (fixed["e2e"] - second["e2e"]) / 1000))
            if alternative:
                x, y = zip(*alternative)
                gap.plot(x, y, ":", color="#6862a3", lw=1, label="Fixed C256 vs PD")
                gap.legend(frameon=False, fontsize=7)
            gap.axhline(0, color="gray", lw=.75)
            ax.set_title(f"{'Ordered ShareGPT' if label == 'natural' else 'Controlled yield shifts'} · {trial['qps']:.2f} req/s")
            if label == "controlled":
                for panel in (ax, gap, pure):
                    for start in (60, 180):
                        panel.axvspan(start, start + 60, color="#c9d9cf", alpha=.28, zorder=-1)
            for panel, y in zip((ax, gap, pure), ("Committed tokens / verify", "Agg − PD E2E p95 (s)", "Agg large pure rows (%)")):
                panel.set_ylabel(y)
                panel.grid(alpha=.15)
            ax.legend(frameon=False, fontsize=8)
            pure.set_xlabel("Seconds from original arrival schedule")
        save(fig, out, f"16_{method}_fixed_k_timeline", f"Fixed {METHODS[method]} K{width} across uninterrupted traces",
             "Qwen3-8B BF16 · H200 × 2 · Dashed scopes are diagnostic · Dot color is the 95%-decode-SLO E2E rank · Hollow = unranked")


def fixed_scale_timeline(data, out):
    comparisons = {(r["method"], r["case"]): r for r in data["comparisons"] if r["gpus"] == 4}
    if not comparisons:
        return
    colors = {"dp4": COLORS["dp"], "3p1d": COLORS["pd"], "hybrid-50": COLORS["hybrid"], "dp4-c256": "#4673a6"}
    labels = {"dp4": "DP4", "3p1d": "3P1D", "hybrid-50": "Hybrid, 50% PD", "dp4-c256": "DP4 C256"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6))
    for method, row in zip(("eagle3", "dflash"), axes, strict=True):
        for case, ax in zip(("natural", "controlled"), row, strict=True):
            trial = comparisons.get((method, case))
            if not trial or "2p2d" not in trial["windows"]["10"]["windows"][0]["costs"]:
                ax.axis("off")
                continue
            for arch, color in colors.items():
                lines = []
                for record in trial["windows"]["10"]["windows"]:
                    reference = record["costs"]["2p2d"]["e2e"]
                    estimate = record["costs"].get(arch)
                    if estimate is None or estimate["e2e"] is None or reference is None:
                        continue
                    x = record["start_s"] + 5
                    y = (estimate["e2e"] - reference) / 1000
                    eligible = estimate["decode"] / estimate["offered"] >= .95
                    ax.scatter(x, y, s=18, edgecolors=color, facecolors=color if eligible else "none", zorder=3)
                    lines.append((x, y))
                if lines:
                    x, y = zip(*lines)
                    ax.plot(x, y, color=color, lw=.8, alpha=.75, label=labels[arch])
            if case == "controlled":
                for start in (30, 90):
                    ax.axvspan(start, start + 30, color="#c9d9cf", alpha=.28, zorder=-1)
            ax.axhline(0, color="gray", lw=.75)
            ax.set(title=f"{METHODS[method]} · {case.capitalize()} · {trial['qps']:.2f} req/s · N{trial['requests']}",
                   xlabel="Seconds from arrival schedule", ylabel="E2E p95 difference vs 2P2D (s)")
            ax.grid(alpha=.15)
            ax.legend(frameon=False, fontsize=7)
    save(fig, out, "17_four_gpu_fixed_k_timeline", "Four-GPU architecture gaps on uninterrupted fixed-width traces",
         "Qwen3-8B BF16 · H200 × 4 · 10-second arrival windows · Hollow = below 95% decode attainment · TRACE_ANALYSIS")


def fixed_forecasts(data, out):
    rows = [r for r in data["comparisons"] if r["gpus"] == 2 and r["case"] == "natural"]
    observations = [(r["method"], width, window) for r in rows for width, window in r["windows"].items()
                    if window["forecast_common_windows"]]
    if not observations:
        return
    fig, ax = plt.subplots(figsize=(9.3, 3.9))
    width = .23
    for i, (key, label, color) in enumerate((("fixed_dp_hits", "Always DP2", COLORS["dp"]),
                                             ("service_hits", "Recent service", COLORS["pd"]),
                                             ("sd_hits", "Recent service + SD", COLORS["hybrid"]))):
        fractions = [100 * w[key] / w["forecast_common_windows"] for _, _, w in observations]
        bars = ax.bar(np.arange(len(observations)) + (i - 1) * width, fractions, width, label=label, color=color)
        ax.bar_label(bars, labels=[str(w[key]) for _, _, w in observations], fontsize=7)
    ax.set(xticks=range(len(observations)), ylabel="Next-window rank accuracy (%)", ylim=(0, 111),
           xticklabels=[f"{METHODS[method]} · {width_s} s\n{w['forecast_common_windows']} windows"
                        for method, width_s, w in observations])
    ax.legend(frameon=False, fontsize=8, ncols=3)
    save(fig, out, "18_fixed_k_causal_forecasts", "Forecasts against the retrospective architecture rank",
         "Qwen3-8B BF16 · H200 × 2 · ShareGPT, 4.0 req/s, N704 · Paired static histories · TRACE_ANALYSIS")


def dflash_controlled_crossover(data, out):
    trial = next((row for row in data["comparisons"]
                  if (row["gpus"], row["method"], row["case"]) == (4, "dflash", "controlled")), None)
    if trial is None:
        return
    modes = {"dp4": ("DP4", COLORS["dp"]), "3p1d": ("3P1D", COLORS["pd"])}
    reports = {r["architecture"]: r["blocks30"] for r in data["native_reports"]
               if r["method"] == "dflash" and r["case"] == "controlled" and r["architecture"] in modes}
    if set(reports) != set(modes):
        return
    rows = trial["windows"]["30"]["windows"]
    fig, axes = plt.subplots(3, 1, figsize=(8.7, 6.4), sharex=True)
    for name, (label, color) in modes.items():
        logged = reports[name]
        axes[0].plot([r["start_s"] + 15 for r in logged], [r["mean_length"] for r in logged],
                     color=color, label=label, marker="o", ms=4, lw=1.3)
        x = [r["start_s"] + 15 for r in rows]
        e2e = [r["costs"][name]["e2e"] / 1000 for r in rows]
        pass_rate = [100 * r["costs"][name]["decode"] / r["costs"][name]["offered"] for r in rows]
        axes[1].plot(x, e2e, color=color, lw=1.3)
        axes[2].plot(x, pass_rate, color=color, marker="o", ms=4, lw=1.3)
        for time, duration, decode in zip(x, e2e, pass_rate, strict=True):
            axes[1].scatter(time, duration, s=23, edgecolors=color, facecolors=color if decode >= 95 else "white", zorder=4)
    for ax, label in zip(axes, ("Native accepted + seed\nper round", "E2E p95 (s)", "Decode SLO pass (%)"), strict=True):
        ax.set_ylabel(label)
        ax.grid(alpha=.15)
        for start in (30, 90):
            ax.axvspan(start, start + 30, color="#c9d9cf", alpha=.28, zorder=-1)
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].axhline(95, color="gray", ls="--", lw=.8)
    axes[2].set(xlabel="Seconds from arrival schedule", xlim=(0, 120), xticks=range(0, 121, 15))
    save(fig, out, "19_dflash_controlled_slo_crossover", "Fixed DFlash K15 changes the eligible placement in controlled epochs",
         "Qwen3-8B BF16 · H200 × 4 · 16K/128 · 3.70 req/s · N437 · Hollow E2E = below 95% decode · Shaded = high-yield cohort")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--prediction", type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--temporal", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = read(args.summary)
    paired_crossover(data, args.out)
    middle_confirmation(data, args.out)
    loaded_crossover(data, args.out)
    prefill_geometry(data, args.out)
    capacity(data, args.out)
    if args.prediction and args.prediction.is_file():
        prediction(read(args.prediction), args.out)
    switching(data, args.out)
    workload_and_speculation(data, args.out)
    scale(data, args.out)
    persistence(data, args.out)
    matrix(args.decisions, args.out)
    if args.temporal and args.temporal.is_file():
        spans = read(args.temporal)
        fixed_histograms(spans, args.out)
        fixed_timeline(spans, args.out)
        fixed_scale_timeline(spans, args.out)
        fixed_forecasts(spans, args.out)
        dflash_controlled_crossover(spans, args.out)


if __name__ == "__main__":
    main()
