"""Plot measured composability results with explicit configuration labels."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("ar", "eagle3", "dflash")
NAMES = {"ar": "AR", "eagle3": "EAGLE3", "dflash": "DFlash"}
COLORS = {"ar": "#4d5d74", "eagle3": "#087e79", "dflash": "#b25b24"}
FIELDS = (("ttft_ms", "p95", "TTFT p95 (ms)"), ("tpot_ms", "p95", "TPOT p95 (ms)"),
          ("positive_gap_ms", "p99", "Positive gap p99 (ms)"), ("e2e_ms", "p95", "E2E p95 (ms)"))
WORK = {"long": "16K/128 · 1.85 req/s", "short": "4K/256 · 5.912 req/s"}
PHASE = {"prefill": "#f0bc66", "ar": "#8898b2", "verify": "#118d8b",
         "prefill_ar": "#b66d35", "prefill_verify": "#543b9e"}


def save(fig, out, name, title, contract, bottom=.033):
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.text(.5, .006, contract, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, bottom, 1, .94))
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def work_case(record):
    return record["name"].split("-")[0]


def clean(records):
    return [r for r in records if r["status"] == "complete" and r["evidence"] == "MEASURED_ONLINE"
            and "_clean_" not in r["name"] and "_observer" not in r["name"]]


def chosen_cell(data, work):
    return [r for r in clean(data) if r["n"] == 128 and r["runtime"] == "vllm" and not r["apc"]
            and r["gpus"] == 2 and r["model"] == "dense" and work_case(r) == work
            and r["qps"] == (1.85 if work == "long" else 5.912)]


def best(records):
    return max(records, key=lambda r: (r["decode_fraction"] >= .95,
                                       r["goodput"] if r["decode_fraction"] >= .95 else r["decode_fraction"],
                                       r["goodput"], -r["e2e_ms"]["p95"]))


def factorial(records, out):
    cells = chosen_cell(records, "long")
    if not cells:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    bars = []
    for mode in ("dp", "pd"):
        for decoder in METHODS:
            options = [r for r in cells if r["mode"] == mode and r["method"] == decoder]
            if options:
                bars.append(best(options))
    labels = []
    for arm in bars:
        mode = "Agg" if arm["mode"] == "dp" else "PD"
        cap = next(iter(arm["target_caps"].values()), None)
        budget = f"C{cap}" if cap else ""
        if arm["mixed_cap"]:
            budget += f"/{arm['mixed_cap']} mixed"
        labels.append(f"{mode} {NAMES[arm['method']]}\n{budget}")
    for ax, (field, percentile, ylabel) in zip(axes.flat, FIELDS):
        ax.bar(labels, [r[field][percentile] for r in bars], color=[COLORS[r["method"]] for r in bars])
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="y", alpha=.2)
    save(fig, out, "01_factorial", "Same-load aggregated and disaggregated serving",
         "Qwen3-8B BF16 · H200 × 2 · n=128 · 16K/128 · 1.85 req/s · MEASURED_ONLINE")


def chunk_sweep(records, out):
    pilot = [r for r in clean(records) if r["epoch"].startswith("pilot-")]
    if not pilot:
        return
    budgets = sorted({next(iter(r["target_caps"].values())) for r in pilot})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for i, case in enumerate(WORK):
        for ax, (field, percentile, ylabel) in zip(axes[i], FIELDS[:3]):
            for method in METHODS:
                values = sorted((next(iter(r["target_caps"].values())), r[field][percentile])
                                for r in pilot if r["method"] == method and r["name"] == case)
                if values:
                    x, y = zip(*values)
                    ax.plot(x, y, "o-", color=COLORS[method], label=NAMES[method])
            ax.set(xscale="log", xticks=budgets, xticklabels=[str(v) for v in budgets], ylabel=ylabel,
                   xlabel="Resolved target cap (rows)", title=WORK[case])
            ax.tick_params(axis="x", labelrotation=30)
            ax.grid(alpha=.2)
    axes[0][0].legend(frameon=False)
    save(fig, out, "02_chunk_sweep", "Speculation changes the chunk-size trade-off",
         "Qwen3-8B BF16 · DP2, H200 × 2 · n=64 · Fixed outputs · MEASURED_ONLINE")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, case in zip(axes, WORK):
        grid = np.full((3, len(budgets)), np.nan)
        for r in pilot:
            if r["name"] == case:
                grid[METHODS.index(r["method"]), budgets.index(next(iter(r["target_caps"].values())))] = r["goodput"]
        im = ax.imshow(grid, cmap="YlGn", aspect="auto", vmin=0)
        for r in pilot:
            if r["name"] != case:
                continue
            i = METHODS.index(r["method"])
            j = budgets.index(next(iter(r["target_caps"].values())))
            ax.text(j, i, f"{grid[i,j]:.2f}\n{r['decoded_pass']}/{r['n']}", ha="center", va="center", fontsize=8)
        ax.set(xticks=range(len(budgets)), xticklabels=budgets, yticks=range(3),
               yticklabels=list(NAMES.values()), xlabel="Resolved target cap (rows)", title=WORK[case])
        fig.colorbar(im, ax=ax, shrink=.8, label="Joint goodput (req/s)")
    save(fig, out, "03_goodput_heatmap", "Goodput and per-request decode SLO attainment",
         "Each cell reports joint goodput and decode passes · Qwen3-8B BF16 · DP2 H200 × 2 · n=64 · MEASURED_ONLINE")


def traces(records, out):
    probes = [r for r in records if r["epoch"].startswith("observer-") and r["name"] == "long" and r["joined"]]
    if not probes:
        return
    reference = []
    for method in METHODS:
        matching = [r for r in probes if r["method"] == method]
        if matching:
            reference.append(max(matching, key=lambda r: (r["evidence"] == "TRACE_ANALYSIS", r["joined"])))
    fig, axes = plt.subplots(len(reference), 1, figsize=(11, max(3, 2 * len(reference))), squeeze=False)
    for ax, obs in zip(axes.flat, reference):
        for gpu, info in obs["devices"].items():
            timeline = [s for s in info["timeline"] if s["commit_ns"]]
            if not timeline:
                continue
            offset = timeline[0]["scheduled_ns"]
            worker = int(gpu[1:])
            for step in timeline:
                start = (step["scheduled_ns"] - offset) / 1e6
                duration = (step["commit_ns"] - step["scheduled_ns"]) / 1e6
                ax.barh(worker, duration, left=start, color=PHASE[step["tag"]], height=.40, alpha=.76)
        ax.set(yticks=range(obs["gpus"]), yticklabels=obs["devices"].keys(),
               xlabel="Elapsed host time within each worker segment (ms)",
               title=f"{NAMES[obs['method']]} · C{next(iter(obs['target_caps'].values()))} · {obs['evidence']}")
        ax.grid(axis="x", alpha=.2)
    from matplotlib.patches import Patch
    axes[0][0].legend(handles=[Patch(color=c, label=k.replace("_", " + ")) for k, c in PHASE.items()],
                      ncol=5, fontsize=7, frameon=False, loc="upper right")
    save(fig, out, "04_native_timeline", "Measured native schedule-to-commit spans",
         "Qwen3-8B BF16 · H200 × 2 · 16K/128 · 1.85 req/s · Worker-relative host monotonic timestamps")

    stage_rows = []
    for obs in reference:
        for phase in PHASE:
            exist = [x["mix"][phase] for x in obs["devices"].values() if phase in x["mix"]]
            if exist:
                stage_rows.append((obs, phase, max(exist, key=lambda m: m["steps"])))
    fig, ax = plt.subplots(figsize=(11, 5))
    labels = [f"{NAMES[o['method']]}\n{p.replace('_', '+')}" for o, p, _ in stage_rows]
    x = np.arange(len(labels))
    for i, (key, label) in enumerate((("target_ms", "Target"), ("draft_ms", "Draft"), ("sampler_ms", "Sampling"))):
        ax.bar(x + (i - 1) * .23, [m[key]["p50"] for _, _, m in stage_rows], .23, label=label)
    ax.set(xticks=x, xticklabels=labels, ylabel="Stage median (ms)")
    ax.tick_params(axis="x", labelrotation=25)
    ax.legend(frameon=False)
    source = " / ".join(f"{NAMES[o['method']]} {o['evidence']}" for o in reference)
    save(fig, out, "05_interference_breakdown", "Target, draft and sampler durations by real iteration class",
         f"Qwen3-8B BF16 · H200 × 2 · 16K/128 · 1.85 req/s · {source}")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    costs = [(i, m["gpu_ms_per_commit"]) for i, (_, _, m) in enumerate(stage_rows) if m["gpu_ms_per_commit"] is not None]
    if costs:
        rows, values = zip(*costs)
        ax.bar(rows, values, color=[COLORS[stage_rows[i][0]["method"]] for i in rows])
    ax.set(xticks=x, xticklabels=labels, ylabel="Observed GPU ms per committed token")
    ax.tick_params(axis="x", labelrotation=25)
    save(fig, out, "07_commit_cost", "GPU stage cost divided by actual commits",
         f"Target + draft + sample events · Qwen3-8B BF16 · DP2 H200 · 16K/128 · 1.85 req/s · {source}")


def physical(records, out):
    dense = [r for r in records if r["model"] == "dense" and not r["eager"]
             and r["context"] == 16384 and r["batch"] == 8 and r["width"] in (4, 16)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    for ax, method in zip(axes, METHODS[1:]):
        samples = sorted((r for r in dense if r["method"] == method and
                          r["width"] == (4 if method == "eagle3" else 16)), key=lambda r: r["prefill"])
        if not samples:
            continue
        x = [r["prefill"] for r in samples]
        ax.plot(x, [r["ms"]["M2"]["p50"] for r in samples], "^--", label="Verification alone")
        ax.plot(x, [r["marginal_verify_ms"]["p50"] for r in samples], "o-", label="Add verification to prefill")
        ax.plot(x, [r["fixed_total_delta_ms"]["p50"] for r in samples], "s-", label="Replace prefill rows")
        ax.axhline(0, color="gray", lw=.7)
        ax.set(xscale="log", xlabel="Prefill rows in baseline", ylabel="Target + sampler GPU ms", title=NAMES[method])
        ax.legend(frameon=False, fontsize=7)
    if dense:
        save(fig, out, "06_marginal_verification", "Verification marginal cost on paired target forwards",
             "Qwen3-8B BF16 · H200 × 1 · 16K actual decode KV · B=8 · No offered QPS · MEASURED_PHYSICAL")
    else:
        plt.close(fig)

    full_widths = {("dense", "eagle3"): 4, ("dense", "dflash"): 16, ("moe", "eagle3"): 2}
    samples = [r for r in records if r["eager"] and r["context"] == 16384 and r["batch"] == 8
               and r["prefill"] == 1024 and "operator_ms" in r
               and r["width"] == full_widths.get((r["model"], r["method"]))]
    if samples:
        fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 4.8), squeeze=False)
        labels = {"M0": "Prefill", "M1": "AR", "M2": "Verify", "M3": "Prefill + AR", "M4": "Prefill + Verify"}
        colors = {"qkv": "#6c8bad", "attention": "#3385bb", "output": "#749778", "ffn": "#ba722f",
                  "router": "#9b4471", "experts": "#7866a8", "ffn remainder": "#cd9562"}
        legend = {}
        for ax, row in zip(axes.flat, samples):
            stages = row["operator_ms"]
            arms = [x for x in ("M0", "M1", "M2", "M3", "M4") if x in stages]
            components = ("qkv", "attention", "output", "ffn")
            if row["model"] == "moe":
                components += ("router", "experts")
            values = {
                op: np.array([sum(v["p50"] for k, v in stages[arm].items() if k.endswith(":" + op))
                              for arm in arms])
                for op in components
            }
            if row["model"] == "moe":
                values["ffn remainder"] = np.maximum(values.pop("ffn") - values["router"] - values["experts"], 0)
            bottom = np.zeros(len(arms))
            for operator, arr in values.items():
                legend[operator] = ax.bar(range(len(arms)), arr, bottom=bottom, color=colors[operator])
                bottom += arr
            badge = "MEASURED_PHYSICAL" if row["qualified_operators"] else "DIAGNOSTIC"
            target = "Dense" if row["model"] == "dense" else "MoE"
            ax.set(xticks=range(len(arms)), xticklabels=[labels[arm] for arm in arms],
                   title=f"{target} {NAMES[row['method']]} · {badge}", ylabel="Three sampled layer medians (ms)")
            ax.tick_params(axis="x", labelrotation=22, labelsize=8)
        fig.legend(list(legend.values()), list(legend), loc="lower center", bbox_to_anchor=(.5, .034),
                   ncol=len(legend), frameon=False, fontsize=8)
        save(fig, out, "08_operator_breakdown", "Matched operator breakdown on the actual target",
             "Qwen3-8B / Qwen3-30B-A3B BF16 · H200 × 1 eager · P=1,024 · B=8 · 16K KV · No offered QPS",
             bottom=.10)


def workers(obs, records, out):
    dp4 = [r for r in obs if r.get("gpus") == 4 and r["joined"]]
    if dp4:
        fig, axes = plt.subplots(1, len(dp4), figsize=(4 * len(dp4), 4.2), squeeze=False)
        for ax, probe in zip(axes.flat, dp4):
            labels, totals = list(probe["devices"]), np.zeros(len(probe["devices"]))
            for case, color in PHASE.items():
                values = [report["mix"].get(case, {}).get("steps", 0) / max(1, report["joined_target_steps"])
                          for report in probe["devices"].values()]
                ax.bar(labels, values, bottom=totals, color=color, label=case.replace("_", " + "))
                totals += values
            ax.set(title=f"{NAMES[probe['method']]} · {probe['evidence']}", ylabel="Fraction of worker iterations")
        axes[0][0].legend(frameon=False, fontsize=6)
        save(fig, out, "09_worker_heterogeneity", "Worker-specific iteration mix",
             "Qwen3-8B BF16 · DP4 H200 × 4 · Mixed 2K–32K / 16–256 · 6 req/s")
    arms = [r for r in clean(records) if r["epoch"].startswith("scale-dense-") and r["gpus"] == 4 and r["name"] == "mixed"]
    if not arms:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), squeeze=False)
    for ax, model in zip(axes.flat, METHODS):
        choices = [r for r in arms if r["method"] == model]
        for r in choices:
            labels = sorted(r["replicas"])
            policy = f"phase-aware C{r['mixed_cap']}" if r["mixed_cap"] else r["routing"]
            ax.plot(range(len(labels)), [r["replicas"][port]["input_tokens"] / 1000 for port in labels],
                    "o-", label=policy)
        ax.set(xticks=range(4), xticklabels=["R0", "R1", "R2", "R3"],
               title=NAMES[model], ylabel="Prompt tokens routed (thousands)")
        if choices:
            ax.legend(frameon=False, fontsize=7)
    save(fig, out, "10_replica_execution_controls", "Actual request placement without migrating live KV",
         "Qwen3-8B BF16 · DP4 H200 × 4 · Mixed 2K–32K / 16–256 · 6 req/s · MEASURED_ONLINE")


def pareto(records, out):
    if not any(chosen_cell(records, case) for case in WORK):
        return
    goodput = ("goodput", None, "Joint goodput (req/s)")
    for a, b, filename, title in (
            (FIELDS[0], FIELDS[2], "11_ttft_stall_pareto", "TTFT and observed stall"),
            (FIELDS[0], goodput, "11b_ttft_goodput_pareto", "TTFT and joint goodput"),
            (FIELDS[3], goodput, "12_e2e_goodput_pareto", "End-to-end latency and joint goodput")):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
        for ax, case in zip(axes, WORK):
            displayed = set()
            passing = []
            for r in chosen_cell(records, case):
                if r[a[0]][a[1]] is None:
                    continue
                x = r[a[0]][a[1]]
                y = r[b[0]][b[1]] if b[1] else r[b[0]]
                label = f"{r['mode'].upper()} {NAMES[r['method']]}"
                ax.scatter(x, y, marker="s" if r["mode"] == "pd" else "o", color=COLORS[r["method"]],
                           facecolors=COLORS[r["method"]] if r["decode_fraction"] >= .95 else "none",
                           label=label if label not in displayed else None)
                displayed.add(label)
                if r["decode_fraction"] >= .95:
                    passing.append((x, y))
            frontier = []
            sign = 1 if b[1] else -1
            for x, y in sorted(passing, key=lambda point: (point[0], sign * point[1])):
                if not frontier or sign * y < sign * frontier[-1][1]:
                    frontier.append((x, y))
            if len(frontier) > 1:
                ax.plot(*zip(*frontier), color="#252536", lw=.8, alpha=.55)
            ax.set(xlabel=a[2], ylabel=b[2], title=WORK[case])
            ax.grid(alpha=.2)
            if displayed:
                ax.legend(frameon=False, fontsize=7)
        save(fig, out, filename, title,
             "Qwen3-8B BF16 · H200 × 2 · n=128 · Filled points pass ≥95% decode SLO · MEASURED_ONLINE")

    controls = [x for x in clean(records) if x["epoch"].startswith(("pilot-", "adaptive-")) and x["n"] == 64]
    if controls:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
        for ax, case in zip(axes, WORK):
            for j, method in enumerate(METHODS):
                for i, policy in enumerate(("pilot-", "adaptive-")):
                    arm = [x for x in controls if x["epoch"].startswith(policy) and x["name"] == case and x["method"] == method]
                    if arm:
                        ax.bar(j + (i - .5) * .27, best(arm)["goodput"], .27,
                               color=COLORS[method], alpha=.42 if i == 0 else .9)
            ax.set(xticks=range(3), xticklabels=list(NAMES.values()), title=WORK[case], ylabel="Joint goodput (req/s)")
        save(fig, out, "13_existing_control_headroom", "Best fixed caps and a generic phase-aware chunk limit",
             "Light = fixed cap · Dark = generic adaptive cap · Qwen3-8B BF16 · DP2 H200 · n=64 · MEASURED_ONLINE")


def rate_ladder(records, out):
    ladder = [r for r in clean(records) if r["epoch"].startswith("ladder-")]
    if not ladder:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for index, case in enumerate(WORK):
        for method in METHODS:
            for mode, style in (("dp", "-"), ("pd", "--")):
                points = sorted((r for r in ladder if work_case(r) == case and r["method"] == method
                                 and r["mode"] == mode), key=lambda r: r["realized_qps"])
                if points:
                    rates = [r["realized_qps"] for r in points]
                    label = f"{mode.upper()} {NAMES[method]}"
                    axes[0][index].plot(rates, [100 * r["decode_fraction"] for r in points], style,
                                        marker="o", ms=4, color=COLORS[method], label=label)
                    axes[1][index].plot(rates, [r["goodput"] for r in points], style,
                                        marker="o", ms=4, color=COLORS[method])
        axes[0][index].axhline(95, color="#555555", lw=.9)
        axes[0][index].set(title=WORK[case].split(" · ")[0], ylabel="Decode SLO attainment (%)")
        axes[1][index].set(xlabel="Realized arrival rate (req/s)", ylabel="Joint goodput (req/s)")
        for ax in axes[:, index]:
            ax.grid(alpha=.2)
    if axes[0][0].get_legend_handles_labels()[0]:
        axes[0][0].legend(ncol=2, frameon=False, fontsize=7)
    save(fig, out, "16_finite_rate_ladder", "Measured decode SLO across offered loads",
         "Qwen3-8B BF16 · H200 × 2 · n=128 per cell · Finite cohorts · MEASURED_ONLINE")


def native_verification(records, out):
    cells = [r for r in clean(records) if r["runtime"] == "vllm-0.34.0" and r["n"] == 128
             and r["name"] in WORK]
    if not cells:
        return
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, case in zip(axes, WORK):
        for r in cells:
            if r["name"] != case:
                continue
            method = r["method"]
            adaptive = "native-av" in r["epoch"]
            phase_aware = r["mixed_cap"] is not None
            if r["mode"] == "pd":
                block_major = any(v["packed_allocated"] for v in r["cache_layout"].values())
                marker = "^" if block_major else "s"
            else:
                marker = "D" if phase_aware else "o"
            point = (r["e2e_ms"]["p95"], r["positive_gap_ms"]["p99"])
            if None not in point:
                ax.scatter(*point, marker=marker, s=22 if not adaptive else 45,
                           edgecolors=COLORS[method], facecolors=COLORS[method] if r["decode_fraction"] >= .95 else "none")
        ax.set(xlabel="E2E p95 (ms)", ylabel="Positive gap p99 (ms)", yscale="log", title=WORK[case])
        ax.grid(alpha=.2)
    handles = [Line2D([], [], color=COLORS[m], lw=3, label=NAMES[m]) for m in METHODS]
    handles.extend(Line2D([], [], marker=marker, color="#555565", ls="none", label=name) for marker, name in (
        ("o", "Agg fixed"), ("D", "Agg phase-aware"), ("s", "PD layer-major"), ("^", "PD block-major"),
    ))
    fig.legend(handles=handles, frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(.5, .035))
    save(fig, out, "17_current_native_controls", "Current native and phase-aware scheduling controls",
         "vLLM 0.34.0 · Qwen3-8B BF16 · H200 × 2 · n=128 · Filled = ≥95% decode SLO · Large = AV · MEASURED_ONLINE",
         bottom=.145)


def phase_activation(observations, out):
    probes = [r for r in observations if r["epoch"].startswith("phase-trace-") and r.get("joined")]
    if not probes:
        return
    qualified_light = {r["method"]: r for r in observations if r["epoch"].startswith("phase-light-")
                       and r["evidence"] == "TRACE_ANALYSIS"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = []
    for index, probe in enumerate(probes):
        if probe["name"] == "long" and probe["method"] in qualified_light:
            probe = qualified_light[probe["method"]]
            per_replica = probe["light_engine"].values()
            total = sum(sum(s["scheduled_prefill_rows"].values()) for s in per_replica)
            large = sum(sum(s["prefill_rows_from_steps_above_128"].values()) for s in per_replica)
            count = sum(s["retired_batches"] for s in per_replica)
        else:
            mix = [item for state in probe["devices"].values() for item in state["mix"].values()]
            total = sum(item["prefill_rows_total"] for item in mix)
            large = sum(item["prefill_rows_from_steps_above_128"] for item in mix)
            count = sum(item["steps"] for item in mix)
        length = 64 if probe["name"] == "shorter-decode" else 128
        labels.append(f"{NAMES[probe['method']]} / {length}\n{probe['evidence']}")
        color = COLORS[probe["method"]]
        for ax, value in zip(axes, (100 * large / total if total else 0, count)):
            ax.bar(index, value, color=color, alpha=1 if probe["evidence"] == "TRACE_ANALYSIS" else .5)
    for ax in axes:
        ax.set_xticks(list(range(len(probes))), labels, fontsize=7)
    axes[0].set(ylabel="Prefill rows from >128-row steps (%)", ylim=(0, 100))
    axes[1].set_ylabel("Executed target steps across both replicas")
    save(fig, out, "18_phase_budget_activation", "Speculation and opportunities for larger prefill batches",
         "Qwen3-8B BF16 · DP2 H200 · 16K input · 1.85 req/s · n=40 · C8192 with 128-row allowance")


def quality(data, out, task_path):
    pairs = data["matched_restart_pairs"]
    official = (json.loads(task_path.read_text()) if task_path and task_path.exists() else [])
    if not pairs and not official:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    if pairs:
        ax = axes[0]
        labels = [r["trial"].replace("-dense-dp-", " ").replace("confirm", "restart") for r in pairs]
        ax.barh(labels, [r["equal_sequences"] / r["n"] * 100 for r in pairs])
        ax.set(xlabel="Exact sequence agreement (%)", xlim=(0, 101))
    if official:
        ax = axes[1]
        for i, case in enumerate(("longbench", "summarization", "reasoning", "code")):
            selection = [r for r in official if r["case"] == case and "-ar-natural" not in r["epoch"]]
            for offset, row in zip(np.linspace(-.25, .25, len(selection)), selection):
                difference = row["paired_difference"]
                mean = difference["mean_delta"]
                lo, hi = difference["sample_ci95"]
                color = next((COLORS[m] for m in METHODS if f"-{m}-" in row["epoch"]), "#474757")
                ax.errorbar(i + offset, mean, [[max(0, mean - lo)], [max(0, hi - mean)]],
                            fmt="o", color=color, markersize=4, alpha=.7, capsize=2)
        ax.set(xticks=range(4), xticklabels=("LongBench", "GovReport", "GSM8K", "HumanEval"), ylabel="Paired score delta")
        ax.axhline(0, color="gray", lw=.7)
        ax.tick_params(axis="x", labelrotation=24)
    save(fig, out, "14_correctness_quality", "Greedy agreement and paired task scores",
         "Qwen3-8B BF16 · H200 × 2 · Fixed 16K/128 and 4K/256 at 1.85/5.912 req/s · Natural EOS at 1.10/4 req/s · CORRECTNESS_ONLY")


def decisions(path, out):
    if not path or not path.exists():
        return
    points = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.axis("off")
    cells = [[row[k] for k in ("track", "verdict", "evidence", "basis")] for row in points]
    table = ax.table(cellText=cells, colLabels=["Track", "Verdict", "Evidence", "Basis"],
                     colWidths=[.06, .29, .18, .47], loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 2.1)
    save(fig, out, "15_verdicts", "Discovery and promotion decisions",
         "Qwen3-8B / 30B-A3B BF16 · H200 × 1/2/4 · Online 16K/128 at 1.85/3.70, 4K/256 at 5.912 and mixed at 6 req/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.summary.read_text())
    factorial(data["online"], args.out)
    chunk_sweep(data["online"], args.out)
    traces(data["observations"], args.out)
    physical(data["physical"], args.out)
    workers(data["observations"], data["online"], args.out)
    pareto(data["online"], args.out)
    rate_ladder(data["online"], args.out)
    native_verification(data["online"], args.out)
    phase_activation(data["observations"], args.out)
    quality(data, args.out, args.quality)
    decisions(args.decisions, args.out)


if __name__ == "__main__":
    main()
