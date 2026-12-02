"""Render the measured fixed-width campaign evidence."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from .evidence import comparable_groups, endpoint_choice, placement, read


COLORS = ("#005f73", "#bb3e03", "#386641", "#7b4397", "#b26a00", "#476b9b", "#627200", "#a11c58")
STRATA = {"low": "GovReport", "mixed": "Interleaved", "high": "Repository issues"}


def save(fig, folder, filename):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / filename, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def calibration_profiles(profiles):
    return [r for r in profiles if "pilot" in r["epoch"] and r["profile"]["request_mean"]["n"]]


def evidence_note(fig, note):
    fig.text(.01, .014, note, fontsize=8, color="#4b5563")


def histograms(profiles, folder):
    labels = ("lcc-4k", "govreport-8k", "repo-issues-8k", "govreport-16k", "narrativeqa-32k", "wildchat-8k")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for plot, (method, width) in zip(axes, (("dflash", 15), ("eagle3", 3)), strict=True):
        for label, color in zip(labels, COLORS):
            matches = [r for r in profiles if r["method"] == method and r["case"] == label]
            if not matches:
                continue
            case = matches[0]
            histogram = case["profile"]["ordinary_full_round_histogram"]
            count = sum(histogram.values())
            if count:
                values = list(range(1, width + 2))
                plot.plot(values, [100 * histogram.get(str(x), 0) / count for x in values],
                          marker="o", markersize=3, color=color, label=f"{label} · Q{case['qps']:g} · {count:,} rounds")
        plot.set_xticks(range(1, width + 2, 2 if width > 4 else 1))
        plot.set_title(f"{method.upper()} K{width}", loc="left")
        plot.set_xlabel("Committed tokens per ordinary full-width round")
        plot.legend(frameon=False, fontsize=7)
        plot.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Share of full-width rounds (%)")
    fig.suptitle("Verification histograms on original prompts", x=.055, ha="left", fontsize=15)
    fig.tight_layout(rect=(0, .045, 1, .92))
    evidence_note(fig, "CORRECTNESS_ONLY · Qwen3-8B BF16 · H200 × 2 · original EOS with caps · Q is offered req/s")
    save(fig, folder, "01_acceptance_histograms.png")


def contexts(profiles, folder):
    corpora = sorted({r["case"].rsplit("-", 1)[0] for r in profiles})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for axis, method in zip(axes, ("dflash", "eagle3"), strict=True):
        for i, corpus in enumerate(corpora):
            records = [r for r in profiles if r["method"] == method and r["case"].rsplit("-", 1)[0] == corpus]
            if not records:
                continue
            contexts_k = [r["contexts"]["p50"] / 1024 for r in records]
            vals = [r["profile"]["request_mean"] for r in records]
            color = COLORS[i % len(COLORS)]
            axis.vlines(contexts_k, [r["p5"] for r in vals], [r["p95"] for r in vals], color=color, alpha=.35)
            axis.scatter(contexts_k, [r["mean"] for r in vals], color=color,
                         marker=("o", "s", "^", "D")[i // len(COLORS)], label=corpus, s=27)
        axis.set_title(f"{method.upper()} K{15 if method == 'dflash' else 3}", loc="left")
        axis.set_xlabel("Median original input length (K tokens)")
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Request mean yield · p5–p95 whiskers")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .065), ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Yield differences across real long-context prompts", x=.055, ha="left", fontsize=15)
    fig.tight_layout(rect=(0, .16, 1, .92))
    limits = [r["qps"] for r in profiles]
    evidence_note(fig, f"CORRECTNESS_ONLY · Qwen3-8B BF16 · H200 × 2 · {min(limits):g}–{max(limits):g} offered req/s · EOS-enabled calibration")
    save(fig, folder, "02_context_yield.png")


def generation_depth(profiles, folder):
    fig, axis = plt.subplots(figsize=(8.6, 4.7))
    for i, name in enumerate(("govreport-8k", "repo-issues-8k", "wildchat-8k")):
        case = next((r for r in profiles if r["method"] == "dflash" and r["case"] == name), None)
        if not case:
            continue
        data = case["profile"].get("generation_position", [])
        if data:
            axis.plot([r["previously_emitted_from"] + 1 for r in data], [r["mean_commit"] for r in data],
                      marker="o", color=COLORS[i], label=f"{name} · N={case['n']} · Q{case['qps']:g}")
    axis.set_xscale("log", base=2)
    values = (1, 33, 65, 129, 257, 513)
    axis.set_xticks(values, ("0–31", "32–63", "64–127", "128–255", "256–511", "512–1023"), rotation=22)
    axis.set_xlabel("Number of already retired output tokens")
    axis.set_ylabel("Mean committed tokens per round")
    axis.grid(axis="y", alpha=.2)
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("The DFlash yield contrast grows later in natural completions", loc="left", fontsize=13)
    fig.tight_layout(rect=(0, .065, 1, 1))
    evidence_note(fig, "CORRECTNESS_ONLY · Qwen3-8B BF16 · H200 × 2 · DFlash K15 · 8–16K · later bins use surviving outputs")
    save(fig, folder, "02b_generation_position.png")


def service(stages, folder):
    if not stages["decode"]:
        return
    panels = [("stages-dense-", "dflash"), ("stages-dense-", "eagle3")]
    if any(r["epoch"].startswith("stages-wild-") for r in stages["decode"]):
        panels.append(("stages-wild-dense-", "dflash"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.9 * len(panels), 4.6), sharey=True)
    for axis, (series, method) in zip(axes, panels, strict=True):
        for i, (stratum, label) in enumerate(STRATA.items()):
            data = sorted((r for r in stages["decode"] if r["epoch"].startswith(series) and f"-{method}-" in r["epoch"] and
                           r["case"].startswith(f"{stratum}-") and r["evidence"] == "MEASURED_PHYSICAL"),
                          key=lambda r: r["n"])
            if not data:
                continue
            color = COLORS[i]
            axis.plot([r["n"] for r in data], [r["tps"] for r in data], color=color, alpha=.65,
                      label="WildChat" if series.startswith("stages-wild") and stratum == "high" else label)
            for row in data:
                qualified = row["decode_pass"] / row["n"] >= .95
                axis.scatter(row["n"], row["tps"], marker="o" if qualified else "x", color=color, s=33)
        axis.set_xticks([1, 4, 8, 16, 24])
        axis.set_xlabel("Simultaneous decode requests from real remote KV")
        cohort = "documents/conversations" if series.startswith("stages-wild") else "documents/issues"
        axis.set_title(f"{method.upper()} K{15 if method == 'dflash' else 3} · {cohort}", loc="left", fontsize=11)
        axis.grid(axis="y", alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Delivered output tokens/s")
    fig.suptitle("Independent decode service and stall feasibility", x=.055, ha="left", fontsize=15)
    fig.tight_layout(rect=(0, .065, 1, .92))
    evidence_note(fig, "MEASURED_PHYSICAL · Qwen3-8B · H200 1P/1D · original 8–16K prompts, fixed 512 outputs · • passes / × misses 95% decode SLO")
    save(fig, folder, "03_decode_service.png")


def screen(online, folder):
    records = [r for r in online if r["series"].startswith("screen-") and r["evidence"] == "MEASURED_ONLINE"
               and r["finished"] and r["name"].startswith("o128-")]
    if not records:
        return
    by_method = defaultdict(list)
    for row in records:
        by_method[row["decoder"]].append(row)
    for method, data in by_method.items():
        configs = sorted({r["series"].removeprefix("screen-") for r in data})
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5), sharey=True)
        for axis, stratum in zip(axes, ("low", "high"), strict=True):
            for i, cfg in enumerate(configs):
                subset = sorted((r for r in data if r["series"] == f"screen-{cfg}" and r["name"].endswith(f"-{stratum}")),
                                key=lambda r: r["qps"])
                axis.plot([r["qps"] for r in subset], [100 * r["decode_fraction"] for r in subset],
                          marker="o", label=cfg, color=COLORS[i % len(COLORS)], markersize=4)
            axis.axhline(95, linestyle="--", linewidth=1, color="#666666")
            axis.set_xlabel("Offered requests/s")
            axis.set_title(STRATA[stratum], loc="left")
            axis.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("Decode SLO attainment (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .065), ncol=7, frameon=False, fontsize=8)
        width = data[0]["width"]
        fig.suptitle(f"Four-GPU absolute stall boundary · {method.upper()} K{width}", x=.055, ha="left", fontsize=15)
        fig.tight_layout(rect=(0, .15, 1, .92))
        evidence_note(fig, "MEASURED_ONLINE · Qwen3-8B · H200 × 4 · paired 8–16K inputs and 128 fixed outputs · finite cohorts")
        save(fig, folder, f"04_{method}_absolute_boundary.png")


def phase_diagram(online, folder):
    points = defaultdict(list)
    for group in comparable_groups(online):
        tested = [a for a in group if a["series"].startswith(("screen-", "decode-pressure-"))]
        reference = next((a for a in tested if a["series"].endswith("phase128")), None)
        if not reference or len(tested) < 3 or reference["decoder"] != "dflash":
            continue
        winner = endpoint_choice(tested)
        names = {a["epoch"]: placement(a) for a in tested}
        output = reference["output_tokens"]["p50"]
        points[output].append({"qps": reference["qps"], "yield": reference["accepted_plus_seed_per_round"],
                               "stratum": reference["name"].rsplit("-", 1)[-1],
                               "e2e": names.get(winner["absolute_e2e"], "No feasible arm"),
                               "goodput": names[winner["joint_goodput"]]})
    if not points:
        return
    names = sorted({p[field] for data in points.values() for p in data for field in ("e2e", "goodput")})
    colors = {name: COLORS[i % len(COLORS)] for i, name in enumerate(names)} | {"No feasible arm": "#6b7280"}
    fig, axes = plt.subplots(2, len(points), figsize=(4.4 * len(points), 7.5), squeeze=False)
    for row, metric in enumerate(("e2e", "goodput")):
        for axis, output in zip(axes[row], sorted(points), strict=True):
            for p in points[output]:
                if p["yield"] is not None:
                    axis.scatter(p["yield"], p["qps"], marker="o" if p["stratum"] == "low" else "^",
                                 color=colors[p[metric]], edgecolor="white", linewidth=.5, s=75)
            axis.set_title(f"{output:.0f} fixed outputs", loc="left", fontsize=11)
            axis.grid(alpha=.18)
            if row == 1:
                axis.set_xlabel("Accepted + seed per round in DP4 phase128")
        axes[row][0].set_ylabel(f"Offered req/s · {'feasible E2E' if row == 0 else 'joint goodput'}")
    handles = [plt.Line2D([], [], color=colors[name], marker="o", linestyle="none", label=name) for name in names]
    fig.legend(handles=handles, ncol=min(6, len(handles)), loc="lower center", bbox_to_anchor=(.5, .058),
               frameon=False, fontsize=8)
    fig.suptitle("Best measured architecture at sampled fixed-width boundary points", x=.045, ha="left", fontsize=15)
    fig.tight_layout(rect=(0, .125, 1, .94))
    evidence_note(fig, "MEASURED_ONLINE · Qwen3-8B · H200 × 4 · DFlash K15 · ○ GovReport / △ repository issues · no interpolation")
    save(fig, folder, "05_architecture_phase_diagram.png")


def scale_boundary(online, folder):
    groups = defaultdict(list)
    for row in online:
        if (row["finished"] and row["evidence"] == "MEASURED_ONLINE"
                and (row["series"].startswith(("scale2-", "scale8-"))
                     or (row["series"].startswith("decode-pressure-") and row["name"].startswith("q2.70-o512-")))):
            groups[row["gpus"]].append(row)
    if set(groups) != {2, 4, 8}:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.1), sharey=True)
    for axis, count in zip(axes, (2, 4, 8), strict=True):
        rows = groups[count]
        places = sorted({placement(r) for r in rows})
        for index, lane in enumerate(("low", "high")):
            data = {placement(r): r for r in rows if r["name"].endswith(f"-{lane}")}
            order = [i for i, name in enumerate(places) if name in data]
            axis.bar([i + (index - .5) * .38 for i in order],
                     [100 * data[places[i]]["decode_fraction"] for i in order], width=.36,
                     color=COLORS[index], label=STRATA[lane])
        axis.set_xticks(range(len(places)), places, rotation=24)
        axis.axhline(95, color="#6b7280", linestyle="--", linewidth=1)
        axis.grid(axis="y", alpha=.16)
        axis.set_title(f"{count} H200s · Q{rows[0]['qps']:g} · N{rows[0]['n']}", loc="left", fontsize=10)
    axes[0].set_ylabel("Absolute decode attainment (%)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.suptitle("Fixed-width decode feasibility across physical GPU counts", x=.06, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, .07, 1, .93))
    evidence_note(fig, "MEASURED_ONLINE · Qwen3-8B · DFlash K15 · 8–16K, fixed 512 outputs · 0.675 offered req/s per H200")
    save(fig, folder, "05b_gpu_scale_boundary.png")


def matched_contrast(online, folder):
    rows = [r for r in online if r["series"].startswith("screen-") and r["name"].startswith(("o256-0-", "o512-0-"))
            and r["finished"] and r["decoder"] == "dflash" and r["evidence"] == "MEASURED_ONLINE"]
    names = sorted({placement(r) for r in rows})
    if len(names) < 3:
        return
    budgets = sorted({int(r["output_tokens"]["p50"]) for r in rows})
    fig, axes = plt.subplots(2, len(budgets), figsize=(6.6 * len(budgets), 7), sharex="col", squeeze=False)
    for column, budget in enumerate(budgets):
        data = [r for r in rows if r["output_tokens"]["p50"] == budget]
        for i, lane in enumerate(("low", "high")):
            mapped = {placement(r): r for r in data if r["name"].endswith(lane)}
            selected = [n for n in names if n in mapped]
            x = [names.index(n) + (i - .5) * .38 for n in selected]
            bars = axes[0, column].bar(x, [mapped[n]["e2e_ms"]["p95"] / 1000 for n in selected], width=.37,
                                       color=COLORS[i], label=STRATA[lane])
            for bar, name in zip(bars, selected, strict=True):
                if mapped[name]["decode_fraction"] < .95:
                    bar.set_hatch("///")
            axes[1, column].bar(x, [mapped[n]["goodput"] for n in selected], width=.37, color=COLORS[i])
        axes[0, column].set_title(f"{budget} fixed outputs · {data[0]['qps']:.3f} offered req/s", loc="left", fontsize=10)
        axes[1, column].set_xticks(range(len(names)), names, rotation=22)
    axes[0, 0].set_ylabel("E2E p95 (s)")
    axes[0, 0].legend(frameon=False)
    axes[1, 0].set_ylabel("Joint goodput (req/s)")
    for axis in axes.flat:
        axis.grid(axis="y", alpha=.18)
    fig.suptitle("Fixed-width latency and goodput at the matched-output screen", x=.06, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, .065, 1, .93))
    evidence_note(fig, "MEASURED_ONLINE · Qwen3-8B · H200 × 4 · DFlash K15 · original 8–16K prompts · hatch misses decode SLO")
    save(fig, folder, "06_fixed_width_paired_metrics.png")


def replay_panels(analysis, folder, prefix="legacy"):
    source = [analysis / f"{prefix}-{order}.json" for order in ("forward", "reverse")]
    if not all(file.is_file() for file in source):
        return
    traces = [read(file) for file in source]
    independent = prefix != "legacy"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col")
    profiles = []
    for col, (trace, title) in enumerate(zip(traces, ("Low yield first", "High yield first"), strict=True)):
        rows = [next(r for r in item["arms"].values() if r["architecture"] == "3P1D") for item in trace["windows"]]
        labels = [str(item["label"]) for item in trace["windows"]]
        x = list(range(len(rows)))
        axes[0, col].bar(x, [100 * r["decode"] / r["offered"] for r in rows],
                         color=[COLORS[0] if label in {"low", "slow"} else COLORS[1] for label in labels], width=.65)
        axes[0, col].axhline(95, color="#6b7280", linewidth=1, linestyle="--")
        axes[0, col].set_ylim(83, 102)
        for i, row in enumerate(rows):
            axes[0, col].text(i, 100 * row["decode"] / row["offered"] + .3,
                             f"{row['decode']}/{row['offered']}", fontsize=8, ha="center")
        axes[0, col].set_title(title, loc="left")
        axes[1, col].scatter(x, [r["max_stall"] for r in rows], color=COLORS[3], marker="o", label="Max delivery gap")
        axes[1, col].plot(x, [r["tbt"] for r in rows], color=COLORS[2], marker="s", label="Positive gap p99")
        axes[1, col].axhline(34, color="#6b7280", linewidth=1, linestyle="--")
        axes[1, col].set_xticks(x, labels)
        axes[1, col].set_xlabel("Consecutive 30-second strata")
        axes[1, col].grid(axis="y", alpha=.2)
        profiles.append(rows)
    axes[0, 0].set_ylabel("Absolute decode pass (%)")
    axes[1, 0].set_ylabel("Delivered positive gap (ms)")
    axes[1, 1].legend(frameon=False, fontsize=8)
    title = ("Independent restart changes which order crosses the SLO" if independent
             else "The earlier absolute feasibility crossover changes with replay order")
    fig.suptitle(title, x=.055, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, .06, 1, .94))
    run = "independent clean replay" if independent else "previous campaign"
    evidence_note(fig, f"TRACE_ANALYSIS · Qwen3-8B · H200 × 4 packed 3P1D · DFlash K15 · 16K/128 · 3.70 offered req/s · {run}")
    save(fig, folder, "09b_independent_counterbalance.png" if independent else "09_counterbalance_replay.png")
    if independent:
        return

    fig, axis = plt.subplots(figsize=(8.3, 4.5))
    colors = (COLORS[0], COLORS[1])
    for i, (rows, title) in enumerate(zip(profiles, ("Low yield first", "High yield first"), strict=True)):
        x = list(range(len(rows)))
        axis.scatter([k + (.08 if i else -.08) for k in x], [r["carry"]["outstanding"] for r in rows],
                     marker=("o", "s")[i], color=colors[i], label=title, s=55)
    axis.set_xticks(range(len(profiles[0])), [f"{30 * i}s" for i in range(len(profiles[0]))])
    axis.set_ylim(-.5, max(r["carry"]["outstanding"] for records in profiles for r in records) + 1)
    axis.set_xlabel("Phase boundary")
    axis.set_ylabel("Previously arrived HTTP requests still outstanding")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=.2)
    axis.set_title("The earlier replays carry the same number of requests", loc="left")
    fig.tight_layout(rect=(0, .07, 1, 1))
    evidence_note(fig, "TRACE_ANALYSIS · Qwen3-8B · H200 × 4 3P1D · DFlash K15 · 16K/128 · 3.70 offered req/s")
    save(fig, folder, "10_queue_carryover.png")

    fig, axis = plt.subplots(figsize=(8.8, 5))
    for i, (rows, title) in enumerate(zip(profiles, ("Low yield first", "High yield first"), strict=True)):
        for j, row in enumerate(rows):
            keys = sorted(row["stall_sensitivity"], key=int)
            values = [100 * row["stall_sensitivity"][key] / row["offered"] for key in keys]
            axis.plot([int(key) for key in keys], values, marker=("o", "s")[i], color=colors[i],
                      alpha=.4 + j * .17, label=title if j == 0 else None)
    axis.axhline(95, color="#6b7280", linewidth=1, linestyle="--")
    axis.axvline(34, color="#6b7280", linewidth=1, linestyle=":")
    axis.set_xlabel("Allowed maximum delivery stall (ms)")
    axis.set_ylabel("Absolute decode pass (%)")
    axis.grid(axis="y", alpha=.18)
    axis.legend(frameon=False)
    axis.set_title("Feasibility sensitivity to the worst-gap threshold", loc="left")
    fig.tight_layout(rect=(0, .07, 1, 1))
    evidence_note(fig, "TRACE_ANALYSIS · Qwen3-8B · H200 × 4 packed 3P1D · DFlash K15 · 16K/128 · 3.70 offered req/s · TPOT fixed at 33 ms")
    save(fig, folder, "07_slo_feasibility_sensitivity.png")


def engine_stalls(records, folder):
    observed = [r for r in records if r["epoch"].startswith(("legacy-retirement-3p1d", "legacy-retirement-retry-3p1d"))]
    if not observed:
        return
    fig, axes = plt.subplots(1, len(observed), figsize=(5.4 * len(observed), 4.8), squeeze=False)
    for axis, item in zip(axes[0], observed, strict=True):
        profile = item["profile"]
        points = [r["largest_delivery_gap"] for r in profile["request_shapes"] if r.get("largest_delivery_gap")]
        x = [p["engine_gap_ms"] for p in points]
        y = [p["delivery_gap_ms"] for p in points]
        maximum = max([34, *x, *y]) * 1.04
        axis.scatter(x, y, alpha=.42, s=15, color=COLORS[0])
        axis.plot([0, maximum], [0, maximum], color="#aeb5be", linewidth=1)
        axis.axhline(34, color=COLORS[1], linestyle="--", linewidth=1)
        axis.axvline(34, color=COLORS[1], linestyle="--", linewidth=1)
        axis.set_xlim(0, maximum)
        axis.set_ylim(0, maximum)
        axis.set_title(f"{item['case']} · {profile['evidence']}", loc="left", fontsize=9)
        axis.set_xlabel("Engine gap at the largest client stall (ms)")
    axes[0, 0].set_ylabel("Maximum client delivery gap (ms)")
    fig.suptitle("Engine and client tails in the same retirement replay", x=.06, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, .07, 1, .93))
    evidence_note(fig, "Qwen3-8B · H200 × 4 packed 3P1D · DFlash K15 · 16K/128 · 3.70 offered req/s · per-request maxima")
    save(fig, folder, "08_engine_client_stalls.png")


def natural_yield(records, folder):
    selected = [r for r in records if r["epoch"].startswith("wild-long-")]
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 1, squeeze=False, figsize=(11.8, 2.6 * len(selected) + .7), sharex=True)
    for pane, record in zip(axes[:, 0], selected, strict=True):
        result = record["profile"]
        for i, span in enumerate((5, 30, 60, 120, 300)):
            data = result["rolling_windows"].get(str(span), [])
            if data:
                pane.plot([r["trailing_edge_s"] / 60 for r in data], [r["yield"] for r in data], color=COLORS[i],
                          alpha=.32 if span == 5 else .9, linewidth=.85 if span == 5 else 1.15, label=f"{span} s")
        pane.set_title(f"{record['architecture']} · {result['evidence']}", loc="left", fontsize=10)
        pane.set_ylabel("Tokens/round")
        pane.grid(alpha=.2)
    axes[0, 0].legend(frameon=False, ncol=5, fontsize=8)
    axes[-1, 0].set_xlabel("Replay time (minutes)")
    fig.suptitle("Retired token yield in original WildChat order", x=.055, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, .065, 1, .93))
    evidence_note(fig, f"Qwen3-8B · H200 × 4 · DFlash K15 · {selected[0]['qps']:.2f} offered req/s · chronological 8–39K inputs with EOS")
    save(fig, folder, "11_natural_yield.png")


def natural_decisions(analysis, folder):
    path = analysis / "wild-long-decisions.json"
    if not path.is_file():
        return
    data = read(path)
    records = [r for r in data["windows"] if r["width_s"] == 60 and r["offered"] >= 20]
    if not records:
        return
    labels = data["architectures"]
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 7), sharex=True)
    for i, (key, label) in enumerate(labels.items()):
        x = [r["start_s"] / 60 for r in records]
        delays = [r["arms"][key]["e2e"] for r in records]
        y = [delay / 1000 if delay is not None else None for delay in delays]
        axes[0].plot(x, y, marker="o", markersize=3, linewidth=1, color=COLORS[i], label=label)
        qualifies = [p for p, window in enumerate(records) if window["best_absolute_e2e"] == key]
        axes[1].scatter([x[p] for p in qualifies], [i] * len(qualifies), color=COLORS[i], s=27)
    misses = [r["start_s"] / 60 for r in records if r["best_absolute_e2e"] is None]
    if misses:
        axes[1].scatter(misses, [len(labels)] * len(misses), color="#727982", marker="x")
    axes[0].set_ylabel("E2E p95 (s)")
    axes[0].legend(frameon=False)
    axes[1].set_yticks(range(len(labels) + 1), [*labels.values(), "No feasible arm"])
    axes[1].set_ylabel("Feasible E2E leader")
    axes[1].set_xlabel("Start of 60-second offered cohort (minutes)")
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Natural replay performance and absolute-SLO winner", x=.06, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, .065, 1, .94))
    evidence_note(fig, f"TRACE_ANALYSIS · Qwen3-8B · H200 × 4 · DFlash K15 · {data['qps']:.2f} offered req/s · WildChat EOS, static carry-over")
    save(fig, folder, "12_natural_architecture_ranks.png")

    load = data.get("natural_load_diagnosis") or {}
    if load.get("minute_samples"):
        sampled = load["minute_samples"]
        coefficient = next(r for r in load["correlations"] if r["width_s"] == 60)
        fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.5), sharey=True)
        x_values = ([r[2] / 1000 for r in sampled], [r[1] for r in sampled])
        x_labels = ("Offered input throughput (K tokens/s)", "Observed DP4 commit yield (tokens/round)")
        fits = ("offered_input_tokens_per_s_vs_e2e_gap", "yield_vs_e2e_gap")
        for axis, x, label, fit in zip(axes, x_values, x_labels, fits, strict=True):
            axis.scatter(x, [r[3] / 1000 for r in sampled], color=COLORS[0], alpha=.66, s=32)
            axis.axhline(0, color="#a1a9b5", linestyle=":", linewidth=1)
            axis.set_xlabel(label)
            if coefficient[fit] is not None:
                axis.set_title(f"Pearson r = {coefficient[fit]:.2f}", loc="left", fontsize=10)
            axis.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("PD minus DP E2E p95 (s)")
        fig.suptitle("Arrival pressure and yield against the measured E2E gap", x=.07, ha="left", fontsize=14)
        fig.tight_layout(rect=(0, .08, 1, .93))
        evidence_note(fig, f"TRACE_ANALYSIS · Qwen3-8B · H200 × 4 · DFlash K15 · Q{data['qps']:g} · WildChat EOS · 60 s")
        save(fig, folder, "12b_arrival_pressure_and_yield.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    items = [(int(k), v) for k, v in data["persistence"].items() if v["eligible_observation_windows"]]
    widths = [k for k, _ in items]
    axes[0].plot(widths, [max((s["duration_s"] for s in v["raw_rank_spells"]), default=0) for _, v in items],
                 marker="o", label="Longest raw winner spell", color=COLORS[0])
    axes[0].plot(widths, [max((s["duration_s"] for s in v["protected_win_spells"]), default=0) for _, v in items],
                 marker="s", label="Longest protected gain spell", color=COLORS[1])
    axes[0].set_xlabel("Window (s)")
    axes[0].set_ylabel("Observed spell duration (s)")
    axes[0].legend(frameon=False, fontsize=8)
    for i, (key, label) in enumerate(labels.items()):
        values = sorted(r["arms"][key]["carry"]["observed_last_completion_after_edge_s"] for r in records)
        axes[1].step(values, [(n + 1) / len(values) for n in range(len(values))], where="post", label=label, color=COLORS[i])
    axes[1].axvline(.721, color="#777777", linestyle=":", linewidth=1, label="Prior resident charges")
    axes[1].axvline(1.331, color="#777777", linestyle=":", linewidth=1)
    axes[1].set_xlabel("Observed drain debt at the cohort edge (s)")
    axes[1].set_ylabel("CDF")
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Winner persistence and outstanding work at boundaries", x=.055, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, .07, 1, .93))
    evidence_note(fig, f"TRACE_ANALYSIS · Qwen3-8B · H200 × 4 · DFlash K15 · WildChat natural EOS · Q{data['qps']:g} · prior two-H200 charges")
    save(fig, folder, "13_natural_persistence.png")

    available = [(int(k), r) for k, r in data["forecast_results"].items() if r["service_coverage"]]
    if not available:
        return
    fig, axis = plt.subplots(figsize=(9, 4.6))
    x = [k for k, _ in available]
    axis.plot(x, [100 * r["always_fixed_hits"] / r["service_coverage"] for _, r in available], color=COLORS[2],
              marker="s", label="Fixed calibrated reference")
    if data["best_static_reference"] != data["reference_epoch"]:
        axis.plot(x, [100 * r["best_static_hits"] / r["service_coverage"] for _, r in available], color="#6b7280",
                  marker="d", label="Best static over this trace")
    axis.plot(x, [100 * r["service_hits"] / r["service_coverage"] for _, r in available], color=COLORS[0],
              marker="o", label="Trailing measured service rates")
    shared = [(k, r) for k, r in available if r["shared_coverage"]]
    if shared:
        for field, color, label in (("service_on_shared", COLORS[0], "Service on common windows"),
                                    ("sd_on_shared", COLORS[1], "Service plus round yield on common windows")):
            axis.plot([k for k, _ in shared], [100 * r[field] / r["shared_coverage"] for _, r in shared], color=color,
                      marker="^", linewidth=1, linestyle="--", label=label)
    axis.set_xticks(x)
    axis.set_ylim(0, 103)
    axis.set_xlabel("Forecast window (s)")
    axis.set_ylabel("Match to feasible E2E leader (%)")
    axis.grid(axis="y", alpha=.2)
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("Decision value on mirrored static histories", loc="left")
    fig.tight_layout(rect=(0, .075, 1, 1))
    evidence_note(fig, f"TRACE_ANALYSIS · Qwen3-8B · H200 × 4 · DFlash K15 · WildChat time order · Q{data['qps']:g} · paired coverage in evidence table")
    save(fig, folder, "14_decision_value.png")


def natural_metrics(online, folder):
    cases = defaultdict(list)
    for arm in online:
        if arm["series"].startswith(("wild-long-", "docs-long-")) and arm["finished"] and arm["evidence"] == "MEASURED_ONLINE":
            cases[arm["name"]].append(arm)
    if not cases:
        return
    fig, axes = plt.subplots(1, len(cases), squeeze=False, figsize=(6.1 * len(cases), 4.9))
    for axis, (name, arms) in zip(axes[0], sorted(cases.items()), strict=True):
        for i, r in enumerate(arms):
            x, y = r["ttft_ms"]["p95"], r["positive_gap_ms"]["p99"]
            if x is None or y is None:
                continue
            qps = r["goodput"]
            axis.scatter(x / 1000, y, marker="o" if r["decode_fraction"] >= .95 else "x",
                         s=35 + 28 * qps, color=COLORS[i], label=f"{placement(r)} · {r['decoded_pass']}/{r['n']}")
        axis.set_xlabel("TTFT p95 (s)")
        axis.set_ylabel("Positive delivery gap p99 (ms)")
        axis.set_title(f"{name} · Q{arms[0]['qps']:.2f}", loc="left", fontsize=10)
        axis.grid(alpha=.18)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Long-context serving latency and decode protection", x=.06, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, .075, 1, .94))
    evidence_note(fig, "MEASURED_ONLINE · Qwen3-8B · H200 × 4 · DFlash K15 · natural EOS · marker area increases with joint goodput")
    save(fig, folder, "15_final_serving_metrics.png")


def verdict_table(analysis, folder):
    file = analysis / "verdicts.json"
    if not file.is_file():
        return
    rows = read(file)
    if not rows:
        return
    fig, axis = plt.subplots(figsize=(10.8, .51 * (len(rows) + 2)))
    axis.axis("off")
    table = axis.table(cellText=[[r["question"], r["verdict"], r["evidence"]] for r in rows],
                       colLabels=["Question", "Verdict", "Evidence"], loc="center", cellLoc="left",
                       colWidths=[.35, .43, .22])
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.4)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#c7ced6")
        cell.set_facecolor("#e1ecec" if row == 0 else "#f4f6f8" if row % 2 else "white")
    axis.set_title("Fixed-width architecture crossover verdicts", loc="left", fontsize=14)
    fig.tight_layout()
    save(fig, folder, "16_verdicts.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    observations = read(args.analysis / "observations.json")
    profiles = calibration_profiles(observations)
    if profiles:
        histograms(profiles, args.out)
        contexts(profiles, args.out)
        generation_depth(profiles, args.out)
    service(read(args.analysis / "stage_capacity.json"), args.out)
    replay_panels(args.analysis, args.out)
    replay_panels(args.analysis, args.out, "live-legacy")
    engine_stalls(observations, args.out)
    natural_yield(observations, args.out)
    natural_decisions(args.analysis, args.out)
    if (online := args.analysis / "online.json").is_file():
        arms = read(online)["arms"]
        screen(arms, args.out)
        phase_diagram(arms, args.out)
        scale_boundary(arms, args.out)
        matched_contrast(arms, args.out)
        natural_metrics(arms, args.out)
    verdict_table(args.analysis, args.out)


if __name__ == "__main__":
    main()
