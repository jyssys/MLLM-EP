"""Render scientific figures from measured records and explicitly labelled screens."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .analyze import rows


COLORS = {
    "target_prefill": "#204e83", "draft_prefill": "#dc773c", "early_propose": "#a74283",
    "peer_target_kv": "#a48b27", "draft_propose": "#df9259", "verify": "#47836a", "ar_step": "#4677af",
    "target_processor": "#a5cadc", "target_vision": "#345d82", "embedding_handoff": "#b69f4d",
    "target_lm_prefill": "#207474", "draft_processor": "#efc1a1", "draft_vision": "#dc773c",
    "draft_lm_prefill": "#a74283", "target_kv_handoff": "#916f3d",
}
METHODS = {"ordinary": "Ordinary", "early_prefill": "Early prefill", "early_tokens": "Early tokens",
           "early_once": "One-shot early"}


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def timeline_figure(path, output, visual=False):
    data = [r for r in rows(path) if r["kind"] == "request"]
    field = "arm" if visual else "mode"
    alternatives = ("full_late", "text_early") if visual else ("ordinary", "early_once")
    reference = next(r for r in data if r[field] == "native")
    matched = [r for r in data if r["request_id"] == reference["request_id"] and r.get("block", 4) == 4]
    selected = [reference, *(next(r for r in matched if r[field] == name) for name in alternatives)]
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 5.4), layout="constrained")
    legend = {}
    upper = max(row["e2e_ms"] for row in selected) * 1.02
    for ax, row in zip(axes, selected, strict=True):
        first = row["start_ns"]
        lanes = sorted({e["device"] for e in row["events"]}, key=lambda val: (isinstance(val, str), str(val)))
        for e in row["events"]:
            color = COLORS.get(e["name"], "#89939e")
            line = lanes.index(e["device"])
            is_cpu = e["device"] == "cpu"
            offset = .23 if is_cpu and e["name"].startswith("draft") else 0
            ax.broken_barh([((e["start_ns"] - first) / 1e6, (e["end_ns"] - e["start_ns"]) / 1e6)],
                           (line + offset - .29, .34 if is_cpu else .58), facecolors=color)
            legend[e["name"]] = color
        stage = {0: "Encoder", 1: "Prefill", 2: "Decode"} if visual else {0: "Prefill", 1: "Decode"}
        ax.set_yticks(range(len(lanes)), [f"{stage[x]} GPU" if isinstance(x, int) else "Host" for x in lanes])
        ax.invert_yaxis()
        ax.axvline((row["first_ns"] - first) / 1e6, color="#0b2027", lw=1, linestyle="--")
        ax.set(xlim=(0, upper), xlabel="Elapsed wall time (ms)")
        ax.set_title(METHODS.get(row[field], row[field].replace("_", " ").title()), loc="left")
    fig.legend([Patch(facecolor=c) for c in legend.values()], [n.replace("_", " ") for n in legend],
               ncol=4, loc="outside lower center", fontsize=7)
    fig.suptitle("Measured host timeline bounded by CUDA completion")
    save(fig, output)


def dense_figures(data, out):
    entries = data["arms"]
    traces = sorted({r["trace"] for r in entries})
    lookup = {(r["trace"], r["mode"], r["block"]): r for r in entries}
    path = "16384x16-n24.json"
    chosen = [lookup[path, mode, 0 if mode == "native" else 4] for mode in ("native", *METHODS)
              if (path, mode, 0 if mode == "native" else 4) in lookup]
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    bottom = [0.] * len(chosen)
    for name in ("target_prefill", "draft_prefill", "early_propose", "peer_target_kv", "draft_propose", "verify", "ar_step"):
        values = [r["event_intervals_ms"][name]["p50"] for r in chosen]
        ax.bar(range(len(chosen)), values, bottom=bottom, color=COLORS[name], label=name.replace("_", " "))
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]
    ax.set_xticks(range(len(chosen)), [METHODS.get(r["mode"], r["mode"].title()) for r in chosen])
    ax.set(ylabel="Median sum of CUDA intervals (ms)", title="16K / Fixed16 stage costs on their own GPU clocks")
    ax.legend(ncol=3, fontsize=8)
    save(fig, out / "02_pd_stage_cost.png")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for mode, label in METHODS.items():
        samples = [lookup.get((trace, mode, 4)) for trace in traces]
        axes[0].plot(range(len(traces)), [100 * r["acceptance"] if r and r["acceptance"] is not None else None
                                         for r in samples], "-o", label=label)
        axes[1].plot(range(len(traces)), [r["paired_e2e_change_percent"]["p50"] if r else None for r in samples],
                     "-o", label=label)
    for ax in axes:
        ax.set_xticks(range(len(traces)), [t.split("-")[0].replace("x", " / ") for t in traces], rotation=20)
        ax.set_xlabel("Input tokens / output budget")
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("Accepted proposals (%)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("Paired physical E2E median change vs. AR (%)")
    axes[1].axhline(0, color="#262626", lw=.8)
    axes[1].axhline(-10, color="#47836a", lw=.8, linestyle="--")
    save(fig, out / "03_pd_acceptance_and_e2e.png")


def online_figures(data, dense, out):
    names = {"campaign-native": "AR V2", "campaign-native-packed": "AR V1 packed",
             "campaign-native-spec": "Explicit draft", "campaign-native-eagle": "EAGLE3",
             "campaign-native-ngram": "N-gram", "campaign-native-ngram-packed": "N-gram V1 packed",
             "campaign-native-eagle-v1": "EAGLE3 V1", "campaign-aggregate": "DP2"}
    records = [r for r in data if r["epoch"] in names and "prime" not in r["name"]]
    candidate_names = {"cap_control_long": "V1 cap1 control", "early_cap_long": "First block",
                       "fifo_long": "V1 matched FIFO", "adaptive_long": "FIFO + first block",
                       "cap_control_short": "V1 cap1 control", "early_cap_short": "First block",
                       "fifo_short": "V1 matched FIFO"}
    candidate_records = [r for r in data if r["epoch"] == "campaign-early-confirm" and r["name"] in candidate_names]
    if not records:
        return
    for metric, pct, label, suffix in (("tpot_ms", "p95", "TPOT p95", "tpot"),
                                        ("positive_delivery_chunk_gap_ms", "p99", "Delivery-chunk gap p99", "chunk")):
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), layout="constrained")
        cases = {
            "short_near": ("16K / Fixed16 · 1.85 QPS", "short"),
            "short_high": ("16K / Fixed16 · 2.60 QPS", None),
            "long_near": ("16K / Fixed128 · 1.85 QPS", "long"),
        }
        for ax, (case, (title, candidate_suffix)) in zip(axes, cases.items(), strict=True):
            for r in records:
                if case in r["name"] and r["completed"] == r["n"] and r[metric][pct] is not None:
                    method = names[r["epoch"]] + (" + FIFO" if r["name"].startswith("fifo_") else "")
                    ax.scatter(r["ttft_ms"]["p95"] / 1000, r[metric][pct], label=method, s=32)
            if candidate_suffix:
                for r in candidate_records:
                    if (r["name"].endswith(candidate_suffix) and r["completed"] == r["n"] and
                            r[metric][pct] is not None):
                        ax.scatter(r["ttft_ms"]["p95"] / 1000, r[metric][pct], label=candidate_names[r["name"]],
                                   marker="D", s=28)
            ax.set(xlabel="TTFT p95 from arrival (s)", ylabel=f"{label} (ms)", title=title,
                   xscale="log", yscale="log")
            ax.grid(alpha=.25)
            ax.legend(fontsize=7)
        fig.suptitle("Open-loop controls and first-block candidate on two H200s")
        save(fig, out / f"05_pd_online_pareto_{suffix}.png")
    packed = "campaign-native-packed" if any(r["epoch"] == "campaign-native-packed" for r in records) else "campaign-native"
    ar = {r["name"]: r for r in records if r["epoch"] == packed}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    paired = [(name.removeprefix("fifo_"), r) for name, r in ar.items() if name.startswith("fifo_")]
    axes[0].barh([n.removesuffix("_ar").replace("_", " ") for n, _ in paired],
                 [100 * (r["e2e_ms"]["p95"] / ar[n]["e2e_ms"]["p95"] - 1) for n, r in paired])
    one_shot = [r for r in dense["arms"] if r["mode"] == "early_once" and r["block"] == 4]
    axes[1].barh([r["trace"].split("-")[0] for r in one_shot],
                 [r["paired_e2e_change_percent"]["p50"] for r in one_shot], color=COLORS["early_propose"])
    axes[0].set_title("Online FIFO vs. same-runtime Native PD, E2E p95")
    axes[1].set_title("Physical one-shot vs. AR, matched median E2E")
    for ax in axes:
        ax.set_xlabel("Change within this contract (%)")
        ax.axvline(0, color="black", lw=.8)
    save(fig, out / "04_pd_mechanism_screens.png")
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    for r in ar.values():
        if not r["name"].startswith("fifo_"):
            histogram = r["d_http_gaps_ge_ms"]
            ax.plot(list(map(float, histogram)), list(histogram.values()), "-o",
                    label=r["name"].removesuffix("_ar").replace("_", " "))
    for r in records:
        if r["epoch"] == "campaign-native-ngram-packed" and r["name"] == "long_near_ngram":
            histogram = r["d_http_gaps_ge_ms"]
            ax.plot(list(map(float, histogram)), list(histogram.values()), "--s", label="long near, N-gram")
    ax.set(xlabel="Required uninterrupted quantum (ms)", ylabel="HTTP-request-free gap count",
           title="Native D proxy availability in central arrivals")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    save(fig, out / "06_pd_idle_budget.png")


def loop_figures(data, out):
    probes = data["example_planes"]
    example = probes[len(probes) // 2]
    recurrences = [r["recurrence"] for r in example]
    fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
    ax.plot(recurrences, [r["key_cosine"] for r in example], "-o", label="K")
    ax.plot(recurrences, [r["value_cosine"] for r in example], "-o", label="V")
    ax.set(xlabel="Recurrence", ylabel="Position-wise cosine", title="Huginn KV relative to the last recurrence")
    ax.set_ylim(-.1, 1.1)
    ax.legend()
    save(fig, out / "07_huginn_planes.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, length in zip(axes, (1024, 2048), strict=True):
        for r in data["arms"]:
            if r["input"] == length:
                label = r["arm"] + (f" W{r['window']}" if r["arm"] in ("L2", "L3") else "")
                ax.scatter(r["kv_reserved_bytes"]["p50"] / 2**30, r["e2e_ms"]["p50"] / 1000, s=38, label=label)
        ax.set(xlabel="Reserved KV (GiB)", ylabel="Physical median E2E (s)", title=f"{length} / Fixed16")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    save(fig, out / "08_huginn_composition.png")


def visual_figures(data, out):
    selected = [r for r in data["arms"] if r["manifest"] == "natural_very_long_n24.json" and r["arm"].endswith("_early")]
    if not selected:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    names = [r["arm"].removesuffix("_early") for r in selected]
    axes[0].bar(names, [100 * (r["acceptance"] or 0) for r in selected], color="#207474")
    axes[0].set_ylabel("Accepted proposal tokens (%)")
    axes[1].bar(names, [sum(r["event_intervals_ms"][name]["p50"] for name in
                            ("draft_processor", "draft_vision", "draft_lm_prefill")) for r in selected], color="#dc773c")
    axes[1].set_ylabel("Sum of draft preparation medians (ms)")
    fig.suptitle("Physical EPD on unmodified very-long document targets")
    save(fig, out / "09_visual_cost_and_acceptance.png")


def visual_ablation(data, out):
    chosen = {"native": "AR", "reduced_once_drop": "Reduced draft, discard", "reduced_once": "Reduced draft, verify",
              "same_text_once_drop": "Same-model text, discard", "same_text_once": "Same-model text, verify"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), layout="constrained")
    for ax, prefix in zip(axes, ("main400_mix", "natural_very_long"), strict=True):
        records = [r for arm in chosen for r in data["arms"] if r["manifest"].startswith(prefix) and r["arm"] == arm]
        ax.barh([chosen[r["arm"]] for r in records], [r["e2e_ms"]["p50"] for r in records],
                color=["#507782" if r["arm"].endswith("_drop") else "#bd6837" if r["arm"] != "native" else "#234a75"
                       for r in records])
        ax.invert_yaxis()
        ax.set(xlabel="Physical E2E median (ms)", title="Mixed source" if prefix.startswith("main") else "Very-long documents")
        ax.grid(axis="x", alpha=.25)
    fig.suptitle("Shape-warmed and interleaved visual first-block control")
    save(fig, out / "10b_visual_proposal_ablation.png")


def policy_ablation(data, out):
    confirm = {r["name"]: r for r in data if r["epoch"] == "campaign-early-confirm"}
    held_out = {r["name"]: r for r in data if r["epoch"] == "campaign-early-quality"}
    comparable = {"cap_control_long": "Native cap1", "early_cap_long": "Early only", "fifo_long": "FIFO only",
                  "adaptive_long": "FIFO + early"}
    records = [confirm[name] for name in comparable if name in confirm]
    if len(records) != len(comparable):
        return
    labels = [comparable[r["name"]] for r in records]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    axes[0].bar(labels, [r["e2e_ms"]["p95"] / 1000 for r in records], color="#204e83")
    axes[0].set_title("16K / Fixed128 · matched four-way ablation")
    axes[0].set_ylabel("E2E p95 (s)")
    axes[0].tick_params(axis="x", labelrotation=15)
    comparisons = [
        ("Fixed64 N128", confirm, "medium"), ("Fixed128 N128", confirm, "long"),
        ("Controlled EOS N128", confirm, "natural"), ("Original EOS N64", held_out, "verbatim"),
    ]
    deltas = []
    for label, source, suffix in comparisons:
        control, adaptive = source.get(f"fifo_{suffix}"), source.get(f"adaptive_{suffix}")
        if control and adaptive:
            deltas.append((label, 100 * (adaptive["e2e_ms"]["p95"] / control["e2e_ms"]["p95"] - 1)))
    axes[1].barh([label for label, _ in deltas], [delta for _, delta in deltas], color="#47836a")
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="black", lw=.8)
    axes[1].axvline(-10, color="#8a3f30", lw=.8, linestyle="--", label="Promotion floor")
    axes[1].set(xlabel="E2E p95 change from matched FIFO (%)", title="Increment from adaptive early drafting")
    axes[1].legend(fontsize=8)
    fig.suptitle("Open-loop deflection and first-block ablation on the same Decode GPU")
    save(fig, out / "11_policy_ablation.png")


def verdict_figure(path, out):
    evaluations = json.loads(path.read_text())
    headings = ["Track", "Evidence", "Decision"]
    matrix = [[row["track"], row["evidence"], row["verdict"]] for row in evaluations]
    fig, ax = plt.subplots(figsize=(10.8, 2.4), layout="constrained")
    ax.axis("off")
    table = ax.table(cellText=matrix, colLabels=headings, cellLoc="left", colLoc="left",
                     colWidths=[.33, .29, .38], loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 2.2)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#1e4265" if row == 0 else "#ecf1f6" if row % 2 else "#f8f9fa")
        if row == 0:
            cell.get_text().set_color("white")
    ax.set_title("Promotion decisions for the three tested mechanisms", loc="left", pad=8)
    save(fig, out / "12_verdict_matrix.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--dense-raw", type=Path, required=True)
    parser.add_argument("--visual-raw", type=Path)
    parser.add_argument("--verdict", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    dense = data["dense"][args.dense_raw.parent.name]
    timeline_figure(args.dense_raw, args.out / "01_pd_timeline.png")
    dense_figures(dense, args.out)
    online_figures(data.get("online", []), dense, args.out)
    policy_ablation(data.get("online", []), args.out)
    if data.get("loop"):
        loop_figures(data["loop"], args.out)
    if args.visual_raw:
        timeline_figure(args.visual_raw, args.out / "10_visual_timeline.png", visual=True)
        visual_figures(data["visual"][args.visual_raw.parent.name], args.out)
    if "campaign-visual-ablation" in data["visual"]:
        visual_ablation(data["visual"]["campaign-visual-ablation"], args.out)
    if args.verdict:
        verdict_figure(args.verdict, args.out)


if __name__ == "__main__":
    main()
