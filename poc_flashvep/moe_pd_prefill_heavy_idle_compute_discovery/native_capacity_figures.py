"""Plot the physical stage references, clean operating grid, and shared-time SM activity."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from .motivation import CAPACITY, case_fields, native, read_case, summarize_decode


P_COLOR = "#26768a"
D_COLOR = "#af552e"
PASS = "#233b47"
FAIL = "#b94745"
INPUTS = (4096, 8192, 16384, 24576, 32752, None)
OUTPUTS = (16, 32, 64, 128)
SM_CASE = "pd-observer/online/main_16k_clean_before"


def load_case(root, path):
    original = read_case(root, path)
    row = case_fields(original, [], None)
    if row["evidence"] != "MEASURED_ONLINE" or not row["complete_contract"]:
        raise ValueError(f"Expected a clean and complete-cohort receipt in {path}")
    return row


def stage_data(root):
    prefill = []
    for path in sorted(root.glob("pcal-b*/online/*/run.json")):
        row = load_case(root, path)
        if row["mode"] != "prefill" or row["failed"]:
            raise ValueError(f"Unqualified P-only cell: {path}")
        requests = native.read_jsonl(path.with_name("requests.jsonl"))
        prefill.append({"case": row["path"], "input_lengths": row["inputs"],
                        "median_input": median(x["input"] for x in requests), "count": row["count"],
                        "batch_tokens": row["batch_tokens"], "offered_qps": row["qps"],
                        "input_tokens_per_s": row["prompt_tokens_per_s"], "finite_request_rate": row["request_throughput"],
                        "max_sampled_capacity_wait": row["p_capacity_wait"]["max"], "raw_receipts": row["raw_receipts"]})
    path = root / "pd-sweep/online/d16k_decode_calibration.json"
    decode = summarize_decode(root, path)
    for row in decode:
        if row["transferred_prompt_tokens"] != row["decoded"] * 16384 or row["outputs"] != [64]:
            raise ValueError("D calibration changed its imported KV or Fixed64 contract")
        row["finite_slo_qualified_request_rate"] = row["finite_request_rate"] * row["qualified"] / row["decoded"]
    return {"prefill": prefill, "decode": decode}


def sweep_data(root):
    clean, excluded = [], []
    for path in sorted(root.glob("pd-sweep/online/*/run.json")):
        row = case_fields(read_case(root, path), [], None)
        if row["evidence"] != "MEASURED_ONLINE":
            excluded.append({"case": row["path"], "evidence": row["evidence"]})
            continue
        output, = row["output_contract"]
        size = row["inputs"][0] if len(row["inputs"]) == 1 else None
        if (row["mode"] != "pd" or not row["complete_contract"] or size not in INPUTS or output not in OUTPUTS
                or row["sm_util_pct"]["P"] is None or row["sm_util_pct"]["D"] is None):
            raise ValueError(f"Unexpected clean PD cell: {path}")
        clean.append({"case": row["path"], "input": size, "observed_inputs": row["inputs"], "output": output,
                      "offered_qps": row["qps"], "realized_arrival_qps": row["realized_arrival_qps"],
                      "count": row["count"], "decode_slo_ok": row["decode_slo_ok"], "completed": row["ok"],
                      "ttft_p95_ms": row["ttft_ms_p95"], "joint_goodput_req_s": row["goodput"],
                      "sm_activity_pct": row["sm_util_pct"], "raw_receipts": row["raw_receipts"]})
    return {"clean": clean, "excluded_instrumented": excluded}


def sm_data(root):
    base = root / SM_CASE
    row = load_case(root, base / "run.json")
    if row["count"] != 128 or row["qps"] != 3.215 or row["inputs"] != [16384] or row["output_contract"] != [16]:
        raise ValueError("The shared-time source changed its frozen workload")
    start, end = row["central_roi_mono"]
    raw = (base / "gpu.jsonl", base / "queues.jsonl", base / "run.json", base / "requests.jsonl")
    role_receipts = {role: base.parent / f"{role}0_command.json" for role in ("P", "D")}
    roles = {native.read_json(path)["physical"]: role for role, path in role_receipts.items()}
    segments = {role: [] for role in roles.values()}
    for sample in native.read_jsonl(raw[0]):
        if "sm_util_pct" not in sample:
            continue
        lo, hi = max(start, sample["begin_s"]), min(end, sample["end_s"])
        if lo < hi and sample["uuid"] in roles:
            segments[roles[sample["uuid"]]].append((lo - start, hi - start, sample["sm_util_pct"]))
    coverage = {role: sum(hi - lo for lo, hi, _ in spans) for role, spans in segments.items()}
    means = {role: sum((hi-lo) * value for lo, hi, value in spans) / coverage[role] for role, spans in segments.items()}
    if any(abs(means[role] - row["sm_util_pct"][role]) > 1e-8 for role in means):
        raise ValueError("SM means differ from the existing central-ROI reducer")
    waiting = {role: [] for role in roles.values()}
    for sample in native.read_jsonl(raw[1]):
        role = sample["rank"].removesuffix("0")
        if role in waiting and start <= sample["s"] <= end and CAPACITY in sample:
            waiting[role].append((sample["s"] - start, sample[CAPACITY]))
    return {"case": row["path"], "offered_qps": row["qps"], "count": row["count"], "decode_slo_ok": row["decode_slo_ok"],
            "roi_mono_s": [start, end], "roi_duration_s": end - start, "samples": segments,
            "sample_coverage_s": coverage, "weighted_sm_activity_pct": means, "sampled_capacity_wait": waiting,
            "receipts": {str(path.relative_to(root)): native.receipt(path) for path in (*raw, *role_receipts.values())}}


def add_note(fig, text):
    fig.supxlabel(text, fontsize=8, color="#4a5a62", x=.02, ha="left")


def stage_figure(plt, data):
    fig, (p, d, tails) = plt.subplots(1, 3, figsize=(11.8, 4.05), layout="constrained")
    fig.suptitle("Qwen3-30B-A3B · Native stage references on H200", fontsize=13, fontweight="bold")
    fixed = [row for row in data["prefill"] if len(row["input_lengths"]) == 1]
    for budget, color in ((8192, "#799eaa"), (16384, P_COLOR)):
        group = sorted((row for row in fixed if row["batch_tokens"] == budget), key=lambda row: row["median_input"])
        x = [row["median_input"] / 1024 for row in group]
        y = [row["input_tokens_per_s"] / 1000 for row in group]
        p.plot(x, y, color=color, label=f"B{budget:,}", linewidth=1.45)
        for xx, yy, row in zip(x, y, group, strict=True):
            fill = "white" if row["max_sampled_capacity_wait"] == 0 else color
            p.plot(xx, yy, marker="o", color=color, markerfacecolor=fill, markersize=5)
    for row in data["prefill"]:
        if len(row["input_lengths"]) > 1:
            p.plot(row["median_input"] / 1024, row["input_tokens_per_s"] / 1000, "D", color="#65568b",
                   label="Verbatim · B16,384", markersize=5)
    p.set(xlabel="Input tokens (Ki tokens)", ylabel="Input tokens/s (thousands)", title="P only · 24 requests per cell")
    p.set_xticks([4, 8, 16, 24, 32])
    p.legend(loc="upper right", frameon=False, fontsize=8)

    decode = sorted(data["decode"], key=lambda row: row["batch"])
    batch = [row["batch"] for row in decode]
    d.plot(batch, [row["finite_request_rate"] for row in decode], "o-", linewidth=1.5, color=D_COLOR,
           label="Completed")
    qualified = [row["finite_slo_qualified_request_rate"] for row in decode]
    d.plot(batch, qualified, "s--", linewidth=1.4, color=PASS, markersize=4, label="Decode SLO met")
    for x, y, row in zip(batch, qualified, decode, strict=True):
        d.annotate(f"{row['qualified']}/{row['decoded']}", (x, y), xytext=(0, -12), textcoords="offset points",
                   ha="center", fontsize=8)
    d.set(xlabel="Submitted batch", ylabel="Requests/s", title="D · Physical 16K KV import, Fixed64", ylim=(1.5, 6))
    d.legend(loc="upper left", frameon=False, fontsize=8)
    tails.plot(batch, [row["tpot_p95_ms"] for row in decode], "o-", color=P_COLOR, label="TPOT p95")
    tails.plot(batch, [row["itl_p99_ms"] for row in decode], "s-", color=D_COLOR, label="Pooled ITL p99")
    tails.axhspan(33, 34, color="#dedbd7", alpha=0.9, label="TPOT / each ITL SLO")
    tails.set(xlabel="Submitted batch", ylabel="Milliseconds", title="D · Decode tails", ylim=(0, 37))
    tails.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in (d, tails):
        ax.set_xscale("log", base=2)
        ax.set_xticks(batch, labels=batch)
    for ax in (p, d, tails):
        ax.grid(axis="y", alpha=.20)
    add_note(fig, "Finite cohorts. P hollow marker = no sampled capacity wait. D timing includes KV import and decode after P preparation.")
    return fig


def sweep_figure(plt, data):
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.markers import MarkerStyle

    fig = plt.figure(figsize=(12.2, 5.55), layout="constrained")
    layout = fig.add_gridspec(3, 2, width_ratios=(1.7, 1.0))
    axes = {OUTPUTS[0]: fig.add_subplot(layout[:, 0])}
    axes.update({output: fig.add_subplot(layout[index, 1]) for index, output in enumerate(OUTPUTS[1:])})
    norm = Normalize(0, 100)
    palette = plt.get_cmap("viridis")
    limits = (.59, 20)
    ticks = (0.7, 1, 2, 4, 8, 16)
    fig.suptitle("Native MoE PD · Clean measured grid", fontsize=13, fontweight="bold")
    grid = defaultdict(list)
    for row in data["clean"]:
        grid[(row["output"], row["input"], row["offered_qps"])].append(row)
    for (output, length, rate), rows in grid.items():
        ax = axes[output]
        center = INPUTS.index(length) if output == 16 else 0
        for index, row in enumerate(rows):
            y = center + (index - (len(rows) - 1) / 2) * .27
            edge = PASS if row["decode_slo_ok"] >= .95 * row["count"] else FAIL
            for role, half in (("P", "left"), ("D", "right")):
                ax.plot(rate, y, linestyle="none", marker=MarkerStyle("o", fillstyle=half), markersize=11,
                        markerfacecolor=palette(norm(row["sm_activity_pct"][role])), markerfacecoloralt="none",
                        markeredgecolor="none")
            ax.plot(rate, y, linestyle="none", marker="o", markersize=11, markerfacecolor="none",
                    markeredgecolor=edge, markeredgewidth=1.55)
            if output != 16:
                ax.annotate(f"{rate:g} req/s · P {row['sm_activity_pct']['P']:.1f}% / D {row['sm_activity_pct']['D']:.1f}%"
                            f"\nDecode {row['decode_slo_ok']}/{row['count']}", (rate, y), xytext=(10, 0),
                            textcoords="offset points", fontsize=8, va="center")
    for output, ax in axes.items():
        ax.set(xscale="log", xlim=limits, title=f"Fixed {output} output tokens", xlabel="Offered requests/s")
        ax.set_xticks(ticks, labels=[str(value) for value in ticks])
        ax.grid(axis="x", which="major", alpha=.23)
        if output == 16:
            ax.set(ylim=(len(INPUTS) - .4, -.58), yticks=range(len(INPUTS)),
                   yticklabels=[f"{length:,}" if length else "Verbatim varied" for length in INPUTS], ylabel="Input tokens")
            ax.grid(axis="y", alpha=.15)
        else:
            ax.set(ylim=(-.55, .55), yticks=[0], yticklabels=["16,384"])
    markers = [Line2D([], [], color=edge, marker="o", fillstyle="none", linestyle="none", markeredgewidth=1.5, label=label)
               for edge, label in ((PASS, "Decode SLO ≥95%"), (FAIL, "Decode SLO <95%"))]
    axes[16].legend(handles=markers, loc="lower right", frameon=False, fontsize=8)
    color = plt.cm.ScalarMappable(norm=norm, cmap=palette)
    fig.colorbar(color, ax=list(axes.values()), label="NVML SM activity (%) · left P, right D", shrink=.76)
    add_note(fig, "Each marker is one clean cohort. The two 8K smoke/AA cohorts at 3.924 req/s are offset vertically. Blank combinations were not tested.")
    return fig


def timeline_figure(plt, data):
    fig, (sm, waiting) = plt.subplots(2, 1, figsize=(10.2, 4.85), layout="constrained", sharex=True,
                                      gridspec_kw={"height_ratios": (2.7, 1)})
    fig.suptitle("Native 1P/1D · 16K input / Fixed16 · N128 · 3.215 req/s", fontsize=13, fontweight="bold")
    for role, color in (("P", P_COLOR), ("D", D_COLOR)):
        windows = data["samples"][role]
        x0, x1, values = zip(*windows, strict=True)
        avg = data["weighted_sm_activity_pct"][role]
        sm.hlines(values, x0, x1, color=color, linewidth=1.55, label=f"{role} · time-weighted {avg:.1f}%")
        if data["sampled_capacity_wait"][role]:
            x, y = zip(*data["sampled_capacity_wait"][role], strict=True)
            waiting.plot(x, y, linestyle="none", marker=".", color=color, markersize=4, label=role)
    sm.set(ylabel="NVML SM activity (%)", ylim=(-2, 103), xlim=(0, data["roi_duration_s"]))
    sm.legend(loc="center right", ncol=2, frameon=False, fontsize=8)
    waiting.set(xlabel="Seconds in shared central arrival window", ylabel="Capacity wait\n(requests)")
    waiting.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    for ax in (sm, waiting):
        ax.grid(axis="y", alpha=.20)
    add_note(fig, "Clean run. Horizontal spans are actual GPM sampling intervals. D met the absolute Decode SLO on "
                  f"{data['decode_slo_ok']}/{data['count']} requests.")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {"capacity": stage_data(args.raw_root), "sweep": sweep_data(args.raw_root), "sm_timeline": sm_data(args.raw_root)}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "figure.facecolor": "white", "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "native-moe-capacity-v1"})
    args.out.mkdir(parents=True, exist_ok=True)
    for name, figure, key in (("native_stage_capacity", stage_figure, "capacity"),
                              ("native_pd_full_operating_grid", sweep_figure, "sweep"),
                              ("native_pd_shared_sm_timeline", timeline_figure, "sm_timeline")):
        fig = figure(plt, data[key])
        fig.savefig(args.out / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)
    (args.out / "native_capacity_figure_data.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
