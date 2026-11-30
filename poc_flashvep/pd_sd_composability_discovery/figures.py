"""Render the measured factorial comparisons and stage evidence."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import rows, stage_path, success


METHODS = ("ar", "eagle3", "dflash")
NAMES = {"ar": "AR", "eagle3": "EAGLE3", "dflash": "DFlash", "pd": "PD", "dp": "Agg"}
BLUE, GREEN, ORANGE, PURPLE, GRAY = ("#315e88", "#2e7b68", "#c47942", "#744685", "#758b95")
COLORS = dict(zip(METHODS, (BLUE, GREEN, ORANGE), strict=True))
KEY = "l16-o128-medium"
SHORT = "l4-o256-medium"
CASE_LABELS = {KEY: "16K / Fixed128", SHORT: "4K / Fixed256"}


def finish(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panels(count=2, extent=(10, 4.1)):
    return plt.subplots(1, count, figsize=extent, layout="constrained", squeeze=False)


def arms(data, case=KEY, family="dense", suite="main"):
    records = {(r["mode"], r["method"]): r for r in data["cohorts"]
               if r["model"] == family and r["suite"] == suite and r["name"] == case}
    return [records[k] for k in ((arch, method) for arch in ("dp", "pd") for method in METHODS) if k in records]


def label(arm):
    return f'{NAMES[arm["mode"]]} {NAMES[arm["method"]]}'


def relative(data, family="dense", suite=None):
    return [r for r in data["factorial"] if r["model"] == family and (suite is None or r["suite"] == suite)]


def first_charts(data, out):
    selected = arms(data)
    if selected:
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.3), layout="constrained")
        measurements = (
            ("TTFT p95 (s)", lambda r: r["ttft_ms"]["p95"] / 1000),
            ("TPOT p95 (ms)", lambda r: r["tpot_ms"]["p95"]),
            ("Positive gap p99 (ms)", lambda r: r["positive_gap_ms"]["p99"]),
            ("E2E p95 (s)", lambda r: r["e2e_ms"]["p95"] / 1000),
            ("Joint goodput (req/s)", lambda r: r["goodput"]),
            ("Absolute Decode SLO (%)", lambda r: 100 * r["decoded_pass"] / r["n"]),
        )
        complete = [r for r in selected if r["completed"] and r["tpot_ms"]["p95"] is not None]
        for ax, (name, metric) in zip(axes.flat, measurements, strict=True):
            ax.bar([label(r) for r in complete], [metric(r) for r in complete],
                   color=[COLORS[r["method"]] for r in complete])
            ax.set(ylabel=name)
            ax.tick_params(axis="x", rotation=26)
            ax.grid(axis="y", alpha=.20)
        fig.suptitle("Dense controlled factorial · same 16K/128 trace and 1.85 QPS")
        finish(fig, out / "01_factorial_performance.png")

    records = [r for r in relative(data, suite="main") if r["case"] == KEY]
    if records:
        for nr, reference, title, keys in (
            (2, "independent_effects", "Independent acceleration on the same requests", ("pd_given_ar", "sd_given_agg")),
            (3, "composition_retention", "PD acceleration retention and uncertainty", ("retention",)),
        ):
            fig, axes = panels()
            for ax, metric in zip(axes[0], ("tpot", "e2e"), strict=True):
                for i, arm in enumerate(records):
                    if metric not in arm["port_effects"]:
                        continue
                    est = arm["port_effects"][metric]
                    for offset, key in enumerate(keys):
                        text = {"pd_given_ar": "PD given AR", "sd_given_agg": "SD given Agg", "retention": "SD retention"}[key]
                        ax.bar(i + .31 * offset, est[key], width=.29, color=COLORS[arm["method"]],
                               alpha=1 if offset == 0 else .55, label=text if i == 0 else None)
                    ci = arm["paired_retention_ci95"].get(metric)
                    if nr == 3 and ci:
                        ax.plot([i, i], ci, color="black", lw=1.6)
                ax.axhline(1, ls="--", color="black", lw=.8)
                ax.set_xticks(range(len(records)), [NAMES[r["method"]] for r in records])
                ax.set(ylabel=f"{metric.upper()} ratio")
                ax.legend(fontsize=8)
            fig.suptitle(title)
            finish(fig, out / f"{nr:02d}_{reference}.png")


def operating_regions(data, out):
    tracked = [r for r in relative(data) if r["suite"] in ("main", "grid")]
    if not tracked:
        return
    fig, axes = panels(3, (13, 4.1))
    for ax, prefix in zip(axes[0, :2], ("l16-o", "l4-o"), strict=True):
        for method in METHODS[1:]:
            cases = sorted((r for r in tracked if r["case"].startswith(prefix) and r["case"].endswith("medium")
                            and r["method"] == method and "e2e" in r["port_effects"]),
                           key=lambda r: int(r["case"].split("-")[1][1:]))
            ax.plot([int(r["case"].split("-")[1][1:]) for r in cases],
                    [r["port_effects"]["e2e"]["retention"] for r in cases], "-o",
                    label=NAMES[method], color=COLORS[method])
        ax.axhline(1, ls="--", color=GRAY)
        ax.set(xlabel="Fixed output tokens", ylabel="E2E acceleration retention",
               title="16K input at 1.85 QPS" if prefix == "l16-o" else "4K input at fixed middle QPS")
        ax.legend()
    for method in METHODS[1:]:
        source = sorted((r for r in tracked if r["qps"] == 1.85 and "-o128-" in r["case"] and r["method"] == method
                         and "e2e" in r["port_effects"]), key=lambda r: int(r["case"].split("-")[0][1:]))
        axes[0, 2].plot([int(r["case"].split("-")[0][1:]) for r in source],
                        [r["port_effects"]["e2e"]["retention"] for r in source], "-o",
                        color=COLORS[method], label=NAMES[method])
    axes[0, 2].axhline(1, ls="--", color=GRAY)
    axes[0, 2].set(xlabel="Input context (Ki tokens)", ylabel="E2E acceleration retention", title="Fixed128 at 1.85 QPS")
    axes[0, 2].legend()
    fig.suptitle("Length dependence under paired offered rates")
    finish(fig, out / "04_length_retention.png")
    fig, axes = panels()
    for ax, prefix in zip(axes[0], ("l16-o128", "l16-o16"), strict=True):
        for method in METHODS[1:]:
            cases = sorted((r for r in tracked if r["case"].startswith(prefix) and r["method"] == method
                            and "e2e" in r["port_effects"]), key=lambda r: r["qps"])
            ax.plot([r["qps"] for r in cases], [r["port_effects"]["e2e"]["retention"] for r in cases], "-o",
                    label=NAMES[method], color=COLORS[method])
        ax.axhline(1, ls="--", color=GRAY)
        ax.set(xlabel="Offered requests/s", ylabel="E2E acceleration retention", title=prefix.replace("l16-o", "16K / Fixed"))
        ax.legend()
    finish(fig, out / "05_qps_retention.png")


def pareto(data, out):
    selected = arms(data)
    if not selected:
        return
    fig, axes = panels()
    for ax, x, y, xlab, ylab in (
        (axes[0, 0], "ttft_ms", "tpot_ms", "TTFT p95 (ms)", "TPOT p95 (ms)"),
        (axes[0, 1], "e2e_ms", "positive_gap_ms", "E2E p95 (ms)", "Positive gap p99 (ms)"),
    ):
        p = "p99" if y == "positive_gap_ms" else "p95"
        for arm in selected:
            ax.scatter(arm[x]["p95"], arm[y][p], color=COLORS[arm["method"]],
                       marker="D" if arm["mode"] == "pd" else "o", label=label(arm), s=35)
        ax.set(xlabel=xlab, ylabel=ylab)
        ax.legend(fontsize=8)
        ax.grid(alpha=.25)
    fig.suptitle("Serving latency trade-offs on the 16K / Fixed128 reference")
    finish(fig, out / "06_latency_pareto.png")
    fig, axes = panels()
    for ax, case in zip(axes[0], (KEY, "l4-o256-medium"), strict=True):
        chosen = arms(data, case)
        ax.bar([label(r) for r in chosen], [r["goodput"] for r in chosen], color=[COLORS[r["method"]] for r in chosen])
        ax.set(ylabel="Joint SLO goodput (req/s)", title=case)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=.22)
    finish(fig, out / "07_slo_goodput.png")


def capacity(data, out):
    fig, axes = panels(3, (13, 4.1))
    for method in METHODS:
        p = [r for r in data["cohorts"] if r["model"] == "dense" and r["method"] == method
             and r["mode"] == "prefill" and r["suite"] == "calibration"]
        p.sort(key=lambda r: r["trace_inputs"]["p50"])
        axes[0, 0].plot([r["trace_inputs"]["p50"] / 1024 for r in p], [r["request_throughput"] for r in p],
                        "-o", color=COLORS[method], label=NAMES[method])
        for ax, context in zip(axes[0, 1:], (4, 16), strict=True):
            d = sorted((r for r in data["d_bursts"] if r["epoch"].startswith(f"dense-pd-{method}-bursts")
                        and r["case"].startswith(f"burst{context}-") and r["evidence"] == "MEASURED_PHYSICAL"),
                       key=lambda r: r["n"])
            ax.plot([r["n"] for r in d], [r["tps"] for r in d], "-o", color=COLORS[method], label=NAMES[method])
            ax.set(xlabel="Already materialized requests", ylabel="Output tokens/s", title=f"D after native KV import · {context}K")
    axes[0, 0].set(xlabel="Input context (Ki tokens)", ylabel="Finite requests/s", title="Standalone P")
    for ax in axes[0]:
        ax.legend()
        ax.grid(alpha=.25)
    finish(fig, out / "08_stage_capacity.png")


def paths(data, raw, out):
    cases = {}
    for case, label in ((KEY, "16K / Fixed128"), ("l4-o256-medium", "4K / Fixed256")):
        selected = [r for r in arms(data, case) if r["mode"] == "pd"]
        settings = {r["method"]: {v["id"]: v for v in rows(raw / r["epoch"] / "result" / r["name"] / "requests.jsonl")
                                  if success(v)} for r in selected}
        if "ar" not in settings:
            continue
        ids = set.intersection(*(set(t) for t in settings.values()))
        ordered = sorted((settings["ar"][key] for key in ids), key=lambda r: r["finish"] - r["arrival"])
        if ordered:
            reference = ordered[round(.94 * (len(ordered) - 1))]["id"]
            cases[label] = {method: stage_path(table[reference]) for method, table in settings.items()}
    if not cases:
        return
    for index, whole, axis_title in ((9, False, "first token"), (10, True, "output completion")):
        fig, axes = panels(len(cases), (5.8 * len(cases), 4))
        stages = ("dispatch_ms", "p_http_ms", "handoff_client_ms", "d_to_first_ms", "generation_ms")
        palette = GRAY, BLUE, ORANGE, PURPLE, GREEN
        for name, ax in zip(cases, axes[0], strict=True):
            measurements = cases[name]
            labels = [NAMES[m] for m in measurements]
            left = [0.] * len(labels)
            for stage, color in zip(stages, palette, strict=True):
                if stage == "generation_ms" and not whole:
                    continue
                vals = [row[stage] for row in measurements.values()]
                ax.barh(labels, vals, left=left, color=color, label=stage.replace("_ms", "").replace("_", " "))
                left = [a + b for a, b in zip(left, vals, strict=True)]
            ax.set(xlabel="Elapsed ms from planned arrival", title=name)
            ax.legend(ncols=2, fontsize=7.2)
        fig.suptitle(f"Paired request paths through {axis_title} · AR's 94th E2E percentile")
        finish(fig, out / f"{index:02d}_{'ttft' if not whole else 'e2e'}_critical_path.png")


def state_and_transfer(data, out):
    selected = [a for a in arms(data) if a["mode"] == "pd"]
    chosen = [a for a in selected if a["epoch"] in data["layouts"]]
    if not chosen:
        return
    fig, axes = panels(3, (12, 4.1))
    for ax, field, ylab in ((axes[0, 0], "extra_draft_parameter_bytes", "Resident drafter weights (GiB)"),
                            (axes[0, 1], "allocated_cache_bytes", "Actual cache allocation (GiB)")):
        values = [data["layouts"][a["epoch"]]["P0"][0][field] / 2**30 for a in chosen]
        ax.bar([NAMES[a["method"]] for a in chosen], values, color=[COLORS[a["method"]] for a in chosen])
        ax.set(ylabel=ylab)
    ax = axes[0, 2]
    for i, (case, name) in enumerate(CASE_LABELS.items()):
        for j, arm in enumerate(prefill_decode_observers(data, case)):
            method = arm["epoch"].split("-")[2]
            aux = arm["roles"]["P0"]["feature_materialization_bytes"].get("p50")
            ax.bar(i + .25 * j, (aux or 0) / 2**20, width=.23, color=COLORS[method],
                   hatch="//" if arm["evidence"] == "DIAGNOSTIC" else None)
    ax.set_xticks([.25, 1.25], ("16K/128", "4K/256"))
    ax.set(ylabel="P auxiliary captures p50 (MiB / Target call)", title="Hatching denotes diagnostic")
    fig.suptitle("Native P-side speculation state at matched Target block count")
    finish(fig, out / "11_prefill_speculation_state.png")
    fig, axes = panels()
    for ax, counter, factor, unit in (
        (axes[0, 0], "vllm:nixl_bytes_transferred_sum", 2**20, "MiB per reported transfer"),
        (axes[0, 1], "vllm:nixl_xfer_time_seconds_sum", .001, "Milliseconds per reported transfer"),
    ):
        values, labels, colors = [], [], []
        for arm in chosen:
            d = arm["nixl"].get("D0", {})
            if d.get("vllm:nixl_xfer_time_seconds_count") and counter in d:
                values.append(d[counter] / d["vllm:nixl_xfer_time_seconds_count"] / factor)
                labels.append(NAMES[arm["method"]])
                colors.append(COLORS[arm["method"]])
        ax.bar(labels, values, color=colors)
        ax.set(ylabel=unit)
    fig.suptitle("Observed Packed NIXL traffic on the fixed 16K/128 requests")
    finish(fig, out / "12_nixl_transfer.png")


def prefill_decode_observers(data, case):
    records = {r["epoch"].split("-")[2]: r for r in data["observer"]
               if r["case"] == case and r["epoch"].startswith("dense-pd-") and r["epoch"].endswith("-observe")}
    return [records[m] for m in METHODS if m in records]


def stages(data, out):
    selections = {key: prefill_decode_observers(data, key) for key in CASE_LABELS}
    if not any(selections.values()):
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.7), layout="constrained")
    for (case, selected), row in zip(selections.items(), axes, strict=True):
        for ax, role, keys in ((row[0], "P0", ("prefill", "context_kv_projection", "draft")),
                               (row[1], "D0", ("ar", "verification", "draft", "sample"))):
            for j, phase in enumerate(keys):
                used = False
                for i, arm in enumerate(selected):
                    v = arm["roles"][role]["cuda_ms"].get(phase, {}).get("p50")
                    if v is not None:
                        ax.bar(i + .17 * (j - (len(keys) - 1) / 2), v, width=.16,
                               color=(BLUE, GREEN, ORANGE, PURPLE)[j],
                               hatch="//" if arm["evidence"] == "DIAGNOSTIC" else None,
                               label=None if used else phase.replace("_", " "))
                        used = True
            ax.set_xticks(range(len(selected)), [NAMES[a["epoch"].split("-")[2]] for a in selected])
            ax.set(ylabel="CUDA event p50 (ms)", title=f"{CASE_LABELS[case]} · {role}")
            ax.margins(y=.24)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7.2)
    fig.suptitle("Native CUDA scopes can be nested · hatching denotes diagnostic")
    finish(fig, out / "13_draft_verify_scopes.png")
    fig, axes = panels()
    for (case, selected), ax in zip(selections.items(), axes[0], strict=True):
        for i, measure in enumerate(selected):
            client = next((r for r in data["cohorts"] if r["epoch"] == measure["epoch"] and
                           r["name"] == case + "_observer"), None)
            engine = measure["roles"]["D0"]["engine_commit_gap_ms"]["p99"]
            hatch = "//" if measure["evidence"] == "DIAGNOSTIC" else None
            if engine is not None:
                ax.bar(i, engine, color=BLUE, width=.28, hatch=hatch, label="Engine commit" if i == 0 else None)
            if client and client["positive_gap_ms"]["p99"] is not None:
                ax.bar(i + .30, client["positive_gap_ms"]["p99"], width=.28, hatch=hatch, color=ORANGE,
                       label="Client positive delivery" if i == 0 else None)
        ax.axhline(34, ls="--", color=GRAY, label="Historical max-gap SLO")
        ax.set_xticks([i + .15 for i in range(len(selected))], [NAMES[r["epoch"].split("-")[2]] for r in selected])
        ax.set(ylabel="p99 gaps (ms)", title=CASE_LABELS[case])
        ax.legend(fontsize=8)
    fig.suptitle("Same observed cohorts and clock boundaries · hatching denotes diagnostic")
    finish(fig, out / "14_inter_commit_gap.png")


def intervention_and_generality(data, out):
    labels = {"unpacked": "packing off", "prefillk1": "P proposal width 1",
              "contextonly": "P context KV only", "contextonly-long": "P context KV only · N512",
              "budget-match": "P Target budget 8192", "budget-contextonly": "Target budget + context only"}
    intervened = [r for r in data["interventions"] if r["model"] == "dense" and r["case"] == KEY and r["mode"] == "pd"
                  and r["suite"] in labels]
    if intervened:
        scale = [r for r in data["cohorts"] if r["suite"] in ("capacity-dp4", "capacity-pd2", "capacity-pd3")
                 and r["name"] == "l16-o128-scale" and r["completed"]]
        count = 2 if scale else 1
        fig, axes = plt.subplots(count, 2, figsize=(11.2, count * 3.8), layout="constrained", squeeze=False)
        for ax, metric in zip(axes[0], ("ttft", "e2e"), strict=True):
            ax.barh([f'{NAMES[r["method"]]} · {labels[r["suite"]]}' for r in intervened],
                    [100 * r["relative"][metric] for r in intervened],
                    color=[COLORS[r["method"]] for r in intervened])
            ax.axvline(0, color=GRAY, lw=.8)
            ax.set(xlabel=f"{metric.upper()} p95 change vs matched original arm (%)")
        if scale:
            placement = {"capacity-dp4": "DP4", "capacity-pd2": "2P2D", "capacity-pd3": "3P1D"}
            for i, arch in enumerate(placement):
                for j, method in enumerate(METHODS):
                    if arm := next((r for r in scale if (r["suite"], r["method"]) == (arch, method)), None):
                        x = i + (j - 1) * .23
                        axes[1, 0].bar(x, arm["e2e_ms"]["p95"] / 1000, color=COLORS[method], width=.21,
                                       label=NAMES[method] if i == 0 else None)
                        axes[1, 1].bar(x, arm["goodput"], color=COLORS[method], width=.21)
            for ax, unit in zip(axes[1], ("E2E p95 (s)", "Joint SLO goodput (req/s)"), strict=True):
                ax.set_xticks(range(len(placement)), list(placement.values()))
                ax.set(ylabel=unit, title="Four H200s · 16K/128 at 3.70 QPS")
            if axes[1, 0].get_legend_handles_labels()[0]:
                axes[1, 0].legend(fontsize=8)
        fig.suptitle("Actual native configuration interventions")
        finish(fig, out / "15_controlled_interventions.png")
    settings = {"main": "Dense\nvLLM stock", "budget-match": "Dense vLLM\nTarget budget",
                "generalize": "MoE\nvLLM stock", "sglang": "Dense\nSGLang"}
    records = [r for r in data["factorial"] if r["case"] in CASE_LABELS and r["suite"] in settings
               and "e2e" in r["port_effects"] and r["complete_on_all_arms"] == r["n"]]
    if records:
        fig, axes = panels(2, (11.4, 4.1))
        for (case, name), ax in zip(CASE_LABELS.items(), axes[0], strict=True):
            selected = [r for r in records if r["case"] == case]
            for method in METHODS[1:]:
                for arm in (r for r in selected if r["method"] == method):
                    i = tuple(settings).index(arm["suite"]) + (-.17 if method == "eagle3" else .17)
                    e2e = arm["port_effects"]["e2e"]
                    ax.bar(i, e2e["retention"], color=COLORS[method], width=.29)
                    if ci := arm["paired_retention_ci95"].get("e2e"):
                        ax.plot([i, i], ci, color="black", lw=1.4)
                    ax.annotate(f'{(1 / e2e["sd_given_pd"] - 1) * 100:+.0f}%', (i, .06), ha="center",
                                color="white", fontweight="bold", fontsize=7)
            ax.set_xticks(range(len(settings)), list(settings.values()))
            ax.axhline(1, ls="--", color=GRAY)
            ax.set(ylabel="E2E acceleration retention", title=name)
        fig.suptitle("EAGLE3 in green · DFlash in orange · labels show E2E change within PD")
        finish(fig, out / "16_cross_drafter_model.png")
    bounded = [r for r in records if r["suite"] == "main" and r["case"] == KEY and r["stage_replacement_oracle"]]
    if bounded:
        fig, axes = panels()
        ax = axes[0, 0]
        for i, arm in enumerate(bounded):
            for j, (phase, bound) in enumerate(arm["stage_replacement_oracle"].items()):
                ax.bar(i + j * .25, 100 * bound["reduction"], width=.23,
                       color=(PURPLE, ORANGE)[j], label=phase.replace("_ms", "").replace("_", " ") if i == 0 else None)
        ax.set_xticks(range(len(bounded)), [NAMES[r["method"]] for r in bounded])
        ax.set(ylabel="Potential E2E p95 reduction (%)", title="Offline replacement, one stage at a time")
        ax.legend(fontsize=8)
        labels["budget-long"] = "P Target budget 8192 · N512"
        timed = intervened + [r for r in data["interventions"] if r["suite"] in ("contextonly-long", "budget-long")]
        axes[0, 1].barh([f'{NAMES[r["method"]]} · {labels[r["suite"]]}' for r in timed],
                       [-100 * r["relative"]["e2e"] for r in timed], color=GREEN)
        axes[0, 1].set(xlabel="Actual E2E p95 reduction (%)", title="Online interventions")
        axes[0, 1].axvline(0, color=GRAY, lw=.8)
        finish(fig, out / "17_removable_cost_evidence.png")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("summary", "raw", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    data = json.loads(args.summary.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    first_charts(data, args.out)
    operating_regions(data, args.out)
    pareto(data, args.out)
    capacity(data, args.out)
    paths(data, args.raw, args.out)
    state_and_transfer(data, args.out)
    stages(data, args.out)
    intervention_and_generality(data, args.out)


if __name__ == "__main__":
    main()
