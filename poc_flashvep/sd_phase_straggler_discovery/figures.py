"""Plot only recorded native iterations, paired controls and guarded traces."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from .analyze import STATES, load


METHODS = {"ar": "AR", "eagle3": "EAGLE3 K3", "dflash": "DFlash K15"}
PHASE_COLORS = dict(zip(STATES, ("#2c7f73", "#dd8b30", "#b14e44", "#664b88", "#6f92a7", "#e0e6e9"), strict=True))
SLO_COLOR = "#a9314b"


def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def description(observations):
    items = [row["observed"] for row in observations]
    configurations = sorted({(row["gpus"], row["qps"], row["n"]) for row in items})
    details = ", ".join(f"{g} H200, QPS {q:g}, N{n}" for g, q, n in configurations)
    return f"Qwen3-8B BF16 · {details}"


def ordered(observations):
    return sorted(observations, key=lambda row: (row["observed"]["gpus"], row["case"],
                                                tuple(METHODS).index(row["method"]), row["epoch"]))


def timeline(observations, out):
    qualifying = [obs for obs in observations if all("steps" in w for w in obs["workers"].values())]
    if not qualifying:
        return
    favorite = next((o for o in qualifying if o["method"] == "dflash" and o["evidence"] == "TRACE_ANALYSIS"
                     and len(o["workers"]) > 1), qualifying[0])
    workers = list(favorite["workers"].items())
    fig, axes = plt.subplots(len(workers), 2, squeeze=False, figsize=(11, 2.15 * len(workers) + 1.2))
    for (role, worker), (phase, pressure) in zip(workers, axes, strict=True):
        begin = favorite["start_ns"]
        times = [(r["schedule_ns"] - begin) / 1e9 for r in worker["steps"]]
        active = [r["active_decode"] for r in worker["steps"]]
        until = min(15, worker["wall_s"])
        changes = defaultdict(int)
        terminal = []
        for r in worker["requests"]:
            if (end := r.get("engine_terminal_commit_ns")) is not None:
                changes[(r["engine_first_commit_ns"] - begin) / 1e9] += 1
                last = (end - begin) / 1e9
                changes[last] -= 1
                terminal.append(last)
        if changes:
            edges = sorted(changes)
            phase.step([0, *edges], np.cumsum([0, *(changes[t] for t in edges)]), where="post", lw=1, color="#304f64")
            phase.scatter(terminal, [-.1] * len(terminal), s=7, color="#2c7f73", label="Terminal commit")
        else:
            phase.step(times, active, where="post", lw=1, color="#304f64")
        saturated = [(t, r["active_decode"]) for t, r in zip(times, worker["steps"], strict=True)
                     if r["cap_bound"] and r["active_decode"] <= 2]
        if saturated:
            phase.scatter(*zip(*saturated), marker="|", s=20, c=PHASE_COLORS["B"], label="Cap reached with backlog")
        if role == workers[0][0]:
            phase.legend(frameon=False, fontsize=7, loc="upper right")
        phase.set(xlim=(0, until), ylim=(-.25, max([3, *active]) + .25), ylabel=f"{role}\nActive decodes")
        ready = [(r["running_prompt_rows"] + r["waiting_prompt_rows"]) / 1000 for r in worker["steps"]]
        pressure.step(times, ready, where="post", lw=1, color="#326464")
        pressure.set(xlim=(0, until), ylabel="Unscheduled prompt rows (K)")
    axes[-1][0].set_xlabel("Seconds after first scheduled arrival")
    axes[-1][1].set_xlabel("Seconds after first scheduled arrival")
    fig.suptitle(f"{METHODS[favorite['method']]} worker occupancy and prompt backlog\n"
                 f"{description([favorite])} · {favorite['case']} · {favorite['evidence']}", fontsize=11)
    fig.tight_layout()
    save(fig, out, "01_worker_phase_timeline")


def phase_summary(observations, out):
    points = ordered([r for r in observations if r["epoch"].startswith(("pressure-dp1-", "pressure-dp2-", "pressure-dp4-"))])
    if not points:
        return
    fig, ax = plt.subplots(figsize=(11, max(4, .36 * len(points) + 2.1)))
    cumulative = np.zeros(len(points))
    names = [f"{r['observed']['gpus']} GPU · {METHODS[r['method']]} · {r['case']} · Q{r['observed']['qps']:g}"
             f" · N{r['observed']['n']}{' †' if r['evidence'] == 'DIAGNOSTIC' else ''}" for r in points]
    y = np.arange(len(points))
    for state in STATES:
        shares = [100 * sum(w["states"][state]["seconds"] for w in r["workers"].values())
                  / sum(w["wall_s"] for w in r["workers"].values()) for r in points]
        ax.barh(y, shares, left=cumulative, color=PHASE_COLORS[state], label=state)
        cumulative += shares
    ax.invert_yaxis()
    ax.set(yticks=y, yticklabels=names, xlabel="Exclusive schedule-to-retire occupancy (% of worker wall time)", xlim=(0, 100))
    ax.legend(ncols=6, loc="upper center", bbox_to_anchor=(.5, 1.08), frameon=False)
    fig.suptitle("Recorded prefill pressure by active decoder count\nQwen3-8B BF16 on H200 · TRACE_ANALYSIS · † DIAGNOSTIC")
    fig.tight_layout()
    save(fig, out, "04_worker_phase_residency")


def episodes(observations, out):
    groups = defaultdict(list)
    for obs in observations:
        if obs["evidence"] != "TRACE_ANALYSIS" or not obs["epoch"].startswith("pressure-dp2-") \
                or obs["case"] != "fixed512-output-only":
            continue
        for work in obs["workers"].values():
            groups[obs["method"]].extend(work["single_decoder_episodes"])
    if not any(groups.values()):
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for method, color in zip(METHODS, ("#334f6e", "#2c7f73", "#b2652e"), strict=True):
        rows = groups[method]
        if not rows:
            continue
        for key, ax, scale in (("residency_ns", axes[0], 1e6), ("remaining_engine_ms", axes[1], 1)):
            values = sorted(r[key] / scale for r in rows if r[key] is not None and r[key] > 0)
            if values:
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                        label=f"{METHODS[method]} ({len(values)} episodes)", color=color)
    for title, ax in zip(("Exclusive time at the cap (ms)", "Remaining decode until completion (ms)"), axes, strict=True):
        ax.set(xscale="log", xlabel=title, ylabel="Cumulative fraction")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Singleton decode episodes with pending prefill · Qwen3-8B BF16\n"
                 "2 H200 · 16K/512 · QPS 1.85 · N128 · TRACE_ANALYSIS")
    fig.tight_layout()
    save(fig, out, "02_singleton_episodes")


def phase_comparison(observations, out):
    clusters = defaultdict(list)
    for obs in observations:
        online = obs["observed"]
        if "pressure-dp" in obs["epoch"] and obs["case"].startswith("fixed128"):
            clusters[online["gpus"], online["n"], online["qps"]].append(obs)
    clusters = {k: v for k, v in clusters.items() if len({r["method"] for r in v}) >= 2}
    if not clusters:
        return
    fig, axes = plt.subplots(1, len(clusters), figsize=(4.5 * len(clusters), 4), squeeze=False)
    for (gpus, n, qps), obs, ax in zip(clusters, clusters.values(), axes[0], strict=True):
        labels = []
        one, two = [], []
        for row in ordered(obs):
            totals = list(row["workers"].values())
            wall = sum(w["wall_s"] for w in totals)
            labels.append(METHODS[row["method"]] + (" †" if row["evidence"] != "TRACE_ANALYSIS" else ""))
            one.append(sum(w["states"]["B"].get("bound_with_output_ns", 0) for w in totals) / 1e7 / wall)
            two.append(sum(w["states"]["C"].get("bound_with_output_ns", 0) for w in totals) / 1e7 / wall)
        x = np.arange(len(one))
        ax.bar(x, one, color=PHASE_COLORS["B"], label="One decoder")
        ax.bar(x, two, bottom=one, color=PHASE_COLORS["C"], label="Two decoders")
        ax.set_xticks(x, labels, rotation=18)
        ax.set(title=f"{gpus} H200 · QPS {qps:g} · N{n}", ylabel="Bound mixed time (% of worker wall)")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Common 16K input / 128 output · Qwen3-8B BF16\nTRACE_ANALYSIS · † DIAGNOSTIC")
    fig.tight_layout()
    save(fig, out, "05_ar_eagle3_dflash_prefill_cap")


def queued_work(observations, out):
    chosen = next((r for r in ordered(observations) if r["method"] == "dflash" and r["evidence"] == "TRACE_ANALYSIS"
                   and r["observed"]["gpus"] >= 2 and r["case"] == "fixed128"), None)
    if not chosen:
        return
    fig, (ready, pure) = plt.subplots(1, 2, figsize=(10.5, 4))
    roles = list(chosen["workers"])
    for i, state in enumerate(STATES[:4]):
        values = [chosen["workers"][r]["states"][state].get("mean_backlog_rows", 0) / 1000 for r in roles]
        ready.bar(np.arange(len(roles)) + (i - 1.5) * .19, values, width=.18, color=PHASE_COLORS[state], label=state)
    ready.set_xticks(np.arange(len(roles)), roles)
    ready.set(ylabel="Time-weighted ready prompt work (K tokens)", title="Runnable and waiting prompt work")
    ready.legend(frameon=False, ncols=4, fontsize=8)
    for role in roles:
        data = chosen["workers"][role]["states"]
        rows = sum(r.get("prefill_rows", 0) for r in data.values())
        selected = sum(r.get("pure_ge_4096_rows", 0) for r in data.values())
        pure.bar(role, 100 * selected / max(rows, 1), color="#42786e")
    pure.set(ylabel="Prompt rows in pure chunks ≥4096 (%)", ylim=(0, 100), title="Per-worker large pure prefill")
    fig.suptitle(f"DFlash K15 fixed 16K/128 · {description([chosen])} · TRACE_ANALYSIS")
    fig.tight_layout()
    save(fig, out, "03_09_worker_backlog_and_pure_prefill")


def output_only(observations, out):
    records = [r for r in ordered(observations) if r["epoch"].startswith("pressure-dp2-")
               and r["case"] in {"fixed128", "fixed512-output-only"}]
    if len(records) < 4:
        return
    labels = [f"{METHODS[r['method']]} · {128 if r['case']=='fixed128' else 512} output"
              + (" †" if r["evidence"] == "DIAGNOSTIC" else "") for r in records]
    low = [r["phase_totals"]["singleton_bound_percent"] + r["phase_totals"]["pair_bound_percent"] for r in records]
    high = [100 * r["phase_totals"]["states"]["D"]["wall_fraction"] for r in records]
    pure = [r["phase_totals"]["pure_ge_4096_row_percent"] for r in records]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    x = np.arange(len(records))
    axes[0].barh(x, low, color=PHASE_COLORS["B"], label="1 or 2, saturated")
    axes[0].barh(x, high, left=low, color=PHASE_COLORS["D"], label="3 or more with backlog")
    axes[0].set(yticks=x, yticklabels=labels, xlim=(0, 100), xlabel="Worker wall time (%)")
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(.49, -.17), ncols=2, frameon=False, fontsize=8)
    axes[1].barh(x, pure, color=PHASE_COLORS["A"])
    axes[1].set(xlim=(0, 100), xlabel="Prompt rows in pure ≥4096 (%)")
    fig.suptitle("Output-only control · Qwen3-8B BF16 · 2 H200 · 16K input · QPS 1.85 · N128\n"
                 "† DIAGNOSTIC observer")
    fig.tight_layout()
    save(fig, out, "05b_matched_output_only_control")


def yield_and_fairness(observations, out):
    qualified = [r for r in ordered(observations) if r["evidence"] == "TRACE_ANALYSIS" and r["case"].startswith("matched512")
                 and r["method"] == "dflash"]
    groups = defaultdict(list)
    for row in qualified:
        groups[row["epoch"], row["observed"]["qps"]].append(row)
    matched = next((items for items in groups.values() if {r["case"] for r in items} ==
                    {"matched512-low", "matched512-high"}), None)
    if not matched:
        return
    fig, (yield_ax, slo) = plt.subplots(1, 2, figsize=(10.5, 4))
    count = 0
    for row, color in zip(matched, ("#af6237", "#287d74"), strict=True):
        label = row["case"].removeprefix("matched512-").title() + " prior yield"
        workers = row["workers"].values()
        requests = [r for worker in workers for r in worker["requests"] if r.get("first_eight_round_yield") is not None]
        count += len(requests)
        yield_ax.scatter([r["first_eight_round_yield"] for r in requests],
                         [r["remaining_after_first_eight_ms"] for r in requests], label=label, s=12, alpha=.52, color=color)
        online = row["observed"]
        x = np.arange(2) + (-.18 if row["case"].endswith("low") else .18)
        slo.bar(x, [100 * online[metric] / online["n"] for metric in ("decoded_pass", "joint_pass")],
                width=.32, label=label, color=color)
    if not count:
        plt.close(fig)
        return
    yield_ax.set(xlabel="Tokens committed per early full round (first eight)", ylabel="Subsequent decode residence (ms)")
    yield_ax.legend(frameon=False, fontsize=8)
    slo.set_xticks(np.arange(2), ["Decode SLO", "Joint SLO"])
    slo.set(ylabel="All-offered attainment (%)", ylim=(0, 105))
    slo.axhline(95, color=SLO_COLOR, ls="--", lw=1)
    slo.legend(frameon=False, fontsize=8)
    fig.suptitle(f"DFlash K15 output 512 · {description(matched)}\nGuarded input-length-matched document and conversation cohorts")
    fig.tight_layout()
    save(fig, out, "06_13_yield_cost_and_cohort_slo")


def externality(records, out):
    relevant = [r for r in records["arms"] if r["gpus"] == 2 and r["qps"] == 1.85
                and r["epoch"].startswith("pressure-dp2-") and r["evidence"] == "TRACE_ANALYSIS"
                and r["case"] in {"fixed128", "fixed512-output-only"}]
    if not relevant:
        return
    relevant.sort(key=lambda r: (r["case"], tuple(METHODS).index(r["method"])))
    names = [f"{METHODS[r['method']]} · {512 if r['case'].endswith('only') else 128}" for r in relevant]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True)
    pos = np.arange(len(relevant))
    for side, color, label, offset in (("before", "#687b93", "Capped mixed step", -.18),
                                        ("after", "#287d74", "Next step after final release", .18)):
        rates = [(r["last_retirement"][f"{side}_rows_s"]["p50"] or 0) / 1000 for r in relevant]
        axes[0].barh(pos + offset, rates, height=.34, color=color, label=label)
    axes[0].set(yticks=pos, yticklabels=names, xlabel="Median scheduled prompt rows/s (K)")
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.13), frameon=False, fontsize=8, ncols=2)
    release_legend = []
    for key, color, label, offset in (("last_retirement", "#287d74", "Last decoder releases worker", -.18),
                                       ("nonfinal_retirement", "#a27961", "Another decoder stays active", .18)):
        release_legend.append(Patch(color=color, label=label))
        for y, record in zip(pos + offset, relevant, strict=True):
            value = record[key]
            axes[1].barh(y, value["retirements"], height=.34, color=color, alpha=.27)
            axes[1].barh(y, value["large_pure_next"], height=.34, color=color)
            if value["retirements"]:
                axes[1].text(value["retirements"] + 1, y, f"{value['large_pure_next']}/{value['retirements']}",
                             ha="left", va="center", fontsize=7, color=color)
    axes[1].set(xlabel="Large pure / eligible next decisions", xlim=(0, 112))
    axes[1].legend(handles=release_legend, loc="upper center", bbox_to_anchor=(.5, -.13),
                   frameon=False, fontsize=8, ncols=2)
    fig.suptitle("Prompt service after decode retirement · TRACE_ANALYSIS\n"
                 "Qwen3-8B BF16 · 2 H200 · 16K input · QPS 1.85 · N128 per arm")
    fig.tight_layout()
    save(fig, out, "07b_cross_request_prefill_release")


def placement(data, out):
    pairs = data["placement_pairs"]
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 3, squeeze=False, figsize=(11.6, 2.8 * len(pairs) + 1))
    for row, (latency, service, cohort) in zip(pairs, axes, strict=True):
        contenders = [r for r in data["arms"] if r["method"] == row["method"]
                      and r["case"] == row["case"] and r["qps"] == row["qps"]
                      and r["gpus"] == row["gpus"] and r["routing"] in {"service-time", "spread", "paired-completion"}]
        contenders.sort(key=lambda r: ("spread", "paired-completion", "service-time").index(r["routing"]))
        labels = [r["routing"].replace("-", "\n", 1) for r in contenders]
        x = np.arange(len(labels))
        latency.bar(x - .15, [r["clean"]["ttft_ms"]["p95"] / 1000 for r in contenders],
                    width=.29, color="#6096a2", label="TTFT")
        latency.bar(x + .15, [r["clean"]["e2e_ms"]["p95"] / 1000 for r in contenders],
                    width=.29, color="#416987", label="E2E")
        latency.set(ylabel=f"{METHODS[row['method']]} · QPS {row['qps']:g}\np95 (s)")
        latency.legend(frameon=False)
        for k, r in enumerate(contenders):
            value = r["recorded"]["pure_ge_4096_row_percent"]
            service.bar(k, value, color="#287d74" if r["evidence"] == "TRACE_ANALYSIS" else "#a6b0af")
            if r["evidence"] != "TRACE_ANALYSIS":
                service.text(k, value, "†", ha="center", va="bottom")
        service.set(ylabel="Pure ≥4,096 prompt rows (%)", ylim=(0, 100))
        cohort.bar(x, [r["clean"]["goodput"] for r in contenders], color="#98764d")
        cohort.set(ylabel="Joint goodput (req/s)")
        for axis in (latency, service, cohort):
            axis.set_xticks(x, labels, fontsize=8)
    fig.suptitle(f"Matched balanced-spread and completion-paired worker assignments\n"
                 f"Qwen3-8B BF16 · {pairs[0]['gpus']} H200 · 512 output · N{pairs[0]['n']} · "
                 "Clean online endpoints and bracketed phase traces († diagnostic)")
    fig.tight_layout()
    save(fig, out, "08_completion_placement_controls")


def completion_variance(data, out):
    pairs = data["placement_pairs"]
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 3, squeeze=False, figsize=(11.3, 3.25 * len(pairs) + .9))
    for row, (rate, spans, windows) in zip(pairs, axes, strict=True):
        for label, color, key in (("Spread", "#4d78a0", "spread"), ("Paired completion", "#287d74", "paired_completion")):
            trial = next(r for r in data["arms"] if r["epoch"] == row[key] and r["case"] == row["case"])
            metrics = trial["recorded"]
            rate.scatter(metrics["weighted_full_round_yield"], metrics["decode_tokens_per_live_worker_s"],
                         color=color, label=label, s=36)
            sigma = sorted(s["first_overlapping_cohort_completion_sd_ms"] for worker in trial["workers"].values()
                           for s in worker["spells"] if s["peak_active"] >= 2)
            if sigma:
                spans.step(sigma, np.arange(1, len(sigma) + 1) / len(sigma), where="post",
                           label=f"{label} ({len(sigma)})", color=color)
        evidence_marker = " †" if row["evidence"] == "DIAGNOSTIC" else ""
        rate.set(xlabel="Full-round commits",
                 ylabel=f"{METHODS[row['method']]} · QPS {row['qps']:g}{evidence_marker}\nTokens per live-worker s")
        rate.legend(frameon=False, fontsize=7)
        spans.set(xlabel="SD of co-active requests' finish time (ms)", ylabel="Cumulative fraction")
        if spans.has_data():
            spans.legend(frameon=False, fontsize=7)
        matched = [(a, b) for a, b in row["rate_matched_windows"]
                   if all(v[key] is not None for v in (a, b) for key in ("pure_ge_4096_row_percent", "mean_ttft_ms"))]
        if matched:
            windows.scatter([b["pure_ge_4096_row_percent"] - a["pure_ge_4096_row_percent"] for a, b in matched],
                            [b["mean_ttft_ms"] - a["mean_ttft_ms"] for a, b in matched], color="#965e4c")
            windows.axhline(0, lw=.8, color="#819599")
            windows.axvline(0, lw=.8, color="#819599")
        windows.set(xlabel="Paired minus spread pure share (pp)", ylabel="Mean TTFT change (ms)",
                    title=f"{len(matched)}/{row['ten_second_windows_checked']} rate-matched windows")
    notes = "† one or more paired phase observers are diagnostic" if any(p["evidence"] == "DIAGNOSTIC" for p in pairs) \
        else "TRACE_ANALYSIS"
    fig.suptitle("Commit rates and observed completion dispersion\n"
                 f"Qwen3-8B BF16 · {pairs[0]['gpus']} H200 · 512 output · N{pairs[0]['n']} · {notes}")
    fig.tight_layout()
    save(fig, out, "08b_rate_matched_completion_dispersion")


def placement_distributions(data, out):
    comparison = next((row for row in data["placement_pairs"] if row["method"] == "dflash"
                       and row["qps"] == 3.20 and row["mean_rates_matched"]), None)
    if comparison is None:
        return
    trials = [next(r for r in data["arms"] if r["epoch"] == comparison[key] and r["case"] == comparison["case"])
              for key in ("spread", "paired_completion")]
    metrics = (("request_commit_tokens_s_distribution", "Tokens per request decode second"),
               ("request_full_round_yield_distribution", "Full-round tokens per request"),
               ("final_completion_gap_ms_distribution", "Penultimate-to-final retirement (ms)"))
    if not all(key in row for row in trials for key, _ in metrics):
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 2.9))
    for ax, (key, text) in zip(axes, metrics, strict=True):
        labels = []
        for i, (row, label, color) in enumerate(zip(trials, ("Spread", "Paired"), ("#4d78a0", "#287d74"), strict=True)):
            stats = row[key]
            labels.append(f"{label} · {stats['n']}")
            if stats["n"]:
                ax.hlines(i, stats["p5"], stats["p95"], color=color, lw=1)
                ax.hlines(i, stats["p25"], stats["p75"], color=color, lw=5)
                ax.plot(stats["p50"], i, "|", markersize=12, color="#152833")
        ax.set(xlabel=text, yticks=[0, 1], yticklabels=labels, ylim=(1.6, -.6))
    fig.suptitle("Request marginals and worker completion gaps · Qwen3-8B BF16 · DFlash K15\n"
                 f"4 H200 · QPS 3.20 · fixed 512 · N128 · p5–p95, IQR and median · {comparison['evidence']}")
    fig.tight_layout()
    save(fig, out, "08c_request_and_completion_distributions")


def placement_fairness(contrasts, out):
    pairs = [r for r in contrasts if "placement-dp4-spread" in r["base"] and "paired-completion" in r["probe"]
             and r["method"] == "dflash" and r["frozen_yield_stratum_metrics"] and "comparison_objective" not in r]
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 2, squeeze=False, figsize=(10, 2.8 * len(pairs) + .9))
    for pair, (e2e, slo) in zip(sorted(pairs, key=lambda r: r["probe"]), axes, strict=True):
        strata = pair["frozen_yield_stratum_metrics"]
        labels = [f"{s.title()} prior yield" for s in strata]
        x = np.arange(len(strata))
        for j, (name, color) in enumerate((("Spread", "#4d78a0"), ("Paired completion", "#287d74"))):
            pos = x + (.16 if j else -.16)
            e2e.bar(pos, [a[j]["e2e_ms"]["p95"] / 1000 for a in strata.values()], .29, label=name, color=color)
            slo.bar(pos, [100 * a[j]["joint"] / a[j]["offered"] for a in strata.values()], .29, label=name, color=color)
        e2e.set(ylabel="E2E p95 (s)", title=f"QPS {pair['qps']:g}")
        slo.set(ylabel="Joint SLO attainment (%)", ylim=(0, 105))
        for ax in (e2e, slo):
            ax.set_xticks(x, labels)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Placement effects by frozen yield group · MEASURED_ONLINE\n"
                 "Qwen3-8B BF16 · DFlash K15 · 4 H200 · fixed 512 · N128")
    fig.tight_layout()
    save(fig, out, "13b_placement_cohort_fairness")


def service_feature_ablation(contrasts, out):
    records = [r for r in contrasts if r.get("comparison_objective") == "service_cost_feature_ablation"]
    if not records:
        return
    labels = ("TTFT p95", "TPOT p95", "Gap p99", "E2E p95", "Joint goodput")
    latencies = ("ttft_p95", "tpot_p95", "positive_p99", "e2e_p95")
    fig, ax = plt.subplots(figsize=(9.8, 3.8))
    x = np.arange(len(labels))
    width = min(.28, .78 / len(records))
    colors = plt.get_cmap("tab10").colors
    for i, row in enumerate(sorted(records, key=lambda r: (r["qps"], r["probe"]))):
        values = [100 * (row["ratio_of_tails"][k] - 1) for k in latencies]
        values.append(100 * (row["goodput"][1] / row["goodput"][0] - 1) if row["goodput"][0] else np.nan)
        repeat = " · repeat" if row["probe"].startswith("delivery-") else ""
        ax.bar(x + width * (i - (len(records) - 1) / 2), values, width * .92, color=colors[i % len(colors)],
               label=f"QPS {row['qps']:g}{repeat}")
    ax.axhline(0, color="#87999d", lw=.9)
    ax.set(xticks=x, xticklabels=labels, ylabel="Change with domain-specific service costs (%)")
    ax.legend(frameon=False)
    fig.suptitle("Remaining-service routing feature ablation · MEASURED_ONLINE\n"
                 "Qwen3-8B BF16 · DFlash K15 · 4 H200 · fixed 512 · N128")
    fig.tight_layout()
    save(fig, out, "15b_domain_feature_ablation")


def native_policy_label(row):
    if row["mode"] == "pd":
        return "Packed PD"
    if row["controller"] == "bounded-drain":
        return "Bounded drain"
    if row["controller"] == "deadline":
        label = "Deadline (16 ms reserve)" if "conservative" in row["epoch"] else "Deadline"
        return label + " + service" if row["routing"] == "service-time" else label
    prefix = f"Phase {row['mixed_cap']}" if row["mixed_cap"] else "Stock"
    return prefix if row["routing"] == "least-requests" else prefix + " + " + row["routing"]


def strong_references(online, out):
    cases = {"fixed128", "fixed512-output-only"}
    bins = defaultdict(dict)
    for row in online:
        name = row["name"].removesuffix("_clean_before")
        if row["method"] == "dflash" and row["gpus"] == 2 and row["qps"] == 1.85 and row["n"] == 128 and name in cases:
            label = native_policy_label(row)
            bins[name].setdefault(label, row)
    if not bins or not any("Bounded drain" in v for v in bins.values()):
        return
    fig, axes = plt.subplots(len(bins), 2, squeeze=False, figsize=(11.9, 4.3 * len(bins)))
    for (name, values), (latency, serving) in zip(sorted(bins.items()), axes, strict=True):
        items = sorted(values.items(), key=lambda item: item[1]["e2e_ms"]["p95"])
        labels = [label for label, _ in items]
        y = np.arange(len(labels))
        for ax, key, percentile in ((latency, "e2e_ms", "p95"), (serving, "goodput", None)):
            measure = [r[key][percentile] / 1000 if percentile else r[key] for _, r in items]
            colors = ["#a35d46" if r["decoded_pass"] / r["n"] < .95 else
                      "#446d89" if label == "Bounded drain" else "#4d8b78" for label, r in items]
            ax.barh(y, measure, color=colors)
            ax.set(yticks=y, yticklabels=labels)
            ax.invert_yaxis()
        latency.set(xlabel="E2E p95 (s)", title=f"16K/{512 if name.endswith('only') else 128}")
        serving.set(xlabel="Joint goodput (req/s)", title="All-offered SLO")
    fig.suptitle("Completion-first and existing serving policies · MEASURED_ONLINE\n"
                 "Qwen3-8B BF16 · DFlash K15 · 2 H200 · QPS 1.85 · N128 · Brown misses 95% decode attainment")
    fig.tight_layout()
    save(fig, out, "12_optimized_policy_e2e_and_goodput")


def drain_by_decoder(online, out):
    subset = [r for r in online if r["gpus"] == 2 and r["qps"] == 1.85 and r["n"] == 128
              and r["name"] == "fixed128_clean_before"]
    pair = [(m, next((r for r in subset if r["method"] == m and r["epoch"].startswith("pressure-dp2-")), None),
             next((r for r in subset if r["method"] == m and r["controller"] == "bounded-drain"), None))
            for m in METHODS]
    pairs = [(m, a, b) for m, a, b in pair if a and b]
    if not pairs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    x = np.arange(len(pairs))
    for i, (key, title) in enumerate((("ttft_ms", "TTFT p95"), ("e2e_ms", "E2E p95"))):
        for offset, index, label, color in ((-.17, 1, "Phase 128", "#4d8b78"),
                                            (.17, 2, "Bounded drain", "#537c9b")):
            axes[i].bar(x + offset, [p[index][key]["p95"] / 1000 for p in pairs],
                        width=.31, color=color, label=label)
        axes[i].set_xticks(x, [METHODS[m] for m, *_ in pairs])
        axes[i].set(ylabel=f"{title} (s)")
        axes[i].legend(frameon=False)
    fig.suptitle("Generic completion control with and without speculation · MEASURED_ONLINE\n"
                 "Qwen3-8B BF16 · 2 H200 · 16K/128 · QPS 1.85 · N128")
    fig.tight_layout()
    save(fig, out, "15_decoder_intervention_control")


def physical(records, out):
    records = [r for r in records if Path(r["source"]).parent.name == f"native-state-{r['method']}"]
    if not records:
        return
    fig, (cost, net) = plt.subplots(1, 2, figsize=(11, 4.1))
    for record in records:
        method = record["method"]
        rows = [r for r in record["comparisons"] if r["context"] == 16384 and r["active"] == 1 and r["arm"] == "mixed"]
        if rows:
            cost.plot([r["chunk"] for r in rows], [r["clean_wall_ms"]["p50"] for r in rows], marker="o",
                      label=METHODS[method] + (" †" if any(r["wall_evidence"] != "MEASURED_PHYSICAL" for r in rows) else ""))
        for measurement in record["matched"]:
            pairs = [p for p in measurement["pairs"] if p["equivalent_start_state"]]
            if pairs:
                times = [p["possible_step_saving_amortized_ms"] for p in pairs]
                label = f"{METHODS[method]} · {measurement['context']//1024}K/{measurement['active']}"
                net.scatter([label] * len(times), times, alpha=.65, s=16)
    cost.set(xlabel="Mixed prompt chunk rows", ylabel="Whole native iteration p50 (ms)")
    cost.legend(frameon=False)
    net.axhline(0, lw=1, color="#8497a0")
    net.tick_params(axis="x", rotation=55, labelsize=7)
    net.set(ylabel="Mixed overhead minus relocated prefill (ms)")
    fig.suptitle("Fixed resident prefixes and native rounds · Qwen3-8B BF16 · H200\n"
                 "MEASURED_PHYSICAL · † Diagnostic geometry drift")
    fig.tight_layout()
    save(fig, out, "07_native_prefill_opportunity")


def delivery(records, out):
    samples = [(r, s) for r in records for s in r["request_paths"] if s["gap_ms"]["reader_tokens"] > 34]
    if not samples:
        return
    stages = list(samples[0][1]["gap_added_ms"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    for record in records:
        tails = [s for r, s in samples if r is record]
        if not tails:
            continue
        setting = record["case"]
        if record["natural"]:
            setting += " EOS"
        elif "deadline" in record["epoch"]:
            setting = "16K/512 deadline"
        if "no-stats" in record["epoch"]:
            setting += " stats off"
        elif "-loop-" in record["epoch"]:
            setting += " loop clock"
        axes[0].scatter([s["gap_ms"]["retirement"] for s in tails], [s["gap_ms"]["reader_tokens"] for s in tails],
                        s=20, alpha=.7, label=f"{METHODS[record['method']]} {setting} · "
                        f"{record['gpus']} GPU, Q{record['qps']:g}, N{record['n']}"
                        + (" †" if record["evidence"] == "DIAGNOSTIC" else ""))
    axes[0].axvline(34, color=SLO_COLOR, ls="--", lw=1)
    axes[0].axhline(34, color=SLO_COLOR, ls="--", lw=1)
    axes[0].legend(fontsize=7, frameon=False)
    axes[0].set(xlabel="Matched engine retirement gap (ms)", ylabel="Client gap (ms)")
    group = [[s["gap_added_ms"][stage] for r, s in samples if r["evidence"] == "TRACE_ANALYSIS"] for stage in stages]
    if any(group):
        axes[1].boxplot(group, orientation="horizontal",
                        tick_labels=[stage.replace("_to_", " → ").replace("_", " ") for stage in stages])
        axes[1].axvline(0, color="#8497a0", lw=1)
        axes[1].set(xlabel="Added gap between the same adjacent tokens (ms)")
    else:
        axes[1].set_visible(False)
    fig.suptitle("Same-token retirement and streaming clocks · Qwen3-8B BF16 on H200\nTRACE_ANALYSIS · † DIAGNOSTIC")
    fig.tight_layout()
    save(fig, out, "14_engine_and_delivery_stalls")


def bounded_intervention(observations, out):
    candidates = []
    for obs in observations:
        if obs["observed"]["controller"] != "bounded-drain" or obs["method"] != "dflash":
            continue
        for role, worker in obs["workers"].items():
            first = next((r for r in worker.get("steps", []) if r["applied_mixed_cap"] == 0 and r["cap_bound"]), None)
            if first is not None:
                candidates.append((obs, role, worker, first))
    if not candidates:
        return
    obs, role, worker, first = next((r for r in candidates if r[0]["evidence"] == "TRACE_ANALYSIS"), candidates[0])
    time = first["schedule_ns"]
    wanted = [r for r in worker["steps"] if -80e6 <= r["schedule_ns"] - time <= 340e6]
    t = [(r["schedule_ns"] - time) / 1e6 for r in wanted]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 4.2), sharex=True)
    effects = [PHASE_COLORS["B"] if row["applied_mixed_cap"] == 0 else PHASE_COLORS["A"] for row in wanted]
    axes[0].vlines(t, 0, [r["prefill"] for r in wanted], colors=effects, lw=2)
    zero = [value for value, row in zip(t, wanted, strict=True) if row["applied_mixed_cap"] == 0]
    axes[0].scatter(zero, [0] * len(zero), marker="x", color=PHASE_COLORS["B"], label="Zero prefill budget")
    axes[0].legend(frameon=False)
    axes[0].set(ylabel="Scheduled prompt rows", yscale="symlog", ylim=(-10, 10000))
    axes[1].step(t, [r["active_decode"] for r in wanted], where="post", color="#304f64")
    axes[1].set(ylabel="Active decoders", xlabel="Time from first bounded-drain decision (ms)")
    fig.suptitle(f"First bounded-drain episode, {role} · DFlash K15 · {description([obs])}\n"
                 f"{obs['case']} · {obs['evidence']}")
    fig.tight_layout()
    save(fig, out, "10_11_bounded_drain_observed_timeline")


def drain_request_delays(completion, out):
    records = completion["bounded_drain_contrasts"]
    if not records:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, max(3.7, len(records) * .42 + 2.2)), sharey=True)
    labels = [f"{METHODS[r['method']]} · {'512' if r['case'].endswith('only') else '128'}"
              + (" †" if r["evidence"] == "DIAGNOSTIC" else "") for r in records]
    for ax, key, title in ((axes[0], "selected_decode_residence_delta_ms", "Drained decoder residence"),
                           (axes[1], "selected_head_ttft_delta_ms", "Other ready prompt TTFT")):
        for i, row in enumerate(records):
            deltas = row[key]
            if deltas["p50"] is None:
                continue
            color = "#8b9c9c" if row["evidence"] == "DIAGNOSTIC" else "#287d74"
            ax.plot([deltas["p50"], deltas["p95"]], [i, i], color=color, lw=1.8)
            ax.scatter(deltas["p50"], i, color=color, s=32)
            ax.scatter(deltas["p95"], i, facecolors="white", edgecolors=color, s=32)
        ax.axvline(0, lw=.9, color="#87999d")
        ax.set(xlabel="Bounded drain minus phase 128 (ms)", title=title)
    axes[0].set(yticks=np.arange(len(records)), yticklabels=labels)
    axes[0].invert_yaxis()
    fig.suptitle("Observed request differences after requested decode-only scheduling\n"
                 "Qwen3-8B BF16 · 2 H200 · 16K input · QPS 1.85 · N128 · Filled p50, open p95 · † Diagnostic")
    fig.tight_layout()
    save(fig, out, "11b_bounded_drain_request_delays")


def decision_matrix(records, out):
    if not records:
        return
    fig, ax = plt.subplots(figsize=(12, max(2.4, .52 * len(records) + 1.15)))
    ax.axis("off")
    data = [[r["track"], r["verdict"], r["evidence"]] for r in records]
    table = ax.table(cellText=data, colLabels=["Research track", "Decision", "Evidence"], bbox=[0, 0, 1, .88],
                     cellLoc="left", colWidths=[.31, .37, .32])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#d9e8e8" if row == 0 else "#f2f5f7" if row % 2 else "#e9eff1")
    ax.set_title("Phase straggler study outcome · Qwen3-8B BF16 on H200", fontsize=12)
    save(fig, out, "17_research_decisions")


def pareto(online, out):
    clusters = defaultdict(list)
    for row in online:
        if not row["name"].endswith("_observer") and row["n"] >= 64 and row["gpus"] in (2, 4):
            name = row["name"].removesuffix("_clean_before").removesuffix("_clean_after")
            clusters[row["gpus"], row["n"], row["qps"], row["trace_sha256"], name].append(row)
    matches = [(key, rows) for key, rows in clusters.items() if len({(r["method"], r["mode"], r["mixed_cap"],
                                                                    r["controller"], r["routing"]) for r in rows}) >= 2]
    if not matches:
        return
    key, rows = max(matches, key=lambda item: (len(item[1]), item[0][1]))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    colors = {}
    palette = list(plt.get_cmap("tab20").colors)
    for row in rows:
        x = row["ttft_ms"]["p95"] / 1000
        feasible = row["decoded_pass"] / row["n"] >= .95
        policy = row["controller"] or (f"phase {row['mixed_cap']}" if row["mixed_cap"] else row["mode"])
        label = f"{METHODS[row['method']]} {policy} {row['routing'] or ''}"
        color = colors.setdefault(label, palette[len(colors) % len(palette)])
        axes[0].scatter(x, row["positive_gap_ms"]["p99"], marker="o" if feasible else "x", label=label, color=color)
        axes[1].scatter(row["e2e_ms"]["p95"] / 1000, row["goodput"], marker="o" if feasible else "x",
                        color=color)
    axes[0].set(xlabel="TTFT p95 (s)", ylabel="Positive gap p99 (ms)")
    axes[1].set(xlabel="E2E p95 (s)", ylabel="Joint goodput (req/s)")
    handles, names = axes[0].get_legend_handles_labels()
    unique = dict(zip(names, handles, strict=True))
    axes[0].legend(unique.values(), unique.keys(), frameon=False, fontsize=7)
    fig.suptitle(f"{key[4]} · Qwen3-8B BF16 · {key[0]} H200 · QPS {key[2]:g} · N{key[1]}\n"
                 "MEASURED_ONLINE · Crosses miss the 95% decode attainment gate")
    fig.tight_layout()
    save(fig, out, "16_native_online_pareto")


def four_gpu_pareto(online, out):
    cases = defaultdict(list)
    for row in online:
        if (row["gpus"] == 4 and row["method"] == "dflash" and row["n"] == 128
                and row["name"].startswith("mixed512") and row["evidence"] == "MEASURED_ONLINE"):
            cases[row["qps"], row["trace_sha256"]].append(row)
    if len(cases) < 2 or not any(r["mode"] == "pd" for group in cases.values() for r in group):
        return
    fig, axes = plt.subplots(len(cases), 2, squeeze=False, figsize=(11.0, 3.0 * len(cases) + 1.6))
    artists = {}
    palette = list(plt.get_cmap("tab20").colors)
    colors = palette[::2] + palette[1::2]
    for ((qps, _), group), (stall, serving) in zip(sorted(cases.items()), axes, strict=True):
        for row in group:
            if row["mode"] == "pd":
                label = f"Packed {row['prefill_workers']}P{row['decode_workers']}D"
            elif "service-mean-only" in row["epoch"]:
                label = "Phase 128 + mean service"
            else:
                label = native_policy_label(row)
            color, _ = artists.get(label, (colors[len(artists) % len(colors)], None))
            marker = "o" if row["decoded_pass"] / row["n"] >= .95 else "x"
            point = stall.scatter(row["ttft_ms"]["p95"] / 1000, row["positive_gap_ms"]["p99"], color=color, marker=marker)
            serving.scatter(row["e2e_ms"]["p95"] / 1000, row["goodput"], color=color, marker=marker)
            artists[label] = color, point
        stall.set(xlabel="TTFT p95 (s)", ylabel="Positive gap p99 (ms)", title=f"Offered QPS {qps:g}")
        serving.set(xlabel="E2E p95 (s)", ylabel="Joint goodput (req/s)")
    fig.legend([point for _, point in artists.values()], list(artists), ncol=3, frameon=False,
               loc="lower center", fontsize=7.5)
    fig.suptitle("Equal-budget aggregate and packed PD · Qwen3-8B BF16 · DFlash K15\n"
                 "4 H200 · matched documents/conversations · fixed 512 · N128 · MEASURED_ONLINE · × misses Decode SLO")
    fig.tight_layout(rect=(0, .13, 1, .95))
    save(fig, out, "16b_four_gpu_pareto")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--analysis", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18})
    args.out.mkdir(parents=True, exist_ok=True)
    parsed = load(args.analysis / "online.json")
    timeline_file = args.analysis / "timeline.json"
    timed = load(timeline_file)["observations"] if timeline_file.exists() else parsed["observations"]
    timeline(timed, args.out)
    episodes(parsed["observations"], args.out)
    phase_summary(parsed["observations"], args.out)
    phase_comparison(parsed["observations"], args.out)
    queued_work(parsed["observations"], args.out)
    output_only(parsed["observations"], args.out)
    yield_and_fairness(parsed["observations"], args.out)
    pareto(parsed["online"], args.out)
    four_gpu_pareto(parsed["online"], args.out)
    bounded_intervention(timed, args.out)
    strong_references(parsed["online"], args.out)
    drain_by_decoder(parsed["online"], args.out)
    completion_file = args.analysis / "externality.json"
    if completion_file.is_file():
        completion = load(completion_file)
        externality(completion, args.out)
        placement(completion, args.out)
        completion_variance(completion, args.out)
        placement_distributions(completion, args.out)
        drain_request_delays(completion, args.out)
    if (paired_file := args.analysis / "paired.json").is_file():
        contrasts = load(paired_file)
        placement_fairness(contrasts, args.out)
        service_feature_ablation(contrasts, args.out)
    for name, plot in (("physical", physical), ("delivery", delivery),
                       ("verdicts", decision_matrix)):
        path = args.analysis / f"{name}.json"
        if path.is_file():
            plot(load(path), args.out)


if __name__ == "__main__":
    main()
