"""Plot historical as-of risk ablations without claiming a Native placement gain."""

import argparse
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..evidence_figures import PALETTE, artifact, axis, plt, read


MODES = (
    ("v_only", "V queue", "o"), ("user", "User queue", "s"),
    ("user_dv_ready", "User + D/V + ready", "v"),
    ("user_dv_cadence", "+ release cadence", "D"),
    ("user_dv_search", "+ recurrent path", "^"),
)
CUTS = (32, 64, 128)


def render(source, out):
    data = read(source)
    analyses = [data["results"][f"{n}_deadline"] for n in CUTS]
    rows = []
    effects = []
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.15))
    for i, (k, title, marker) in enumerate(MODES):
        outcome = [r["summaries"][k] for r in analyses]
        for n, record in zip(CUTS, outcome, strict=True):
            rows.append(dict(cut=n, model=k, positive_count=record["positive"],
                negative_count=record["n"]-record["positive"], n=record["n"], groups=record["groups"],
                false_feasible=record["false_feasible"], false_infeasible=record["false_infeasible"],
                brier=record["brier"], scope="HISTORICAL_AS_OF_PREDICTION"))
        axes[0].plot(range(len(CUTS)), [100*r["false_feasible"]/r["positive"] for r in outcome],
                     marker=marker, color=PALETTE[i], label=title)
    axes[0].set_xticks(range(len(CUTS)), CUTS)
    axis(axes[0], "Missed long-window failures",
         "False-feasible / actual failures (%)", "Arrival prefix (requests)")
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    for i, title in enumerate(("Release cadence vs ready", "Recurrent path vs cadence")):
        series = [(r["brier_delta_vs_ready"]["user_dv_cadence"] if i == 0
                   else r["brier_delta_search_vs_cadence"]) for r in analyses]
        for j, (n, r) in enumerate(zip(CUTS, series, strict=True)):
            v = r["mean_group_delta"]
            lo, hi = r["ci95"]
            y = j+.11*(2*i-1)
            axes[1].errorbar(v, y, xerr=[[v-lo],[hi-v]], capsize=3,
                marker="oD"[i], color=PALETTE[3+i], label=title if j == 0 else None)
            effects.append(dict(cut=n, contrast=title, n=r["arms"], groups=r["groups"],
                mean_group_brier_difference=v, ci95_low=lo, ci95_high=hi,
                scope="HISTORICAL_AS_OF_PREDICTION"))
    axes[1].set_yticks(range(len(CUTS)), CUTS)
    axes[1].axvline(0, color="#555b62", lw=1, ls="--")
    axis(axes[1], "Added information by prefix",
         "Arrival prefix (requests)", "Group mean Brier difference (lower is better)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Historical as-of prediction (151 arms; 87 failures); not a live placement comparison", fontsize=11)
    artifact(out, "13_hidden_demand_prefix_ablation", fig, rows + effects)


def native_axes(path, out, tag):
    data=read(path)
    if data["scope"]!="MEASURED_NATIVE_DEVELOPMENT_WITH_AS_OF_PREFIX_RECONSTRUCTION":
        raise ValueError("Use actual Native interventions for the release chart.")
    if not data["arms"]:
        return
    rows=[]
    fig,axes=plt.subplots(1,3,figsize=(12.2,3.65))
    keys=("released_v_per_s_since_previous_cut","d_pending_rpcs","v_pending_rpcs")
    labels=(("Verification arrival by interval","Submitted V candidates/s"),
            ("Decode backlog","Outstanding D RPCs"),
            ("Verification backlog","Outstanding V RPCs"))
    limits={"pv_ref":"PV/D · D limit 64","pv_d12":"PV/D · D limit 12",
            "full_ref":"Full · D64 / V48","full_d12":"Full · D12 / V48","full_v2":"Full · D64 / V2"}
    for i,arm in enumerate(data["arms"]):
        practical=arm["warm_qualified"] and arm["jit_qualified"]
        for a in arm["prefixes"]:
            rows.append(dict(case=arm["case"],runtime_qualified=practical,
                             raw_sha256=arm["raw_sha256"],**a))
        for ax,key,(title,ylabel) in zip(axes,keys,labels,strict=True):
            ax.plot([a["arrival_prefix"] for a in arm["prefixes"]],
                    [a[key] for a in arm["prefixes"]],color=PALETTE[i],marker="o",
                    ls="-" if practical else "--",label=limits.get(arm["case"],arm["case"])+
                    ("" if practical else " (diagnostic)"))
            ax.set_xticks(sorted({a["arrival_prefix"] for a in rows}))
            axis(ax,title,ylabel,"Requests already offered")
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Native development controls: as-of client events, not GPU execution time",fontsize=11)
    artifact(out,"15_hidden_native_release_"+tag,fig,rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--axes",type=Path,action="append",default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.ablation, args.out)
    for source in args.axes:
        native_axes(source,args.out,source.parent.parent.name)
    save(args.out/"hidden_figure_sources.json", dict(input_sha256=sha(args.ablation),
        generator_sha256=sha(Path(__file__)), source=str(args.ablation),
        axes_inputs={str(p):sha(p) for p in args.axes},
        outputs={p.name:sha(p) for p in args.out.iterdir() if p.name.startswith(("13_","15_"))}))


if __name__ == "__main__":
    main()
