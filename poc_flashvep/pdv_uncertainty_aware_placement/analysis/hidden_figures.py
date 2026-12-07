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


def matched_policies(path, out):
    data=read(path)
    if data["scope"]!="ACTUAL_NATIVE_PROFILE_ABLATION_AND_SEPARATE_CONFIRMATION":
        raise ValueError("Use the actual profiling and independent confirmation audit.")
    valid=[c for c in data["confirmation"] if not c["missing_layouts"]]
    if not valid:
        return
    policies=(
        ("B1_FixedHybrid","Fixed hybrid"),
        ("profile_tri","TriInfer-style"),
        ("profile_emp","Empirical replay"),
        ("profile_halving","Original halving"),
        ("profile_generic","Generic adaptive"),
        ("profile_queue","User queue"),
        ("profile_phase","User + V queue"),
        ("profile_incumbent_generic","Incumbent first"),
        ("profile_hidden_ready","Observed D/V + ready"),
        ("profile_hidden_cadence","+ expected release"),
        ("profile_hidden_search","+ recurrent path"),
    )
    rows=[]
    labels=[]
    caps=set()
    fig, axes=plt.subplots(1,2,figsize=(10.0,4.9),sharey=True)
    for key,label in policies:
        matches=[(c["experiment"],c["restricted_best"],c["diagnostic_layouts"],c["methods"][key])
                 for c in valid if key in c["methods"]]
        if not matches:
            continue
        amounts={(r["profiling_gpu_s"],r["profiling_cap_gpu_s"]) for _,_,_,r in matches}
        if len(amounts)!=1:
            raise ValueError("Each reserved profiling decision is charged once.")
        cost,cap=amounts.pop()
        y=len(labels)
        labels.append(label)
        color=PALETTE[2] if key.startswith("profile_hidden_") else PALETTE[0]
        if cost is not None:
            axes[0].barh(y,cost,color=color,alpha=.82,height=.63)
            caps.add(cap)
        else:
            axes[0].text(20,y,"Prior calibration; no new probe",va="center",fontsize=8)
        observed=False
        for j,(exp,best,diagnostic,r) in enumerate(matches):
            rows.append(dict(policy=key, label=label, experiment=exp,
                restricted_best=best, runtime_diagnostic=r["key"] in diagnostic, **r))
            if r["regret"] is not None:
                observed=True
                axes[1].scatter(100*r["regret"],y+.16*(j-(len(matches)-1)/2),
                                color=color,marker="x" if r["key"] in diagnostic else
                                ("o" if j==0 else "s"),s=34)
        if not observed:
            axes[1].text(2,y,"No eligible measured reference",va="center",fontsize=8)
    if len(caps)==1 and None not in caps:
        axes[0].axvline(next(iter(caps)),color="#666666",lw=1,ls="--",label="Registered cap")
        axes[0].legend(frameon=False,fontsize=8,loc="upper right")
    axes[0].set_yticks(range(len(labels)),labels)
    axes[0].invert_yaxis()
    axes[1].set_xlim(-5,105)
    axis(axes[0],"Actual profiling reservation",xlabel="GPU-seconds (not kernel time)")
    axis(axes[1],"Independent confirmation",xlabel="Restricted placement regret (%)")
    noun="start" if len(valid)==1 else "starts"
    fig.suptitle(f"Matched-cap profile ablation · {len(valid)} complete Native {noun}",fontsize=11)
    artifact(out,"16_hidden_policy_native_profile_vs_regret",fig,rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--axes",type=Path,action="append",default=[])
    parser.add_argument("--matched",type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.ablation, args.out)
    for source in args.axes:
        native_axes(source,args.out,source.parent.parent.name)
    if args.matched:
        matched_policies(args.matched,args.out)
    save(args.out/"hidden_figure_sources.json", dict(input_sha256=sha(args.ablation),
        generator_sha256=sha(Path(__file__)), source=str(args.ablation),
        axes_inputs={str(p):sha(p) for p in args.axes},
        matched_input={str(args.matched):sha(args.matched)} if args.matched else {},
        outputs={p.name:sha(p) for p in args.out.iterdir() if p.name.startswith(("13_","15_","16_"))}))


if __name__ == "__main__":
    main()
