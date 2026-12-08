"""Render locked Native family comparisons without mixing different support."""

import argparse
from collections import defaultdict
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..compare_profiles import OBJECTIVE
from ..evidence_figures import PALETTE, POLICIES, artifact, axis, plt, read


def complete(reports):
    groups = defaultdict(list)
    occupied = set()
    for report in reports:
        doc = read(report)
        if doc["scope"] != "MEASURED_NATIVE_HELD_OUT":
            raise ValueError("Use locked Native results.")
        for cell in doc["cells"]:
            ident = cell["experiment"]
            if ident in occupied:
                raise ValueError(f"Duplicate final start: {ident}.")
            occupied.add(ident)
            if not cell["missing_layouts"] and cell["metrics"]:
                groups[cell["family"]].append(cell)
    return groups


def layout_pairs(out, families):
    labels = []
    data = []
    policies = ("B1_FixedHybrid", "profile_tri", "profile_incumbent_generic", "profile_phase")
    for family, cells in sorted(families.items()):
        c0 = cells[0]
        labels.append(f'{c0["pair"].upper()} · {len(c0["gpus"])} GPUs\n{family}')
        for c in cells:
            for policy in policies:
                k = c["choices"].get(policy)
                base = c["metrics"][c["choices"]["B0_Agg"]]
                d = c["metrics"].get(k)
                if d is None or not d["qualified_warm"] or not base["qualified_warm"]:
                    continue
                if d["p95_ms"] is None or not base["p95_ms"]:
                    continue
                data.append(dict(family=family, experiment=c["experiment"], policy=policy, choice=k,
                    agg=c["choices"]["B0_Agg"], qps=c["qps"], n=c["count"],
                    candidate_p95_ms=d["p95_ms"], agg_p95_ms=base["p95_ms"],
                    p95_ratio=d["p95_ms"]/base["p95_ms"],
                    goodput_common_difference=d["goodput"]-base["goodput"],
                    both_eligible=d["eligible"] and base["eligible"],
                    eligible=d["eligible"], agg_eligible=base["eligible"],
                    ni_against_agg_in_start=d["paired_quality"]["establishes_noninferiority"],
                    candidate_raw_sha256=d["sha256"], agg_raw_sha256=base["sha256"]))
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.1, 1.6+.54*len(labels))), sharey=True)
    for i, policy in enumerate(policies):
        for j, f in enumerate(sorted(families)):
            rr = [row for row in data if row["policy"] == policy and row["family"] == f]
            for k, row in enumerate(rr):
                y = j+(i-1.5)*.155+(k-(len(rr)-1)/2)*.025
                for ax, key in zip(axes, ("p95_ratio","goodput_common_difference"), strict=True):
                    ax.scatter(row[key], y, color=PALETTE[i] if row["both_eligible"] else "none",
                        edgecolor=PALETTE[i], marker="oDsv"[i], s=32, zorder=3)
    axes[0].set_yticks(range(len(labels)),labels,fontsize=8)
    axes[0].invert_yaxis()
    axes[0].axvline(1., ls="--", lw=1., color="#555b62")
    axes[1].axvline(0., ls="--", lw=1., color="#555b62")
    axis(axes[0],"Final latency vs tuned aggregation",xlabel="Selected p95 / Agg p95")
    axis(axes[1],"Deadline completion difference",xlabel="Selected − Agg (answers/s)")
    for i,name in enumerate(("Fixed hybrid","TriInfer-style","Incumbent: general","V backlog")):
        axes[1].scatter([],[],color=PALETTE[i],marker="oDsv"[i],label=name)
    axes[1].legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(1.,1.))
    fig.suptitle("Locked Native pairs; open markers have at least one ineligible arm",fontsize=11)
    artifact(out,"11_paired_native_vs_tuned_aggregation",fig,data)


def cost_tradeoff(out, families):
    modes=("tri","emp","halving","generic","queue","long","joint_scout",
           "phase","burst","incumbent_generic","incumbent_phase")
    if not families:
        return
    fig,axes=plt.subplots((len(families)+2)//3,3,squeeze=False,
                          figsize=(12.2,3.55*((len(families)+2)//3)))
    output=[]
    for ax,(family,cells) in zip(axes.flat,sorted(families.items())):
        for i, mode in enumerate(modes):
            matched=[c for c in cells if mode in c["profiling"] and c["profiling"][mode]["observed"]]
            if not matched:
                continue
            p=matched[0]["profiling"][mode]
            if any(p!=c["profiling"][mode] for c in matched):
                raise ValueError(f"{family}/{mode} changed its one-time charge.")
            r=[c["results"][OBJECTIVE]["methods"]["profile_"+mode]["regret"] for c in matched]
            vals=[v for v in r if v is not None]
            output.append(dict(family=family, policy=mode, evaluated_starts=len(matched),
                eligible_reference_starts=len(vals), choice=matched[0]["choices"]["profile_"+mode],
                cap_gpu_s=p["budget_gpu_s"], total_gpu_s=p["total_gpu_s"],
                within_budget=p["within_budget"], max_regret=max(vals) if vals else None))
            if vals:
                x=p["total_gpu_s"]/p["budget_gpu_s"]
                color=PALETTE[i%len(PALETTE)]
                ax.scatter(x,100*max(vals),s=40,marker="oDv^P"[i//3],color=color,zorder=3)
                ax.vlines(x,100*min(vals),100*max(vals),color=color,alpha=.55,lw=1)
        ax.axvline(1,ls="--",lw=1,color="#555b62")
        axis(ax,family,"Worst observed regret (%)","Actual GPU-s / registered cap")
        ax.set_ylim(-5,106)
    for ax in list(axes.flat)[len(families):]:
        ax.axis("off")
    if not output:
        plt.close(fig)
        return
    for i,mode in enumerate(modes):
        if any(row["policy"]==mode and row["max_regret"] is not None for row in output):
            axes.flat[0].scatter([],[],label=POLICIES.get(mode,mode),color=PALETTE[i%len(PALETTE)],
                                 marker="oDv^P"[i//3],s=35)
    handles,labs=axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles,labs,loc="lower center",bbox_to_anchor=(.5,-.055),frameon=False,ncol=4,fontsize=8)
    fig.suptitle("One-time cold profiling cost and within-family observed regret range",fontsize=11)
    artifact(out,"12_profile_cost_vs_observed_regret",fig,output)


def scale_checkpoints(out, families):
    wanted=("core2a_q3p05","core3a_q4p1","core4a_q4p65","scale6a_q5p75","scale8a_q7p25")
    panels=[families[k] for k in wanted if k in families]
    if not panels:
        return
    roles=(("B0_Agg","Tuned aggregation"),("B1_FixedHybrid","Fixed hybrid"),
           ("measured_full","Measured Full PDV"),("profile_tri","TriInfer-style"),
           ("profile_queue","User-queue adaptive"))
    labels=[]
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10.8,3.95),sharex=True)
    for j, cells in enumerate(panels):
        baseline=cells[0]
        gpus=len(baseline["gpus"])
        labels.append(f'{gpus} GPUs\n{baseline["qps"]:.2f} req/s')
        for i,(m,label) in enumerate(roles):
            for k,c in enumerate(cells):
                chosen="full" if m=="measured_full" else c["choices"].get(m)
                r=c["metrics"].get(chosen)
                if r is None:
                    continue
                if (c["pair"]!="m1" or c["algorithm"]!="beam" or c["width"]!=4 or
                        c["interval"]!=1 or c["deadline"]!=30 or len(c["gpus"])!=gpus):
                    raise ValueError("Use only the registered M1 Beam4 sizing frames.")
                row=dict(family=c["family"],experiment=c["experiment"],policy=m,choice=chosen,
                    gpus=gpus,qps=c["qps"],count=r["count"],on_time=r["on_time"],
                    deadline_pass=r["on_time"]/r["count"],
                    correct_answers_per_gpu_s=r["correct_goodput_common"]/gpus,
                    runtime_qualified=r["qualified_warm"],eligible=r["eligible"],raw_sha256=r["sha256"])
                rows.append(row)
                x=j+(i-2)*.104+(k-(len(cells)-1)/2)*.026
                for ax,key in zip(axes,("deadline_pass","correct_answers_per_gpu_s"),strict=True):
                    v=row[key]*(100 if key=="deadline_pass" else 1)
                    color=PALETTE[i]
                    if not r["qualified_warm"]:
                        ax.scatter(x,v,marker="x",color=color,s=32)
                    else:
                        ax.scatter(x,v,marker="o" if r["eligible"] else "s",edgecolor=color,
                            facecolor=color if r["eligible"] else "none",s=31)
    for ax in axes:
        ax.set_xticks(range(len(labels)),labels,fontsize=8)
    axes[0].axhline(90.,color="#666666",ls=":",lw=1)
    axis(axes[0],"30 s verification completion","On-time verified / offered (%)")
    axis(axes[1],"Correct verified output per allocated GPU","Correct answers / GPU-second")
    for i,(_,label) in enumerate(roles):
        axes[1].scatter([],[],label=label,color=PALETTE[i],s=30)
    axes[1].legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(1.,1.))
    fig.suptitle("Registered sizing frames: offered rates differ across GPU budgets\n"
                 "● Deadline-eligible    □ Not eligible    × Runtime diagnostic",
                 fontsize=11)
    artifact(out,"18_registered_gpu_budget_checkpoints",fig,rows)


def demand_forecast(out, source, families):
    d=read(source)
    if d["scope"]!="FROZEN_FORECAST_ON_LOCKED_NATIVE":
        raise ValueError("Use a registered forecast evaluated against Native arms.")
    models=("D1","D4","D6")
    dimensions=(("d_tokens","Generator output tokens"),("v_candidates","Verifier candidates"),
                ("v_input","Verifier input tokens"))
    relevant=[r for r in d["rows"] if r["family"] in families and
              r["model"] in models and r["warm_qualified"]]
    keys=sorted({r["family"] for r in relevant})
    if not keys:
        return
    source_rows=[]
    fig,axes=plt.subplots(1,3,figsize=(11.2,max(3.,.48*len(keys)+1.6)),sharey=True)
    for j,f in enumerate(keys):
        for i,m in enumerate(models):
            values=[r for r in relevant if r["family"]==f and r["model"]==m]
            for k,r in enumerate(values):
                yy=j+(i-1)*.19+(k-(len(values)-1)/2)*.045
                for ax,(name,title) in zip(axes,dimensions,strict=True):
                    if name not in r["signed_error"]:
                        continue
                    e=100*r["signed_error"][name]
                    ax.scatter(e,yy,color=PALETTE[i],marker="oDs"[i],s=28)
                    source_rows.append(dict(family=f,experiment=r["experiment"],model=m,
                        dataset=r["dataset"],metric=name,signed_error_percent=e,
                        predicted=r["predicted"][name],measured=r["measured"][name],
                        forecast_sha256=r["forecast_sha256"]))
    for ax,(_,title) in zip(axes,dimensions,strict=True):
        ax.axvline(0,ls=":",lw=1,color="#666666")
        axis(ax,title,xlabel="Signed error (%)")
    axes[0].set_yticks(range(len(keys)),keys,fontsize=8)
    axes[0].invert_yaxis()
    for i,label in enumerate(("Previous search-aware","Joint model","Joint model + paid scout")):
        axes[2].scatter([],[],label=label,color=PALETTE[i],marker="oDs"[i],s=28)
    axes[2].legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(1.,1.))
    fig.suptitle("Frozen demand forecasts on runtime-qualified held-out aggregation",fontsize=11)
    artifact(out,"19_heldout_demand_forecast_errors",fig,source_rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--heldout",type=Path,action="append",required=True)
    p.add_argument("--forecast",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    data=complete(a.heldout)
    layout_pairs(a.out,data)
    cost_tradeoff(a.out,data)
    scale_checkpoints(a.out,data)
    if a.forecast:
        if not set(read(a.forecast)["heldout_sha256"].values())<={sha(q) for q in a.heldout}:
            p.error("The forecast inputs must be among the same locked Native results.")
        demand_forecast(a.out,a.forecast,data)
    save(a.out/"paper_figure_sources.json",dict(inputs={str(p):sha(p) for p in a.heldout},
         generator_sha256=sha(Path(__file__)),
         forecasts={str(a.forecast):sha(a.forecast)} if a.forecast else {},
         outputs={p.name:sha(p) for p in a.out.iterdir() if p.name.startswith(("11_","12_","18_","19_"))}))


if __name__=="__main__":
    main()
