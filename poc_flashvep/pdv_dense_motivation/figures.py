"""Draw English advisor figures with explicit evidence scope and vector output."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from .viewer import clip_trace, group_key
from .feedback_controls import results as release_results
from .residency import active_verifiers, compare as by_residency
from .paired import complete_warm
from ..pd_tts_salience_workload_reduction.serve import sha


PHASE = {"p":"#2578a3", "d":"#2a855d", "pd":"#347c84", "v":"#af4e28", "host":"#b6c2ca"}
ARM = {
    "pdv/pdv":"Agg DP2", "pd/v":"PD/V", "p/dv":"P/DV", "pv/d":"PV/D",
    "pdv/pdv/pdv":"Agg DP3", "p/d/v":"Full PDV", "pd/pd/v":"Hybrid (PD)(PD)(V)",
}
MODEL = {"pilot_m1_pd_v":"M1", "m1_dense_calibration":"M1", "pilot_m2_pd_v":"M2",
         "m3_screen_pair":"M3", "m4_characterization":"M4", "m5_characterization":"M5"}


def save(fig, out, name, caption):
    fig.text(.055, .012, caption, color="#455c6e", fontsize=8.0, ha="left", wrap=True)
    fig.tight_layout(rect=(0,.055,1,.96))
    fig.savefig(out/f"{name}.png", dpi=185, facecolor="white")
    fig.savefig(out/f"{name}.pdf", facecolor="white")
    plt.close(fig)


def figure_csv(out, name, fields, rows):
    with (out/f"{name}.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def stat_cells(rows):
    choices = []
    for key, label in MODEL.items():
        matched = [r for r in rows if r["experiment"]==key and "/".join(r["layout"])=="pd/v"
                   and r["arm"].endswith("_low") and r["arm"].startswith(("beam", "bon"))
                   and r["complete"]>0]
        for policy in ("bon","beam"):
            candidates = sorted((r for r in matched if r["algorithm"]==policy),
                                key=lambda r:(not complete_warm(r),abs(r["width"]-4),
                                              r["verify_every"] or 1,-r["count"],r["path"]))
            if candidates:
                r = candidates[0]
                choices.append((f"{label} · {policy.upper()} {r['width']}", r))
    # Prefer the new, instrumented M1 Beam record if both tests are available.
    return dict(choices)


def exposure(arms, physical, out):
    fig, (ax, px) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios":[1.55, 1]})
    fig.suptitle("1  Execution cost: wall exposure and physical kernel demand", x=.05, ha="left", fontweight="bold")
    ids = list(arms)
    bottom = np.zeros(len(ids))
    for key in ("p","d","pd","v","host"):
        series = [arms[name]["workload"]["critical_path_mean_ms"].get(key,0)/1000 for name in ids]
        if not any(series):
            continue
        ax.bar(ids, series, bottom=bottom, color=PHASE[key], label=key.upper())
        bottom += np.array(series)
    ax.tick_params(axis="x", labelrotation=25)
    ax.set_ylabel("Mean exposed critical path (s / completed answer)")
    ax.set_title("Measured host RPC path")
    ax.legend(frameon=False,ncols=3)
    valid=[x for x in physical if x.get("qualified")]
    if valid:
        px.barh([x["label"] for x in valid], [x["value"] for x in valid], color="#236f84")
        px.set_xlabel("GPU kernel-active time (s / offered request)")
        px.set_title("Qualified role capture(s)")
    else:
        px.text(.5,.52,"No qualified physical estimate\nin this report", ha="center", va="center",
                transform=px.transAxes)
        px.set_xticks([]); px.set_yticks([])
        px.set_title("Kernel-demand evidence")
    name="fig1_execution_cost"
    save(fig,out,name,"Host intervals include queueing and transport. PD is not split when both phases execute on one worker.")
    hosts=[[label,"MEASURED_HOST_TRACE",r["path"],r["sha256"],r["count"],r["complete"],phase,ms/1000,
            "seconds per completed answer"]
           for label,r in arms.items() for phase,ms in r["workload"]["critical_path_mean_ms"].items()]
    kernels=[[r["label"],"MEASURED_GPU_TRACE",r["source"],r["source_sha256"],r["cohort"],None,None,
              r["value"],"kernel-active seconds per offered request"] for r in valid]
    figure_csv(out,name,["series","scope","source","sha256","offered","completed","phase","value","unit"],
               hosts+kernels)


def kernel_probes(raw,out):
    labels={"physical_m1_p_isolation":"8B P", "physical_m1_d_isolation":"8B D",
            "physical_m3_p_isolation":"14B P", "physical_m3_d_isolation":"14B D",
            "profile_v_m1_gpu7":"7B Scoring V", "profile_v_m5_gpu7":"34B Scoring V"}
    measurements=[]
    for folder,label in labels.items():
        filename="scoring_profile.json" if folder.startswith("profile_v_") else "physical.json"
        path=raw/folder/filename
        if not path.exists():
            continue
        groups=json.loads(path.read_text())["groups"]
        measurements.append((label,path,groups))
    if not measurements:
        return
    fig,axes=plt.subplots(1,len(measurements),figsize=(max(7,2.5*len(measurements)),4.45),
                          sharey=True,squeeze=False)
    fig.suptitle("1-B  Isolated kernel controls after observer qualification",x=.06,ha="left",fontweight="bold")
    table=[]
    for ax,(label,path,groups) in zip(axes.ravel(),measurements,strict=True):
        digest=sha(path)
        for i,bucket in enumerate(sorted({r["bucket"] for r in groups})):
            cells=[r for r in groups if r["bucket"]==bucket and r["qualified"]]
            if cells:
                ax.scatter([r["batch"] for r in cells],[r["kernel_union_ms"]["p95"] for r in cells],
                           color=("#2778a3","#b3552a")[i%2],label=bucket.title())
            for r in cells:
                table.append([label,str(path.relative_to(raw)),digest,bucket,r["batch"],
                              r["mean_input_tokens"],r["kernel_union_ms"]["p95"]])
        shown=sum(r["qualified"] for r in groups)
        ax.set_title(f"{label}\n{shown}/{len(groups)} cells qualified",fontsize=9.5)
        if shown:
            ax.legend(fontsize=7,frameon=False)
        ax.set_yscale("log")
        ax.set_xlabel("Batch size");ax.grid(axis="y",alpha=.2)
    axes[0,0].set_ylabel("GPU kernel-active p95 (ms per batch)")
    save(fig,out,"fig1b_kernel_controls","Native isolated probes. Inputs, operations and profile windows differ. These cells do not establish online P/D/V demand shares.")
    with (out/"fig1b_kernel_controls.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["phase_model","receipt","sha256","bucket","batch","mean_input_tokens","kernel_p95_ms"])
        w.writerows(table)


def device_activity(raw,out):
    trials = []
    names = {"profile_m1_gpm_g1": "M1 · Full PDV · every step",
             "profile_m1_gpm_g4": "M1 · Full PDV · every 4 steps",
             "profile_m1_gpm_slow": "M1 · Full PDV · 500 ms GPM",
             "profile_m4_gpm_45": "M4 · PD/V · every 2 steps"}
    for folder,label in names.items():
        path=raw/folder/"gpm_summary.json"
        if path.is_file():
            receipt=json.loads(path.read_text())
            if receipt["qualified"]:
                trials.append((path,label,receipt))
    if not trials:
        return
    fig, axes=plt.subplots(1,len(trials),figsize=(max(5,len(trials)*4.05),4.05),
                           sharey=True,squeeze=False)
    fig.suptitle("1-C  Exclusive-device activity under live verification search",x=.05,ha="left",fontweight="bold")
    records=[]
    for ax,(path,label,r) in zip(axes[0],trials,strict=True):
        phases=list(r["devices"])
        for i,(name,text) in enumerate((("graphics_active_pct","Graphics/compute active"),
                                        ("sm_busy_pct","SM busy"),("dram_bw_pct","DRAM bandwidth"))):
            values=[r["devices"][phase][name]["value_pct"] if
                    r["devices"][phase][name]["coverage"]>=.98 else None for phase in phases]
            good=[(j+i*.235-.235,v) for j,v in enumerate(values) if v is not None]
            if good:
                ax.bar([k for k,_ in good],[v for _,v in good],width=.2, label=text)
            for phase,value in zip(phases,values,strict=True):
                metric=r["devices"][phase][name]
                records.append([str(path.relative_to(raw)),r["sample_sha256"],r["n"],phase,name,
                                metric["coverage"],value,metric["observed_weighted_s"]])
        ax.set_xticks(np.arange(len(phases)),["PD" if x=="agg" else x.upper() for x in phases])
        ax.set_title(label,fontsize=9.5);ax.set_ylim(0,105);ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(fontsize=7.5,frameon=False)
    axes[0,0].set_ylabel("Device counter (%)")
    save(fig,out,"fig1c_device_activity","NVML GPM, full sample windows on exclusive GPUs. These are not kernel intervals or evidence of overlap.")
    with (out/"fig1c_device_activity.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["receipt","sample_sha256","offered","role","metric","coverage",
                                    "value_pct","integrated_counter_seconds"]);w.writerows(records)


def rounded(ax, x, y, label, color, width=.148):
    patch=FancyBboxPatch((x-width/2,y-.06),width,.12,boxstyle="round,pad=.015",
                         facecolor=color, linewidth=0, transform=ax.transAxes)
    ax.add_patch(patch)
    ax.text(x,y,label,ha="center",va="center",transform=ax.transAxes,color="white",fontsize=9)


def dependency(arms, out):
    fig,(top, bot)=plt.subplots(2,1,figsize=(11,5.2),gridspec_kw={"height_ratios":[1,1.35]})
    fig.suptitle("2  Verification feeds the next search round",x=.05,ha="left",fontweight="bold")
    top.set_axis_off()
    for i, (name, phases) in enumerate((("PD",["P","D"]),("EPD",["E","P","D"]),
                                        ("PDV search",["P","D₁","V₁","D₂","V₂"]))):
        y=.82-.30*i
        top.text(.02,y,name,transform=top.transAxes,va="center",fontweight="bold")
        points=[.22+.16*j for j in range(len(phases))]
        for at, p in zip(points,phases):
            rounded(top,at,y,p,PHASE.get(p[0].lower(),"#526879"),width=.09)
        for a,b in zip(points,points[1:]):
            top.annotate("",xy=(b-.05,y),xytext=(a+.05,y),xycoords="axes fraction",
                         arrowprops=dict(arrowstyle="->",color="#42596a",linewidth=1.4))
    top.text(.99,.04,"Conceptual dependency diagram",ha="right",transform=top.transAxes,color="#677a89")
    rows=[(name,x) for name,x in arms.items() if x["algorithm"]=="beam"]
    if rows:
        names=[name for name,_ in rows]
        # Only calls with an actual generator descendant count as gates.
        bot.bar(names,[r["feedback"]["feedback_gates_per_completed"]["p50"] for _,r in rows],color="#ac552d")
        bot.set_ylabel("Blocking V → G gates (p50 / answer)")
    else:
        bot.text(.5,.5,"No repeated search trace",ha="center",transform=bot.transAxes)
    bot.set_title("Measured search dependencies")
    name="fig2_recurrent_dependency"
    save(fig,out,name,"A request's verification gate does not imply that the decode GPU is idle.")
    figure_csv(out,name,["series","source","sha256","completed","blocking_gates_p50"],
               ([label,r["path"],r["sha256"],r["complete"],r["feedback"]["feedback_gates_per_completed"]["p50"]]
                for label,r in rows))


def matched_feedback(rows,out):
    pairs=[r for r in by_residency(rows)["fixed_feedback_pairs"]
           if r["exact_work_and_completion"] and len(r["routes"])==3]
    if not pairs:
        return
    repeated=[r for r in pairs if r["experiment"].startswith("control_vroute_")]
    shown=repeated or pairs
    routes={"pv":("V with P","#357c9d"),"dv":("V with D","#b25732"),
            "dedicated":("Dedicated V","#288567")}
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.0))
    fig.suptitle("2-B  Matched native work, different verification edges",x=.06,ha="left",fontweight="bold")
    csv_rows=[]
    for ax,field,unit,scale in ((axes[0],"final_ms","Final answer p95 (s)",1000),
                               (axes[1],"tbt_ms","Token-gap p99 (ms)",1)):
        for route,(display,color) in routes.items():
            points=[]
            for r in shown:
                m=r["metrics"][field]
                y=(m["blocking"][route]/scale,m["feedback_edges_removed"][route]/scale)
                points.append(y)
                ax.plot([0,1],y,"o-",alpha=.26,color=color)
                csv_rows.append([r["experiment"],route,field,*y])
            ax.plot([0,1],np.median(points,axis=0),"o-",color=color,label=display)
        ax.set_xticks([0,1],["With feedback edges","V-to-G edges removed"])
        ax.set_ylabel(unit);ax.grid(axis="y",alpha=.24)
    axes[0].legend(frameon=False,fontsize=9)
    save(fig,out,"fig2b_matched_feedback",f"Fixed replay, {len(shown)} native start(s). The workload reuses future candidates; this is not live search.")
    with (out/"fig2b_matched_feedback.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["start","v_route","metric","blocking","feedback_edges_removed"])
        w.writerows(csv_rows)


def intensity(rows,out):
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    fig.suptitle("2-C  Fewer verification groups do not imply equal work per group",
                 x=.05,ha="left",fontweight="bold")
    fields=(("v_logical_calls_per_request","Verifier groups / answer"),
            ("v_candidate_scorings_per_request","Scored candidates / answer"),
            ("v_input_tokens_per_request","Verifier input tokens / answer"))
    plotted=0
    points=[]
    for exp,label in (("m1_dense_calibration","M1 · B4"),("m3_screen_pair","M3 · B4"),
                      ("m5_characterization","M5 · B2")):
        rs=sorted((x for x in rows if x["experiment"]==exp and x["case"]=="pd_v" and x["algorithm"]=="beam"
                   and x["arm"].endswith("_low") and x["verify_every"] is not None and x["complete"]),
                  key=lambda x:x["verify_every"])
        if not rs:
            continue
        plotted+=1
        points.extend([label,x["path"],x["sha256"],x["verify_every"],x["complete"],
                       *(x["workload"][key]["p50"] for key,_ in fields)] for x in rs)
        for ax,(key,title) in zip(axes,fields,strict=True):
            ax.plot([x["verify_every"] for x in rs],[x["workload"][key]["p50"] for x in rs],"o-",label=label)
            ax.set_ylabel(title+" (p50)")
    for ax in axes:
        ax.set_xlabel("Semantic steps per verification")
        ax.set_xticks((1,2,4));ax.grid(alpha=.22)
    if plotted:
        axes[0].legend(frameon=False)
    name="fig2c_verification_intensity"
    save(fig,out,name,"These are observed call and token counts. Changing the interval changes the search policy, not just the placement.")
    figure_csv(out,name,["series","source","sha256","verify_every","completed",
                         *(f"{key}_p50" for key,_ in fields)],points)


def generative_phases(raw,out):
    source_dir=raw/"think_isolated_controls"
    controls=list(sorted(source_dir.glob("source_*.json.gz")))
    if not controls:
        return
    fig,axes=plt.subplots(1,len(controls),figsize=(max(6,len(controls)*5.2),4.25),sharey=True,squeeze=False)
    fig.suptitle("2-D  ThinkPRM critique and verdict are different native workloads",x=.06,ha="left",fontweight="bold")
    records=[]
    for ax,path in zip(axes.ravel(),controls,strict=True):
        with gzip.open(path,"rt") as f:
            receipt=json.load(f)
        samples=sorted(receipt["cases"],key=lambda r:(r["phase"],r["submitted_width"]))
        positions=np.arange(len(samples))
        first=[c["ttft_ms"]["p50"] for c in samples]
        after=[c["continuation_ms"]["p50"] for c in samples]
        ax.bar(positions-.15,first,width=.26,color="#2d789f",label="First token")
        ax.bar(positions+.15,after,width=.26,color="#b25732",label="After first token")
        ax.set_yscale("log")
        ax.set_xticks(positions,[f"{c['phase'].title()}\nwidth {c['submitted_width']}" for c in samples])
        ax.set_title(f"M{2 if path.stem.startswith('source_1') else 4} · actual input trace",fontsize=10)
        ax.grid(axis="y",alpha=.23)
        for c,a,b in zip(samples,first,after,strict=True):
            records.append([str(path.relative_to(raw)),receipt["source_sha256"],c["phase"],c["submitted_width"],
                            c["candidates"],median(x["output_tokens"] for x in c["samples"]),a,b])
    axes[0,0].set_ylabel("Median client-observed elapsed time (ms)")
    axes[0,0].legend(frameon=False,fontsize=8)
    save(fig,out,"fig2d_think_native_phases","Isolated native controls. Critiques preserve up to 1,024 output tokens from the source. Each verdict emits one token and has no continuation bar.")
    with (out/"fig2d_think_native_phases.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["receipt","source_sha256","phase","width","candidates","median_output_tokens",
                                    "first_token_p50_ms","after_first_p50_ms"])
        w.writerows(records)


def intensity_width(rows,out):
    records=[r for r in rows if r["experiment"]=="m1_secondary" and r["arm"].endswith("_width")]
    if not records:
        return
    fig,axes=plt.subplots(1,3,figsize=(11.6,4.1))
    fig.suptitle("2-E  Candidate count, not just verifier call count, changes the work",
                 x=.06,ha="left",fontweight="bold")
    keys=("v_logical_calls_per_request","v_candidate_scorings_per_request","v_input_tokens_per_request")
    names=("V groups / answer","Candidate scorings / answer","Verifier input tokens / answer")
    source=[]
    for policy,name,color in (("bon","Best-of-N","#2a789f"),("beam","Semantic Beam","#b65734")):
        family=sorted((r for r in records if r["algorithm"]==policy),key=lambda r:r["width"])
        for ax,k,title in zip(axes,keys,names,strict=True):
            if family:
                ax.plot([r["width"] for r in family],[r["workload"][k]["p50"] for r in family],
                        "o-",label=name,color=color)
            ax.set_xticks([2,4,8]);ax.set_xlabel("Search width");ax.set_ylabel(title+" (p50)")
            ax.grid(alpha=.22)
        for r in family:
            source.append([r["path"],r["sha256"],policy,r["width"],r["count"],
                           *[r["workload"][k]["p50"] for k in keys]])
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,out,"fig2e_search_width","M1 native PD/V, 32 problems per policy, offered 0.75 req/s. Counts do not establish GPU service demand or accuracy improvement.")
    with (out/"fig2e_search_width.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["trace","sha256","policy","width","offered",*keys]);w.writerows(source)


def release_intervention(rows,out):
    groups=[x for x in release_results(rows)["experiments"] if x["same_start_matched_doses"]]
    if not groups:
        return
    fig,axs=plt.subplots(1,3,figsize=(11.1,4.05))
    fig.suptitle("2-F  Delaying feedback after scoring changes branch release timing",
                 x=.06,ha="left",fontweight="bold")
    columns=(("d_queue_mean_ms","D queue mean (ms / engine sequence)",1.),
             ("tbt_p99_ms","Token-gap p99 (ms)",1.),
             ("final_p95_ms","Time-to-final-answer p95 (s)",1e-3))
    for group in groups:
        kind=("Fixed Replay" if group["exact_fixed_work"] else
              "Live diagnostic" if group["scope"]!="FIXED_REPLAY" else "Unqualified Replay")
        first=group["metrics"][0]
        repeat=2 if group["experiment"].endswith("_reversed") else 1
        label=f"{kind} · N={first['offered']} · {first['qps']:g} req/s · start {repeat}"
        for ax,(key,name,mult) in zip(axs,columns,strict=True):
            points=[(r["dose_ms"],r[key]*mult) for r in group["metrics"] if r[key] is not None]
            if points:
                ax.plot([k for k,_ in points],[v for _,v in points],"o-",label=label)
            ax.set_xlabel("Post-score release delay (ms)");ax.set_ylabel(name);ax.grid(alpha=.21)
    axs[-1].legend(frameon=False,fontsize=7)
    save(fig,out,"fig2f_feedback_release","M1 Full PDV. The controller holds already-computed scores. No extra V compute is added. This is not a speedup policy.")
    with (out/"fig2f_feedback_release.csv").open("w",newline="") as f:
        first=groups[0]["metrics"][0]
        w=csv.DictWriter(f,lineterminator="\n",fieldnames=["experiment","scope","exact_fixed_work",*first.keys()])
        w.writeheader()
        for g in groups:
            w.writerows(dict(experiment=g["experiment"],scope=g["scope"],exact_fixed_work=g["exact_fixed_work"],**r)
                        for r in g["metrics"])


def interference(effects,out,receipt=None):
    fig,ax=plt.subplots(figsize=(7.8,4.3))
    fig.suptitle("3  Native colocation with fixed model residency",x=.09,ha="left",fontweight="bold")
    points=[]
    if not effects:
        ax.set_axis_off();ax.text(.5,.5,"No qualified residency-controlled probe",ha="center",transform=ax.transAxes)
    else:
        keys=("p","d","v")
        arr=np.full((3,3),np.nan)
        for x in effects:
            victim=x["victim"]; peer=x["total_active"].replace(victim,"")
            if not peer:
                arr[keys.index(victim),keys.index(victim)]=1.
            elif len(peer)==1:
                arr[keys.index(victim),keys.index(peer)]=x["host_p95_ratio"]
        im=ax.imshow(arr,cmap="coolwarm",vmin=min(.8,float(np.nanmin(arr))),vmax=max(1.2,float(np.nanmax(arr))))
        for i,j in np.argwhere(np.isfinite(arr)):
            ax.text(j,i,f"{arr[i,j]:.2f}×",ha="center",va="center",fontweight="bold")
            points.append([keys[i],keys[j] if i!=j else "isolated",arr[i,j]])
        ax.set_xticks(range(3),[x.upper() for x in keys]);ax.set_yticks(range(3),[x.upper() for x in keys])
        ax.set_xlabel("Other active phase (diagonal: isolated)");ax.set_ylabel("Victim phase")
        fig.colorbar(im,ax=ax,label="p95 RPC span / isolated p95")
    name="fig3_fixed_residency_interference"
    save(fig,out,name,"Native microbenchmark. The ratio includes batching and host/engine queueing. It does not isolate memory-bandwidth contention.")
    path,digest=(None,None) if receipt is None else (f"{receipt.parent.name}/{receipt.name}",sha(receipt))
    figure_csv(out,name,["victim","other_active_phase","ratio_p95_rpc_to_isolated","source","sha256"],
               ([*row,path,digest] for row in points))


def routing_queues(rows,out):
    valid=defaultdict(dict)
    order=("pv","dv","dedicated")
    for r in rows:
        if (r["scope"]=="LIVE_DENSE_POLICY" and r["experiment"].startswith("control_vroute_m1_r")
                and r["count"]==128 and r["qps"]==2.5 and r["verify_every"]==1 and complete_warm(r)):
            valid[r["experiment"],r["trace_key"]][r["arm"].split("_")[0]]=r
    pairs=[arms for arms in valid.values() if set(arms)==set(order)]
    if not pairs:
        return
    y=("Engine queue (ms / native sequence)","Time-to-final-answer p95 (s)","Token-gap p99 (ms)")
    fig,axs=plt.subplots(1,3,figsize=(12.1,4.25))
    fig.suptitle("3-B  Moving the active verifier changes where queues build",x=.06,ha="left",fontweight="bold")
    vals=[]
    for arms in pairs:
        for k in order:
            row=arms[k]
            d,v=(row["native"].get(role,{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms")
                 for role in ("d","v"))
            if d is not None and v is not None:
                vals.append([row["experiment"],k,row["path"],row["sha256"],d,v,
                             row["final_ms"]["p95"]/1000,row["tbt_ms"]["p99"]])
    if not vals:
        plt.close(fig)
        return
    xs=np.arange(3)
    for ax,label in zip(axs,y,strict=True):
        ax.set_ylabel(label)
        ax.set_xticks(xs,["With P","With D","Dedicated"])
        ax.grid(axis="y",alpha=.2)
    for i,col in enumerate((4,5,6,7)):
        groups=[[r[col] for r in vals if r[1]==tag] for tag in order]
        if not all(groups):
            continue
        idx=max(0,i-1)
        x=xs+(-.17 if i==0 else .17 if i==1 else 0)
        color=("#29805d","#b25732","#3e7899","#3e7899")[i]
        axs[idx].bar(x,[np.median(g) for g in groups],width=.30 if idx==0 else .55,
                     color=color,label=("D queue" if i==0 else "V queue") if idx==0 else None,alpha=.75)
        for pos,group in zip(x,groups,strict=True):
            axs[idx].scatter([pos]*len(group),group,c=color,s=17,edgecolors="white",linewidths=.6,zorder=3)
    axs[0].legend(frameon=False,fontsize=8)
    save(fig,out,"fig3b_verification_routing",
         f"Matched native placement with fixed residency. Bars are medians of {len(pairs)} start(s). Queue timing is not physical kernel time.")
    with (out/"fig3b_verification_routing.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["start","route","source","sha256","d_queue_ms","v_queue_ms","final_p95_s","tbt_p99_ms"])
        w.writerows(vals)


def matched_cells(rows):
    cells=defaultdict(dict)
    for r in sorted(rows,key=lambda x:(x["startup_epoch"],x["path"])):
        key="/".join(r["layout"])
        if key in ARM and r["scope"]!="FIXED_REPLAY" and max(r.get("gen_tp",1),r.get("verifier_tp",1))==1:
            cells[group_key(r)].setdefault(key,r)
    return cells


def representative(rows,budget,key):
    cells=matched_cells([r for r in rows if r["budget"]==budget])
    if key:
        if key in cells:
            return cells[key]
        possible=[c for c in cells.values() if next(iter(c.values()))["trace_key"]==key]
        if len(possible)!=1:
            raise ValueError(f"Select a unique {budget}-GPU suite for the main figure: {key}")
        return possible[0]
    needed=("pdv/pdv","pd/v","p/dv","pv/d") if budget==2 else ("pdv/pdv/pdv","p/d/v","pd/pd/v")
    found=[c for c in cells.values() if (needed[0] in c and
            (budget==2 or needed[1] in c))]
    if not found:
        return {}
    return sorted(found,key=lambda c:(-sum(a in c for a in needed),
                 -sum(complete_warm(c[a]) for a in needed if a in c),
                 -c[needed[0]]["count"],abs(c[needed[0]]["qps"]-2.5),c[needed[0]]["path"]))[0]


def architecture(rows, budget, trace_key, out, deadline_s=60):
    names=("pdv/pdv","pd/v","p/dv","pv/d") if budget==2 else ("pdv/pdv/pdv","p/d/v","pd/pd/v")
    cell=representative(rows,budget,trace_key)
    fig,(top, ax)=plt.subplots(2,1,figsize=(11.7,4.8),gridspec_kw={"height_ratios":[1,1.7]})
    fig.suptitle(f"{4 if budget==2 else 5}  Same-budget AS-IS / TO-BE · {budget} GPUs",x=.05,ha="left",fontweight="bold")
    top.set_axis_off()
    diagram = names if budget==2 else names[:2]
    for i,name in enumerate(diagram):
        middle=(i+.5)/len(diagram)
        slots=name.split("/")
        top.text(middle,.87,ARM[name],ha="center",transform=top.transAxes,fontweight="bold")
        for j, label in enumerate(slots):
            x=middle+.069*(j-(budget-1)/2)
            rounded(top,x,.47,label.upper(),PHASE.get(label,"#516c7e"),width=.036)
            top.text(x,.25,f"GPU {j}",transform=top.transAxes,ha="center",fontsize=7.5,color="#455c6e")
    xs=np.arange(len(names))
    points=[]
    for i,name in enumerate(names):
        if name not in cell or cell[name]["final_ms"]["p95"] is None:
            ax.text(i,.1,"Not measured",ha="center",va="bottom",color="#667a88",fontsize=9)
            continue
        r=cell[name]; val=r["final_ms"]["p95"]/1000
        metric=next(x for x in r["deadlines"] if x["deadline_s"]==deadline_s)
        g=metric["verified_completion_goodput"]
        points.append([name,r["path"],r["sha256"],r["count"],r["complete"],r["qps"],val,deadline_s,
                       metric["valid_verified"],g,metric["correct_verified_goodput"]])
        ax.bar(i,val,color="#205e83" if i==0 else "#318260",width=.58)
        ax.annotate(f"{val:.2f} s\n{g:.2f} verified/s ≤{deadline_s} s", (i,val),xytext=(0,5),textcoords="offset points",
                    ha="center",va="bottom",fontsize=9)
    ax.set_xticks(xs,[ARM[x] for x in names])
    ax.set_xlim(-.55,len(names)-.45)
    val=[cell[k]["final_ms"]["p95"]/1000 for k in names
         if k in cell and cell[k]["final_ms"]["p95"] is not None]
    ax.set_ylim(0,max(val+[1])*1.33)
    ax.set_ylabel("Time-to-final-answer p95 (s)")
    if cell:
        base=cell[names[0]]
        ax.set_title(f"Matched online trace · N={base['count']} · {base['qps']:g} req/s · {base['dataset']} · "
                     f"{base['algorithm']} B={base['width']}, k={base['verify_every'] or 1}",
                     fontsize=10)
    scope=("All bars use one measured trace and one server start per arm. "
           "Neither a favorable example nor a sustained capacity claim follows from this figure.")
    name="fig4_two_gpu" if budget==2 else "fig5_three_gpu"
    save(fig,out,name,scope)
    figure_csv(out,name,["layout","source","sha256","offered","completed","offered_qps","final_p95_s",
                         "deadline_s","valid_verified","completion_goodput","correct_verified_goodput"],points)
    return cell


def timelines(cell, budget, raw_root, out):
    if not cell:
        return
    order=("pdv/pdv","pd/v","p/dv","pv/d") if budget==2 else ("pdv/pdv/pdv","p/d/v")
    entries=[]
    for key in order:
        if key not in cell:
            continue
        row=cell[key]
        with gzip.open(raw_root/row["path"],"rt") as f:
            trace=clip_trace(json.load(f),row)
        entries.append((key,row,trace))
    if not entries:
        return
    fig,axes=plt.subplots(len(entries),1,figsize=(11.8,1.83*len(entries)+.7),sharex=True,squeeze=False)
    fig.suptitle(f"{4 if budget==2 else 5}-B  First four arrivals on the matched online trace",
                 x=.07,ha="left",fontweight="bold")
    wanted=range(4)
    xmax=max(x["done"] for _,_,trace in entries for index,x in trace["requests"].items() if index in wanted)
    lines=[]
    for ax, (key,row,t) in zip(axes.ravel(),entries,strict=True):
        slots={gpu:i for i,gpu in enumerate(row["gpus"])}
        ax.set_yticks(list(slots.values()),[f"GPU {gpu} · {role.upper()}"
                                           for gpu,role in zip(row["gpus"],row["layout"],strict=True)])
        for begin,end,idx,gpu,role,event,rnd,branch,flag in t["spans"]:
            if idx not in wanted:
                continue
            y=slots[gpu]-.27+idx*.18
            ax.barh(y,end-begin,left=begin,height=.14,color=PHASE[role.lower()],
                    edgecolor="#572507" if flag else "none",linewidth=.55)
            lines.append([key,t["requests"][idx]["id"],gpu,role,event,rnd,branch,flag,begin,end])
        ax.set_title(ARM[key],loc="left",fontsize=10.5,fontweight="bold")
        ax.set_ylim(-.45,budget-.55);ax.invert_yaxis();ax.set_xlim(0,max(.1,xmax)*1.03)
        ax.grid(axis="x",alpha=.23)
    axes[-1,0].set_xlabel("Seconds from common first scheduled arrival")
    for key in ("p","d","pd","v"):
        axes[0,0].plot([],[],color=PHASE[key],linewidth=5,label=key.upper())
    axes[0,0].legend(frameon=False,ncols=4,loc="upper right",fontsize=8)
    name=f"fig{4 if budget==2 else 5}b_online_timeline"
    save(fig,out,name,"Host RPCs for those four arrivals only. Blank space is not proof of GPU idle. Dark borders mark a blocking verifier call.")
    with (out/f"{name}.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["layout","request_id","physical_gpu","role","event","round",
                                    "branch_id","blocking","start_s","end_s"])
        w.writerows(lines)


def crossover(rows, chosen, out):
    filtered=[r for r in rows if r["experiment"] in chosen and r["scope"]!="FIXED_REPLAY" and complete_warm(r)]
    if not filtered:
        filtered=[r for r in rows if r["experiment"]=="three_m1_online_screen"]
    families=defaultdict(list)
    for r in filtered:
        if ("/".join(r["layout"]) not in ARM or r["final_ms"]["p95"] is None
                or max(r.get("gen_tp",1),r.get("verifier_tp",1))>1):
            continue
        # An interval, model, search or cohort cannot be averaged into a QPS point.
        key=(r["budget"],r["generator_rev"],r["verifier_rev"],r["dataset"],r["algorithm"],
             r["width"],r["verify_every"],r["rounds"],r["fanout"],r["count"])
        families[key].append(r)
    if not families:
        return []
    group_order=sorted(families,key=lambda key:(-len({r["qps"] for r in families[key]}),
                                                -len(families[key]),key))[:6]
    fig,axes=plt.subplots(len(group_order),3,figsize=(13.5,2.9*len(group_order)+.55),squeeze=False)
    fig.suptitle("6  Placement response to offered load",x=.05,ha="left",fontweight="bold")
    csv_rows=[]
    columns=("Final answer p95 (s)","Verified completions/s ≤60 s","Correct verified answers/s ≤60 s")
    for group_i,key in enumerate(group_order):
        rows=families[key]
        example=rows[0]
        model=example["model"].split("/snapshots/")[0].split("--")[-1]
        v=example["verifier_ckpt"].split("/snapshots/")[0].split("--")[-1]
        scope=f"{model} + {v} · {key[0]} GPUs · {key[4]} B={key[5]}, k={key[6]} · N={key[-1]}"
        axrow=axes[group_i]
        bins=defaultdict(list)
        for r in rows:
            bins["/".join(r["layout"]),r["qps"]].append(r)
        for i,(label,display) in enumerate(ARM.items()):
            q=sorted(q for l,q in bins if l==label)
            if not q:
                continue
            vals=[]
            for rate in q:
                peers=bins[label,rate]
                p95=mean(r["final_ms"]["p95"]/1000 for r in peers)
                deadline=[next(x for x in r["deadlines"] if x["deadline_s"]==60) for r in peers]
                vals.append([p95,mean(d["verified_completion_goodput"] for d in deadline),
                             mean(d["correct_verified_goodput"] for d in deadline)])
                csv_rows.append([scope,label,rate,len(peers),*vals[-1]])
            for ax,series in zip(axrow,zip(*vals,strict=True),strict=True):
                ax.plot(q,series,"o-",color=plt.get_cmap("tab10")(i),label=display)
        axrow[1].set_title(scope,fontsize=9.5)
        axrow[0].legend(frameon=False,fontsize=7,loc="best")
        for ax,label in zip(axrow,columns,strict=True):
            ax.set_xlabel("Offered user QPS")
            ax.set_ylabel(label);ax.grid(alpha=.22)
    save(fig,out,"fig6_placement_crossover","Dots summarize only measured cells within one fixed policy and cohort. Lines guide the eye. These are finite-cohort rates.")
    with (out/"fig6_placement_crossover.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["family","layout","offered_qps","runs",*columns]);w.writerows(csv_rows)
    return filtered


def potential(out):
    fig,ax=plt.subplots(figsize=(11.4,3.0))
    ax.set_axis_off()
    fig.suptitle("7  Potential next step: compare feasible placements, then validate",x=.06,ha="left",fontweight="bold")
    for at,label,text,color in (
        (.17,"Characterize","Generation & verifier cost\nBlocking calls, not API count","#42677d"),
        (.50,"Rank a few placements","Fixed GPU and memory budget\nV locality and feedback exposure","#235d7b"),
        (.83,"Replay on held-out traffic","Measure final latency & goodput\nCheck quality and Decode SLO","#2a8163"),
    ):
        rounded(ax,at,.63,label,color,width=.244)
        ax.text(at,.35,text,ha="center",va="center",transform=ax.transAxes,fontsize=10)
    for x in (.338,.665):
        ax.annotate("",xy=(x+.027,.63),xytext=(x-.027,.63),xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->",color="#547080",linewidth=1.6))
    save(fig,out,"fig7_potential_method","Concept only. This diagram is not an implemented optimizer or a measured speedup.")


def heatmaps(data,out):
    records=data["crossovers"]
    if not records:
        return
    specs=sorted({(x["pair"],x["gpu_budget"],x["mode"]) for x in records})
    labels=("Latency only","Deadline completion","Correct verified goodput")
    keys=("latency_only_winner","winner","correct_verified_winner")
    fig,axes=plt.subplots(len(specs),3,figsize=(13.5,2.65*len(specs)+1),squeeze=False)
    fig.suptitle("6-B  Placement crossovers are metric-dependent",x=.05,ha="left",fontweight="bold")
    color={k:c for k,c in zip(ARM,("#50768c","#2c8160","#776ab1","#be7848","#50768c","#286a78","#247446"))}
    points=[]
    for line,(pair,budget,mode) in enumerate(specs):
        cells=[x for x in records if (x["pair"],x["gpu_budget"],x["mode"])==(pair,budget,mode)]
        qs=sorted({x["qps"] for x in cells})
        ks=sorted({x["interval"] for x in cells})
        for col,(kind,key) in enumerate(zip(labels,keys,strict=True)):
            ax=axes[line,col]
            for i,k in enumerate(ks):
                for j,q in enumerate(qs):
                    source=[x for x in cells if x["interval"]==k and x["qps"]==q]
                    wins=Counter(x[key] or "NO_FEASIBLE_PLACEMENT" for x in source)
                    win,n=wins.most_common(1)[0] if wins else ("NOT_MEASURED",0)
                    points.append([pair,budget,mode,kind,q,k,win,n,len(source),
                                   json.dumps(dict(wins),sort_keys=True)])
                    label=ARM.get(win,"Not measured" if win=="NOT_MEASURED" else "None eligible")
                    if len(wins)>1:
                        label+=f"\n({n}/{len(source)} starts)"
                    shade=color.get(win,"#e1e6e9")
                    ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,color=shade,alpha=.72 if n>=3 else .33))
                    ax.text(j,i,label,ha="center",va="center",fontsize=8.5)
            ax.set_xlim(-.5,len(qs)-.5);ax.set_ylim(-.5,len(ks)-.5)
            ax.set_xticks(range(len(qs)),[f"{q:g}" for q in qs])
            ax.set_yticks(range(len(ks)),[str(k) for k in ks])
            ax.set_title(f"{pair.upper()} · {budget} GPUs · {mode}\n{kind}", fontsize=10.5)
            ax.set_xlabel("Offered user QPS")
            if col==0:
                ax.set_ylabel("Steps per verification")
    name="fig6b_crossover_heatmaps"
    save(fig,out,name,"Each cell ranks only measured candidates. Pale cells lack three matching winners. Timing-only rows need not satisfy SLO or quality.")
    figure_csv(out,name,["pair","gpu_budget","tuning","metric","offered_qps","verify_every","displayed",
                         "starts_for_displayed","measured_starts","all_start_counts"],points)


def matched_search_placements(rows,out,held=False):
    cases=({"m1_held_search_crossover_primary","m1_held_bon_warm_control_early"} if held
           else {"m1_bon4_two_gpu_load","m1_bon4_two_gpu_load_agg_retry","m1_beam_two_gpu_matched_load"})
    offered=128 if held else 64
    found=defaultdict(dict)
    for r in rows:
        if (r["experiment"] in cases and r["scope"]=="LIVE_DENSE_POLICY" and r["qps"]==2.5
                and r["count"]==r["complete"]==offered and complete_warm(r) and r.get("arrival_input_key")
                and (not held or r["algorithm"]!="bon" or r["arm"]=="bon4_confirm_after_warm_activity")):
            found[(r["algorithm"],r["verify_every"])]["/".join(r["layout"])]=r
    order=("pdv/pdv","pd/v") if held else ("pdv/pdv","pd/v","p/dv","pv/d")
    policies=(("bon",1),("beam",4),("beam",1))
    if not all(set(found[p])==set(order) for p in policies):
        return
    matched=[found[p][k] for p in policies for k in order]
    if (len({r["arrival_input_key"] for r in matched})!=1
            or len({(r["generator_rev"],r["verifier_rev"],r["budget"]) for r in matched})!=1):
        raise ValueError("Matched-search figure requires identical offered problems, trace, model revisions and budget.")
    if held and len({tuple(r["gpus"]) for r in matched})!=1:
        raise ValueError("Held-out search confirmation requires the same physical GPU pair.")
    colors=("#526775","#267b91","#bc6b3d","#3d8266")
    titles=("Best-of-4 · final check","Beam 4 · every 4 steps","Beam 4 · every step")
    fig,axes=plt.subplots(1,3,figsize=(11.3,4.5),sharey=True)
    number="6-G" if held else "6-C"
    fig.suptitle(f"{number}  Pairwise placement ranking depends on the search",x=.06,ha="left",fontweight="bold")
    table=[]
    for ax,p,title in zip(axes,policies,titles,strict=True):
        data=[found[p][k] for k in order]
        y=[r["final_ms"]["p95"]/1e3 for r in data]
        bars=ax.bar(range(len(order)),y,color=colors[:len(order)])
        ax.bar_label(bars,labels=[f"{n:.2f}" for n in y],fontsize=8,padding=2)
        ax.set_title(title,fontsize=10)
        ax.set_ylim(0,max(x["final_ms"]["p95"] for x in matched)/1e3*1.17)
        ax.set_xticks(range(len(order)),[ARM[k] for k in order],rotation=19)
        ax.grid(axis="y",alpha=.22)
        for k,r in zip(order,data,strict=True):
            table.append([p[0],p[1],ARM[k],r["path"],r["sha256"],r["arrival_input_key"],
                          r["count"],r["correct"],r["final_ms"]["p95"],r["workload"]["v_candidate_scorings"],
                          r["workload"]["v_input_tokens"],r["workload"]["generation_tokens"]])
    axes[0].set_ylabel("Final answer latency p95 (s)")
    name="fig6g_held_search_crossover" if held else "fig6c_matched_search_crossover"
    scope=("Same physical GPU pair. BoN after disjoint traffic warm-up; Beam from the original held-out start. "
           if held else "Each placement is an online screen. ")
    save(fig,out,name,f"{offered} prompts per arm, offered 2.5 req/s. "+scope+"Search changes the work.")
    with (out/f"{name}.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["search","check_interval","placement","trace","sha256","arrival_input_key","offered",
                    "correct","final_p95_ms","scorings","verifier_input_tokens","generator_output_tokens"])
        w.writerows(table)


def load_queue_shift(rows,out):
    families=defaultdict(dict)
    roles={"p/d/v":("d","v"),"pd/pd/v":("agg","v")}
    for r in rows:
        layout="/".join(r["layout"])
        if (r["experiment"].startswith("verify_m1_r") and r["experiment"].endswith("_tuned_3")
                and layout in roles and r["verify_every"]==1 and r["qps"] in (.75,2.5,4.)
                and r["complete"]==r["count"]==128 and (r["warm"].get("wave") or 0)>=32 and complete_warm(r)):
            families[r["experiment"]][layout,r["qps"]]=r
    points=(.75,2.5,4.)
    groups={label:rows for label,rows in families.items() if all((k,q) in rows for k in roles for q in points)
            and all(len({rows[k,q]["trace_key"] for k in roles})==1 for q in points)}
    if not groups:
        return
    fig,axes=plt.subplots(1,2,figsize=(9.1,4.4),sharey=True)
    fig.suptitle("6-D  The rising queue depends on the placement",x=.065,ha="left",fontweight="bold")
    ledger=[]
    for ax,(layout,two) in zip(axes,roles.items(),strict=True):
        for phase,color in zip(two,("#308269","#aa542d"),strict=True):
            values=defaultdict(list)
            for label,group in groups.items():
                for q in points:
                    row=group[layout,q]
                    queue=row["native"].get(phase,{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms")
                    if queue is not None and queue>0:
                        values[q].append(queue)
                        ledger.append([label,layout,phase,q,row["path"],row["sha256"],queue,
                                       row["native"][phase]["native_preemptions"]])
            y=[median(values[q]) if values[q] else float("nan") for q in points]
            name="PD" if phase=="agg" else phase.upper()
            ax.semilogy(points,y,"o-",color=color,label=f"{name} queue")
            for q, samples in values.items():
                if len(samples)>1:
                    ax.scatter([q]*len(samples),samples,color=color,alpha=.27,s=15)
        ax.set_title(ARM[layout],fontsize=10.5)
        ax.set_xticks(points,[f"{q:g}" for q in points])
        ax.set_xlabel("Offered user requests/s")
        ax.grid(axis="y",alpha=.24)
        ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel("Native queue mean (ms / engine sequence, log scale)")
    save(fig,out,"fig6d_load_queue_shift",f"M1 Beam 4, every-step verification; {len(groups)} start(s), "
         "128 prompts per arm. Engine queueing does not measure GPU active time.")
    with (out/"fig6d_load_queue_shift.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["start","layout","worker","offered_qps","trace","sha256","queue_mean_ms","native_preemptions"])
        w.writerows(ledger)


def long_cohort(rows,raw_root,out):
    names=("pdv/pdv/pdv","p/d/v","pd/pd/v")
    families=defaultdict(dict)
    for r in rows:
        if r["experiment"]=="m1_load512_3g" and r["count"]==512 and complete_warm(r):
            families[r["qps"],r["trace_key"]]["/".join(r["layout"])]=r
    groups=[(q,arms) for (q,_),arms in sorted(families.items()) if set(names)<=arms.keys()]
    if not groups:
        return
    fig,axes=plt.subplots(len(groups),2,figsize=(11,3.3*len(groups)+.55),squeeze=False)
    fig.suptitle("6-E  Arriving before the queue drains: 512-request cohorts",x=.055,ha="left",fontweight="bold")
    summary=[]
    for (q,arms),(left,right) in zip(groups,axes,strict=True):
        for name,color in zip(names,("#526775","#286c95","#2d8062"),strict=True):
            r=arms[name]
            with gzip.open(raw_root/r["path"],"rt") as f:
                raw=json.load(f)
            events=Counter()
            for req in raw["rows"]:
                events[req["scheduled"]-raw["zero"]]+=1
                events[req["done"]-raw["zero"]]-=1
            times=sorted(events)
            left.step(times,np.cumsum([events[t] for t in times]),where="post",color=color,label=ARM[name])
            quarters=r["backlog"]["arrival_order_quartiles"]
            p95=[None if (ms:=x["final_ms"]["p95"]) is None else ms/1e3 for x in quarters]
            right.plot(range(1,5),p95,"o-",color=color,label=ARM[name])
            summary.extend([q,name,r["path"],r["sha256"],i,quarter["offered"],quarter["completed"],
                            quarter["final_ms"]["p95"],r["backlog"]["peak_unsettled"],
                            r["backlog"]["unsettled_at_final_arrival"]] for i,quarter in enumerate(quarters,1))
        left.axvline(arms[names[0]]["interior_windows"]["last_scheduled_s"],color="#a66b3f",
                     ls=":",label="Final arrival")
        left.set(xlabel="Seconds from first scheduled arrival",ylabel="Scheduled requests not yet settled",
                 title=f"Offered {q:g} req/s · client backlog")
        right.set(xlabel="Arrival order quartile",ylabel="Final answer p95 (s)",
                  xticks=range(1,5),title=f"Offered {q:g} req/s · tail by arrival order")
        for ax in (left,right):
            ax.grid(alpha=.22)
            ax.legend(frameon=False,fontsize=7.8)
    name="fig6e_long_cohort"
    save(fig,out,name,"Each block contains the same 128 prompts. One start per arm. p95 uses completed requests. "
         "Client backlog includes in-flight requests. No sustainable capacity claim.")
    with (out/f"{name}.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["offered_qps","layout","trace","sha256","arrival_quartile","offered","completed",
                    "final_p95_ms","cohort_peak_backlog","unsettled_at_final_arrival"])
        w.writerows(summary)


def verifier_pool_capacity(rows,out):
    groups=defaultdict(list)
    for run in active_verifiers(rows):
        if run["qualified_warm"] and run["verified_routing"]:
            label="7B V" if run["experiment"].startswith("m1") else "34B V"
            groups[label,run["count"],run["qps"]].append(run)
    if not groups:
        return
    labels=sorted(groups)
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.5))
    fig.suptitle("6-F  Change active verifier capacity, keep residency fixed",x=.06,ha="left",fontweight="bold")
    series=(("final_p95_ms","Final answer p95 (s)",1e3),
            ("v_sequence_queue_mean_ms","Mean V queue (ms / native sequence)",1.))
    lines=[]
    for col,(ax,(field,unit,scale)) in enumerate(zip(axes,series,strict=True)):
        for i,label in enumerate(labels):
            for n,color,dx in ((1,"#bc6840",-.16),(2,"#298169",.16)):
                y=[r["atoms"][n][field]/scale for r in groups[label] if r["atoms"][n][field] is not None]
                if not y:
                    continue
                ax.bar(i+dx,median(y),width=.3,color=color,alpha=.73,label=f"{n} active V" if i==0 else None)
                ax.scatter([i+dx]*len(y),y,color=color,edgecolors="white",linewidths=.6,s=22,zorder=3)
        ax.set_ylabel(unit)
        ax.set_xticks(range(len(labels)),[f"{model} · N={n}\n{q:g} req/s" for model,n,q in labels],fontsize=8.5)
        ax.grid(axis="y",alpha=.22)
        if col==0:
            ax.legend(frameon=False,fontsize=8.5)
    for label,reps in groups.items():
        for row in reps:
            for n,atom in sorted(row["atoms"].items()):
                lines.append([*label,row["experiment"],n,atom["path"],atom["sha256"],atom["completed"],
                              atom["final_p95_ms"],atom["v_sequence_queue_mean_ms"],
                              atom["verified_by_30"],atom["correct_verified_goodput_30"],
                              atom["verified_by_60"],atom["correct_verified_goodput_60"]])
    name="fig6f_active_verifier_capacity"
    save(fig,out,name,"Matched online routing on four GPUs. Each pair keeps both V models, both generator models and KV budgets resident. "
         "Dots are actual starts, not a capacity forecast.")
    with (out/f"{name}.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["verifier","offered","qps","experiment","active_verifiers","trace","sha256","completed",
                    "final_p95_ms","v_queue_mean_ms","verified_30","correct_gp_30","verified_60","correct_gp_60"])
        w.writerows(lines)


def four_gpu_long(rows,out):
    """Show the fixed-residency V control and same-budget aggregate baseline."""
    selected=defaultdict(dict)
    labels=("Agg DP4","Hybrid: 1 active V","Hybrid: 2 active V")
    for r in rows:
        if (r["experiment"]!="m1_scale4_allocation_screen" or r["count"]!=512
                or r["scope"]!="LIVE_DENSE_POLICY" or r["final_ms"]["p95"] is None):
            continue
        if r["case"]=="agg4":
            label=labels[0]
        elif r["case"]=="hybrid_2g2v":
            label=labels[1] if r["arm"].endswith("_one_active_v") else labels[2]
        else:
            continue
        selected[r["trace_key"]][label]=r
    groups=[g for g in selected.values() if set(g)==set(labels)]
    if not groups:
        return
    if len(groups)!=1:
        raise ValueError("Expected one matched four-GPU long-cohort screening trace.")
    selected=groups[0]
    one,two=(selected[label] for label in labels[1:])
    if one["ready_sha256"]!=two["ready_sha256"]:
        raise ValueError("The verifier capacity control must use the same resident workers.")
    if [len(r["observed_verifier_workers"]) for r in (one,two)]!=[1,2]:
        return
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.25))
    fig.suptitle("6-J  Same four GPUs and long arrival trace, different verifier capacity",
                 x=.06,ha="left",fontweight="bold")
    points=[]
    for i,label in enumerate(labels):
        r=selected[label]
        d=next(x for x in r["deadlines"] if x["deadline_s"]==30)
        p95=r["final_ms"]["p95"]/1000
        verified=d["valid_verified"]
        warm=complete_warm(r)
        style=dict(color=("#4b768e","#ab684c","#278461")[i],width=.58,
                   hatch=None if warm else "//",alpha=.9 if warm else .55)
        axes[0].bar(i,p95,**style)
        axes[1].bar(i,100*verified/r["count"],**style)
        axes[0].annotate(f"{p95:.2f}",(i,p95),textcoords="offset points",xytext=(0,4),
                         ha="center",fontsize=9)
        axes[1].annotate(f"{verified}/{r['count']}",(i,100*verified/r["count"]),textcoords="offset points",
                         xytext=(0,4),ha="center",fontsize=9)
        queue=r["native"].get("v",{}).get("wall_histograms",{}).get("queue",{}).get("mean_ms")
        points.append([label,r["path"],r["sha256"],r["trace_key"],r["ready_sha256"],r["count"],
                       r["complete"],r["correct"],r["qps"],p95,verified,d["correct_verified_goodput"],
                       queue,warm,len(r["observed_verifier_workers"])])
    axes[0].set_ylabel("Time-to-final-answer p95 (s)")
    axes[0].set_ylim(0,max(x[9] for x in points)*1.14)
    axes[1].set_ylabel("Verified by 30 s (% of offered requests)")
    axes[1].set_ylim(0,110)
    axes[1].axhline(90,color="#647886",lw=.9,ls="--",label="Deadline coverage floor")
    axes[1].legend(frameon=False,loc="lower left",fontsize=8)
    for ax in axes:
        ax.set_xticks(range(len(labels)),labels,fontsize=8.6)
        ax.grid(axis="y",alpha=.2)
    name="fig6j_four_gpu_long_control"
    save(fig,out,name,"Online screening. Only the two Hybrid arms keep all resident workers fixed. "
         "Hatching marks a warm-up failure. The 512 requests repeat 128 problems.")
    figure_csv(out,name,["layout","trace","sha256","trace_key","ready_sha256","offered","completed","correct",
                         "offered_qps","final_p95_s","verified_30","correct_verified_goodput_30","v_queue_mean_ms",
                         "warm_qualified","active_verifier_workers"],points)


def large_allocations(rows,out):
    names={"m1_scale4_allocation_screen","m1_scale6_screen","m1_scale6_warm_retry","m1_scale8_screen"}
    groups=defaultdict(dict)
    for r in rows:
        if (r["experiment"] in names and r["count"]==128 and r["verify_every"]==1
                and r["final_ms"]["p95"] is not None and not r["arm"].endswith("_one_active_v")):
            cell=groups[r["budget"],r["qps"],r["trace_key"]]
            prior=cell.get(r["case"])
            # Fill known startup/JIT holes. Do not select among clean timing
            # samples by their measured value.
            if prior is None or (not complete_warm(prior) and complete_warm(r)):
                cell[r["case"]]=r
    cells=sorted((key,arms) for key,arms in groups.items() if len(arms)>=2)
    if not cells:
        return
    budgets=sorted({k[0] for k,_ in cells})
    rates=sorted({k[1] for k,_ in cells})
    fig,axes=plt.subplots(len(budgets),len(rates),figsize=(6.7*len(rates),3.03*len(budgets)+.65),
                          squeeze=False)
    fig.suptitle("6-H  P/D/V allocation at each fixed GPU budget",x=.05,ha="left",fontweight="bold")
    ledger=[]
    for axis_row,budget in zip(axes,budgets,strict=True):
        for ax,q in zip(axis_row,rates,strict=True):
            scope=[arms for (b,x,_),arms in cells if (b,x)==(budget,q)]
            if not scope:
                ax.set_axis_off()
                continue
            if len(scope)!=1:
                raise ValueError("Do not merge unrelated traces in the scaling figure.")
            arms=list(scope[0].values())
            y=[r["final_ms"]["p95"]/1e3 for r in arms]
            xs=range(len(arms))
            for i,(value,r) in enumerate(zip(y,arms,strict=True)):
                warm=complete_warm(r)
                deadline=next(d for d in r["deadlines"] if d["deadline_s"]==30)
                ax.bar(i,value,width=.61,color=("#718c9d" if r["case"].startswith("agg") else "#42856e") if warm else "#d5dfe3",
                       hatch=None if warm else "///",edgecolor="white")
                label=f"{value:.2f}s\n{deadline['valid_verified']}/{r['count']} by 30s"
                ax.annotate(label,(i,value),xytext=(0,4),textcoords="offset points",
                            ha="center",va="bottom",fontsize=7.7)
                ledger.append([budget,q,r["case"],"/".join(r["layout"]),r["path"],r["sha256"],r["count"],
                               r["complete"],value,r["tbt_ms"]["p99"],r["interactive"]["decode_pass"],
                               deadline["valid_verified"],deadline["correct_verified_goodput"],
                               r["gpu_seconds_per_complete"],warm])
            ax.set_title(f"{budget} GPUs · offered {q:g} req/s",fontsize=10.5)
            ax.set_xticks(xs,[r["case"].replace("split_","").replace("hybrid_","Hybrid ")
                              for r in arms],fontsize=8)
            ax.set_ylim(0,max(y)*1.38)
            ax.set_ylabel("Final answer p95 (s)")
            ax.grid(axis="y",alpha=.18)
    name="fig6h_large_gpu_allocations"
    save(fig,out,name,"Compare within panels. 128 prompts, every-step Beam 4, one screening start. "
         "Hatching means the warm/JIT check failed. A cross-budget difference is not a placement-only effect.")
    with (out/f"{name}.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["budget","qps","case","layout","trace","sha256","offered","completed","final_p95_s",
                    "tbt_p99_ms","legacy_decode_pass","verified_30","correct_verified_goodput_30",
                    "reserved_gpu_seconds_per_complete","warm_receipt"])
        w.writerows(ledger)


def long_load_ranking(paired,out):
    records=paired.get("long_load_repeats",{}).get("evidence",[])
    qualified=[r for r in records if r["qualified_warm"]]
    if not qualified:
        return
    fig,ax=plt.subplots(figsize=(8.2,4.4))
    fig.suptitle("6-I  The within-cohort ranking reversal repeats",x=.07,ha="left",fontweight="bold")
    ledger=[]
    for start,run in enumerate(qualified,1):
        a,b=(run["cells"][name] for name in run["paired_key"])
        vals=[]
        for i,(av,bv) in enumerate(zip(a["arrival_blocks"],b["arrival_blocks"],strict=True),1):
            ratio=bv/av if av and bv is not None else None
            vals.append(ratio)
            ledger.append([start,i,run["experiment"],run["trace_key"],a["path"],a["sha256"],
                           b["path"],b["sha256"],av,bv,ratio])
        ax.plot(range(1,len(vals)+1),vals,"o-",label=f"Independent start {start}")
    ax.axhline(1.,color="#657584",ls=":",label="Equal latency")
    ax.set(xlabel="Arrival block (same 128 problems per block)",ylabel="Final p95 ratio: Hybrid / Agg DP3",
           xticks=range(1,5))
    ax.grid(alpha=.23)
    ax.legend(frameon=False,fontsize=8)
    name="fig6i_long_load_ranking_repeats"
    save(fig,out,name,"Offered QPS 4. One line per paired Native start. Ratios below 1 favor Hybrid. "
         "Arrival blocks are not independent runs; p95 uses completed requests.")
    with (out/f"{name}.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["start","arrival_block","experiment","trace_key","agg_trace","agg_sha256",
                    "hybrid_trace","hybrid_sha256","agg_p95_ms","hybrid_p95_ms","hybrid_over_agg"])
        w.writerows(ledger)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("analysis","out"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("interference","physical","selection","raw-root","comparisons"):
        p.add_argument("--"+name,type=Path)
    a=p.parse_args()
    rows=json.loads(a.analysis.read_text())["runs"]
    sel=json.loads(a.selection.read_text()) if a.selection else {}
    a.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.top":False,
                        "axes.spines.right":False,"pdf.fonttype":42})
    physical=json.loads(a.physical.read_text()) if a.physical else []
    interference_effects=json.loads(a.interference.read_text())["effects"] if a.interference else []
    arms=stat_cells(rows)
    exposure(arms,physical,a.out)
    if a.raw_root:
        kernel_probes(a.raw_root,a.out)
        device_activity(a.raw_root,a.out)
    dependency(arms,a.out)
    matched_feedback(rows,a.out)
    intensity(rows,a.out)
    intensity_width(rows,a.out)
    release_intervention(rows,a.out)
    if a.raw_root:
        generative_phases(a.raw_root,a.out)
    interference(interference_effects,a.out,a.interference)
    routing_queues(rows,a.out)
    two=architecture(rows,2,sel.get("two_gpu"),a.out,sel.get("two_deadline",60))
    three=architecture(rows,3,sel.get("three_gpu"),a.out,sel.get("three_deadline",60))
    if a.raw_root:
        timelines(two,2,a.raw_root,a.out)
        timelines(three,3,a.raw_root,a.out)
    cross=crossover(rows,sel.get("crossover_experiments",[]),a.out)
    matched_search_placements(rows,a.out)
    matched_search_placements(rows,a.out,held=True)
    load_queue_shift(rows,a.out)
    verifier_pool_capacity(rows,a.out)
    four_gpu_long(rows,a.out)
    large_allocations(rows,a.out)
    if a.raw_root:
        long_cohort(rows,a.raw_root,a.out)
    if a.comparisons:
        comparisons=json.loads(a.comparisons.read_text())
        heatmaps(comparisons,a.out)
        long_load_ranking(comparisons,a.out)
    potential(a.out)
    with (a.out/"figure_sources.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["figure","series","measured_source","source_sha256","offered","completed","final_p95_ms"])
        for title, cells in (("execution cost",arms),("recurrent dependency",arms),
                             ("2GPU AS-IS TO-BE",two),("3GPU AS-IS TO-BE",three),
                             ("crossover",{r["path"]:r for r in cross})):
            for k,r in cells.items():
                w.writerow([title,k,r["path"],r["sha256"],r["count"],r["complete"],r["final_ms"]["p95"]])


if __name__=="__main__":
    main()
