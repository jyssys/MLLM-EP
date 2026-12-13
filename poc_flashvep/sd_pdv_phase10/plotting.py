"""Plot qualified Phase X evidence without filling unmeasured cells."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from html import escape
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from ..sd_pdv_phase7.common import read
from ..sd_pdv_phase7.plotting import flow, save
from ..sd_pdv_phase8 import plotting as prior
from .architecture import frontier
from .motivation import AXES, valid


BLUE, RED, GRAY = prior.BLUE, prior.RED, prior.GRAY
GREEN, ORANGE = "#299C83", "#D99A3B"


def table(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def number(row,key,default=np.nan):
    x=row.get(key)
    return float(x) if x is not None and x!="" else default


def limit(x):
    return ast.literal_eval(x) if isinstance(x,str) and x else x


def main_points(data, axis):
    cells=defaultdict(list)
    for r in data:
        if r["axis"]==axis and valid(r) and r.get("mean_kv_ms") is not None:
            cells[float(r["qps"])].append(r)
    # Retain one measured cohort at each rate. Do not average runs across
    # observer windows or output contracts.
    rank=lambda r:(int(r.get("physical_pairs",0)),r["source_phase"]=="X",r["run"])
    return {x:max(g,key=rank) for x,g in cells.items()}


def qps_axis(ax, data, axis):
    points=main_points(data,axis)
    xx=sorted(set(AXES[axis])|set(points))
    for metric,key,label,color in (("mean_kv_ms","kv_exposed_ci95_ms","Initial exposed KV handoff",BLUE),
                                   ("mean_recurrent_ms","dv_remote_boundary_ci95_ms",
                                    "Remote non-compute D/V boundary",RED)):
        ax.plot(xx,[number(points.get(x,{}),metric) for x in xx],color=color,label=label,lw=1.6)
        for x,r in points.items():
            y=number(r,metric)
            ci=limit(r.get(key))
            err=[[max(0.,y-ci[0])],[max(0.,ci[1]-y)]] if ci else None
            ax.errorbar(x,y,yerr=err,fmt="s" if r["source_phase"]=="X" else "o",color=color,
                        mfc=color if r.get("sustainable_scope")=="COMMON_SUSTAINABLE_SCREEN" else "white",
                        capsize=3,ms=5.)
    diag={float(r["qps"]) for r in data if r["axis"]==axis and
          r["evidence"] in ("DIAGNOSTIC","HOLD_MEASUREMENT")}
    for x in xx:
        if x not in points:
            ax.text(x,.03,"Hold" if x in diag else "–",transform=ax.get_xaxis_transform(),
                    color=GRAY,ha="center",va="bottom",fontsize=7)
    ax.set(xlabel="Offered QPS (requests/s)",ylabel="Mean latency per request (ms)",ylim=(0,None))
    ax.set_xticks(xx,[f"{x:g}" for x in xx],rotation=25 if len(xx)>6 else 0)
    ax.legend(frameon=False,fontsize=7)
    return points


def motivation(out, data, previous):
    titles={"CONTROLLED_2GPU":"Controlled 2-GPU sweep: 8K input, 512 output tokens",
            "NATURAL_3GPU":"Natural EOS LongBench: 3-GPU sweep"}
    for i,axis in enumerate(titles,1):
        fig,ax=plt.subplots(figsize=(6.3,3.65),layout="constrained")
        qps_axis(ax,data,axis)
        ax.set_title(titles[axis],fontsize=10)
        save(fig,out,f"0{i}_qps_{axis.lower()}",
             "DFlash K15 and 8,192 batched tokens. Markers show qualified cohort means. "
             "Circles identify Phase VIII and squares identify Phase X. Error bars show document-level "
             "95% bootstrap intervals where available. Open markers lack a common sustainable-load screen. "
             "A missing point breaks the line. A hold has no qualified physical measure. "
             "The non-compute boundary does not identify causal communication overhead.")

    fig,axes=plt.subplots(2,4,figsize=(16.1,7.5),layout="constrained")
    keys=(("dv_boundary_ms_per_observed_cycle","D/V boundary (ms/observed cycle)"),
          ("remote_rounds_mean","Speculative rounds per request"),
          ("ratio_mean_boundary_to_kv","D/V-to-KV mean-cost ratio"),
          ("remote_admitted_outstanding_at_arrival_mean","Outstanding requests at arrival"),
          ("remote_target_kernel_active_percent","Target kernel-active (%)"),
          ("remote_draft_kernel_active_percent","Dedicated Draft kernel-active (%)"),
          ("remote_tpot_ms_mean","Mean remote TPOT (ms/token)"),
          ("remote_e2e_ms_mean","Mean remote E2E (ms)"))
    for ax,(key,label) in zip(axes.flat,keys,strict=True):
        for axis,color in (("CONTROLLED_2GPU",RED),("NATURAL_3GPU",BLUE)):
            points=main_points(data,axis)
            xx=AXES[axis]
            ax.plot(xx,[number(points.get(x,{}),key) for x in xx],"o-",color=color,ms=4,
                    label="2 GPU" if axis=="CONTROLLED_2GPU" else "3 GPU")
        ax.set(xlabel="Offered QPS (requests/s)",ylabel=label)
    axes.flat[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Load, execution cycles, and resource activity")
    save(fig,out,"03_load_diagnostics",
         "Only qualified cohorts. An observed physical cycle is not necessarily an engine-reported "
         "round. Kernel-active time excludes copy-only and host intervals.")

    d=read(previous/"results.json")
    e=d["estimates"]
    fig,ax=plt.subplots(2,3,figsize=(13.7,7.7),layout="constrained")
    inp=[r|{"input_k":r["input_tokens"]/1024} for r in e
         if r["run"].startswith("sweep_in_") and r["output_tokens"]==512 and r["input_tokens"]]
    op=[r for r in e if r["run"].startswith("sweep_out_") and r["input_tokens"]==8192]
    acc=[r|{"acceptance_percent":r["remote_acceptance_mean"]*100} for r in d["acceptance"]
         if r["run"]=="sweep_out_o512" and r["unique_documents"]>=4]
    k=[r for r in prior.k_contracts([r for r in e if r["run"].startswith("sweep_k_")])
       if r["method"]=="dflash"]
    prior.curve(ax[0,0],inp,"input_k","Input tokens (Ki)",[1,4,8,16,32],"(a) Input length")
    prior.curve(ax[0,1],op,"output_tokens","Output tokens",[64,128,256,512,1024],
                "(b) Output length",legend=False)
    qps_axis(ax[0,2],data,"CONTROLLED_2GPU")
    ax[0,2].set_title("(c) Offered load",fontsize=9)
    prior.curve(ax[1,0],acc,"acceptance_percent","Mean acceptance (%)",note="(d) Acceptance",
                legend=False,styles="None")
    prior.curve(ax[1,1],k,"k","Speculation length K",[7,15],"(e) Speculation length",legend=False)
    rep=next((r for r in e if r["run"].startswith("bridge_heldout") and valid(r) and
              r["input_tokens"]==1024 and r["output_tokens"]==1024),None)
    if rep is None:
        rep=next((r for r in e if r.get("split")=="confirm" and valid(r) and
                  r["input_tokens"]==1024 and r["output_tokens"]==1024),None)
    prior.two_bars(ax[1,2],rep)
    ax[1,2].set_title("(f) Representative held-out comparison",fontsize=9)
    fig.suptitle("One-time KV handoff and recurrent D/V transitions")
    save(fig,out,"04_motivation_composite",
         "Only the QPS panel uses Phase X updates. Other panels reuse Phase VIII qualified physical "
         "observations. The observational acceptance bins do not identify causality.")

    fig,ax=plt.subplots(figsize=(6.2,3.5),layout="constrained")
    pos=np.arange(3)
    for i,(vals,color,label) in enumerate((((61.7,60.9,20.1),BLUE,"DFlash K15"),
                                          ((57.,57.,29.8),ORANGE,"EAGLE3 K5"))):
        ax.bar(pos+(i-.5)*.32,vals,width=.28,color=color,label=label)
    ax.set_xticks(pos,["Target 1","Target 2","Dedicated Draft"])
    ax.set(ylabel="Kernel-active share (%)",ylim=(0,100),title="Dedicated Draft GPU activity")
    ax.legend(frameon=False)
    save(fig,out,"05_draft_activity",
         "Phase VI physical measurements: 2PV/1D, 1K/512, 3.2 req/s. These are TP1 Target replicas, "
         "not TP ranks. This figure does not extrapolate the result to an official prior system.")


QUADRANTS = {"agg_ttft_pd_tpot":"Agg TTFT / P/DV TPOT", "pd_ttft_pd_tpot":"P/DV favored",
             "agg_ttft_agg_tpot":"Agg favored","pd_ttft_agg_tpot":"Reverse trade-off"}


def architecture(out, rows, grid):
    fixed=[r for r in rows if r["width"]=="FIXED_BALANCED"]
    if not fixed:
        return
    fig,ax=plt.subplots(figsize=(6.3,4.7),layout="constrained")
    ax.axvspan(.95,1.05,color="#ececec")
    ax.axhspan(.95,1.05,color="#ececec",alpha=.65)
    ax.axvline(1,color=GRAY,lw=1)
    ax.axhline(1,color=GRAY,lw=1)
    for method,color,mark in (("dflash",BLUE,"o"),("eagle3",RED,"s")):
        r=[v for v in fixed if v["method"]==method]
        ax.scatter([x["ttft_ratio"] for x in r],[x["tpot_ratio"] for x in r],s=27,
                   color=color,marker=mark,label=f"{method} (n={len(r)})",alpha=.82)
    ax.set(xscale="log",yscale="log",xlabel="P/DV TTFT p95 / Agg TTFT p95",
           ylabel="P/DV TPOT p95 / Agg TPOT p95",title="TTFT and TPOT trade-off")
    ax.legend(frameon=False)
    save(fig,out,"06_tradeoff_scatter",
         "One point per matched fixed-allocation scenario. The shaded bands show ±5% practical ties. "
         "The comparison holds K, physical GPUs, and the request trace fixed.")

    fig,ax=plt.subplots(figsize=(7,3.5),layout="constrained")
    c=Counter(r["practical_quadrant"] for r in fixed)
    bars=[(v,c[k]) for k,v in QUADRANTS.items()]
    bars.append(("Tie on ≥1 dimension",sum(c.values())-sum(val for _,val in bars)))
    ax.barh([k for k,_ in bars],[v for _,v in bars],color=[BLUE,GREEN,RED,ORANGE,GRAY])
    ax.set(xlabel="Matched scenarios",title="Trade-off frequency (5% practical tie)")
    save(fig,out,"07_tradeoff_frequency","Practical tie is not a significance test. Counts use the fixed balanced arm.")

    fig,ax=plt.subplots(figsize=(6.2,4.3),layout="constrained")
    tt,tc=(500,1000,2000,5000),(5,10,20,33)
    categories=("Agg","Tie","P/DV","Neither")
    cells=defaultdict(Counter)
    for r in grid:
        if r["width"]=="FIXED_BALANCED" and int(r["burst_slo_ms"])==100:
            cells[int(r["ttft_slo_ms"]),int(r["tpot_slo_ms"])][r["winner"]]+=1
    img=np.full((len(tc),len(tt)),np.nan)
    for i,h in enumerate(tc):
        for j,t in enumerate(tt):
            count=cells[t,h]
            if count:
                winners=[k for k,n in count.items() if n==max(count.values())]
                img[i,j]=categories.index(winners[0] if len(winners)==1 else "Tie")
                ax.text(j,i,f"A {count['Agg']} · P {count['P/DV']}\nT {count['Tie']} · N {count['Neither']}",
                        ha="center",va="center",fontsize=7)
    palette=ListedColormap(["#f5b9b4","#efefef","#a4c0e5","#d8d2c9"])
    g=ax.imshow(img,origin="lower",cmap=palette,norm=BoundaryNorm(np.arange(-.5,4.5),4))
    ax.set_xticks(range(len(tt)),[str(x/1000) for x in tt])
    ax.set_yticks(range(len(tc)),tc)
    ax.set(xlabel="TTFT SLO (s)",ylabel="TPOT SLO (ms/token)",title="Offline joint SLO feasibility")
    legend=fig.colorbar(g,ax=ax,ticks=range(4),fraction=.05)
    legend.ax.set_yticklabels(categories)
    save(fig,out,"08_slo_feasibility",
         "Positive burst-gap threshold is 100 ms. Require 90% joint attainment. "
         "Each cell shows counts for Agg wins (A), P/DV wins (P), practical ties (T), "
         "and neither architecture feasible (N). Color shows the most frequent outcome.")

    fig,axes=plt.subplots(1,2,figsize=(8.9,4.),layout="constrained")
    cells=list(frontier([r for r in fixed if r["workload"]=="w6"]))
    for ax,other in zip(axes,("tpot","e2e"),strict=True):
        for i,r in enumerate(cells):
            is_agg=r["layout"]=="agg"
            color=RED if is_agg else BLUE
            label="Agg" if is_agg else "P/DV"
            ax.scatter(r["ttft_p95_ms"],r[f"{other}_p95_ms"],
                       edgecolor=color,facecolor=color if r[f"ttft_{other}_nondominated"] else "none",
                       s=23,alpha=.8,label=label if label not in ax.get_legend_handles_labels()[1] else None)
            if i%2:
                a=cells[i-1]
                ax.plot([a["ttft_p95_ms"],r["ttft_p95_ms"]],
                        [a[f"{other}_p95_ms"],r[f"{other}_p95_ms"]],color=GRAY,lw=.5,alpha=.45,zorder=0)
        ax.set(xlabel="TTFT p95 (ms)",ylabel=f"{other.upper()} p95 (ms"+("/token)" if other=="tpot" else ")"))
    axes[0].legend(frameon=False)
    fig.suptitle("Measured LongBench latency trade-offs and pairwise frontier")
    save(fig,out,"09_latency_tradeoff","A segment connects the two arms of one matched LongBench scenario. "
         "Filled markers are nondominated among these two arms. Open markers are dominated. "
         "Do not compare different offered rates as a single deployment frontier.")


def method(out, headroom, heldout):
    fig,ax=plt.subplots(figsize=(10.4,2.2),layout="constrained")
    flow(ax,["History\nA / B / C","Aggregate\nP and DV capacity","Round progress and\nstreaming tail",
             "Select P:DV + K\nFixed GPU budget","Lock and replay\nHeld-out serving"],
         [GRAY,BLUE,ORANGE,GREEN,RED])
    ax.set_title("Static speculation-aware worker allocation")
    save(fig,out,"10_method","Conceptual. C7 uses aggregate capacity; C8 adds empirical round-progress "
         "and streaming-tail modeling. Both search the same supported candidates.")
    hv=[r for r in headroom["oracle"] if r["slo"]=="STREAMING_10MS" and r["full_factorial"]]
    if hv:
        fig,ax=plt.subplots(figsize=(7,4.0),layout="constrained")
        ix=np.arange(len(hv))
        for j,(key,label,color) in enumerate((("gain_vs_fixed_k","Fixed K",BLUE),
            ("gain_vs_k_first","K first",ORANGE),("gain_vs_allocation_first","Allocation first",GREEN))):
            ax.bar(ix+(j-1)*.24,[100*number(r,key) for r in hv],.22,label=label,color=color)
        ax.axhline(0,color=GRAY,lw=1)
        ax.set_xticks(ix,[f"{r['budget']}G {r['method']}\n{r['workload']} @ {r['qps']:g}"
                          for r in hv],rotation=60,ha="right",fontsize=7)
        ax.set(ylabel="Joint-oracle relative goodput gain (%)",title="Measured candidate headroom")
        ax.legend(frameon=False)
        save(fig,out,"11_oracle_headroom",
             "Offline development analysis. Bars are absent if the reference selection is not feasible. "
             "The joint oracle uses actual measurements, not predictions or an online policy.")

        eligible=[r for r in hv if r["joint"] is not None]
        if eligible:
            example=max(eligible,key=lambda x:(x.get("gain_vs_fixed_k") or 0,x["qps"]))
            rows=[r for r in headroom["candidates"] if r["cohort"]==example["cohort"]
                  and r["method"]==example["method"] and r["budget"]==example["budget"]
                  and r["gpus"]==example["gpus"] and r["slo"]=="STREAMING_10MS"]
            alloc=sorted({r["layout"] for r in rows})
            ks=sorted({r["k"] for r in rows})
            fig,ax=plt.subplots(figsize=(6.4,3.5),layout="constrained")
            values=np.full((len(ks),len(alloc)),np.nan)
            for r in rows:
                y,x=ks.index(r["k"]),alloc.index(r["layout"])
                values[y,x]=r["goodput"]
                ax.text(x,y,f"{r['goodput']:.2f}\n{100*r['attainment']:.1f}%",
                        ha="center",va="center",color="#151821",fontsize=8)
            scale=ax.imshow(values,origin="lower",cmap="Blues",vmin=0)
            ax.set_xticks(range(len(alloc)),[x.replace("_","/").upper() for x in alloc])
            ax.set_yticks(range(len(ks)),ks)
            ax.set(xlabel="Prefill / DV workers",ylabel="Speculation K",
                   title=f"Measured {example['budget']}-GPU crossover: {example['method']} · {example['qps']:g} req/s")
            fig.colorbar(scale,ax=ax,label="SLO-goodput (req/s)",fraction=.045)
            save(fig,out,"12_k_allocation",
                 "One measured development trace, selected for largest fixed-K headroom. "
                 "Percentages are joint attainment. Cells below 90% are not feasible.")

    decisions=table(heldout/"method_ablation.csv")
    evidence=[r for r in decisions if r.get("actual_scope")=="LOCKED_HELDOUT_ONLINE"]
    if not evidence:
        return
    labels=list(dict.fromkeys(r["case"] for r in evidence))
    fig,aa=plt.subplots(1,2,figsize=(11.2,max(4.,len(labels)*.47)),layout="constrained")
    for j,(p,col) in enumerate((("C3",GRAY),("C7",BLUE),("C8",RED))):
        rows={r["case"]:r for r in evidence if r["policy"]==p}
        y=np.arange(len(labels))+(j-1)*.24
        for ax,key in zip(aa,("goodput","tpot_ms_p95"),strict=True):
            ax.barh(y,[number(rows.get(case,{}),key) for case in labels],.22,label=p,color=col)
    for ax in aa:
        ax.set_yticks(range(len(labels)),[x.replace("g3_","3G ").replace("_"," ") for x in labels],fontsize=8)
        ax.invert_yaxis()
    aa[0].set_xlabel("SLO-goodput (req/s)")
    aa[1].set_xlabel("TPOT p95 (ms/token)")
    aa[0].legend(frameon=False)
    fig.suptitle("Actual serving after frozen configuration selection")
    save(fig,out,"13_heldout_serving","An identical frozen choice reuses the same physical arms. "
         "Incomplete repeats and SLO-ineligible best-effort runs remain labeled in the CSV.")

    policy=("C0","C1","C2","C3","C4","C5","C6","C7","C8","without_joint_k","without_round_progress",
            "without_acceptance_distribution","without_streaming_tail")
    grouped=defaultdict(list)
    for r in evidence:
        if r.get("complete_repeats")=="True":
            grouped[r["policy"]].append(r)
    for name, keys, xlabel in (("14_model_ablation",[x for x in policy if x in grouped],"Variant"),
        ("15_history_sources",sorted(x for x in grouped if x.startswith("history_")),"History variant")):
        if not keys:
            continue
        fig,ax=plt.subplots(figsize=(7,3.9),layout="constrained")
        for i,k in enumerate(keys):
            r=grouped[k]
            actual=sum(x["eligible"]=="True" for x in r)
            ax.bar(i,actual/len(r),color=RED if k=="C8" else BLUE)
            ax.text(i,actual/len(r)+.015,f"{actual}/{len(r)}",ha="center",fontsize=7)
        ax.set_xticks(range(len(keys)),[x.replace("_"," ") for x in keys],rotation=55,ha="right",fontsize=8)
        ax.set(xlabel=xlabel,ylabel="Eligible held-out case fraction",ylim=(0,1.14))
        save(fig,out,name,"Count a measured selection only after all registered independent starts finish. "
             "Actual joint SLO attainment must meet 90% in every included start.")

    fig,ax=plt.subplots(figsize=(7.2,4.2),layout="constrained")
    for j,(p,col) in enumerate((("C3",GRAY),("C7",BLUE),("C8",RED))):
        rows={r["case"]:r for r in grouped[p]}
        ax.barh(np.arange(len(labels))+(j-1)*.22,[100*number(rows.get(case,{}),"oracle_regret")
                 for case in labels],.20,label=p,color=col)
    ax.set_yticks(range(len(labels)),[x.replace("_"," ") for x in labels],fontsize=8)
    ax.set(xlabel="Regret versus measured candidate oracle (%)",title="Measured-candidate oracle regret")
    ax.legend(frameon=False)
    save(fig,out,"16_oracle_regret","Missing bars are ineligible, incomplete, or not measured. "
         "Zero regret is not a modeled speedup. The oracle is limited to the eligible measured arms.")

    prediction=table(heldout/"prediction_results.csv")
    labels2=(("predicted_attainment","actual_attainment","Joint SLO attainment"),
             ("predicted_goodput","actual_goodput","SLO-goodput (req/s)"),
             ("tpot_p95_ms","actual_tpot_ms_p95","TPOT p95 (ms/token)"))
    fig,aa=plt.subplots(1,3,figsize=(10.6,3.6),layout="constrained")
    for ax,(x,y,label) in zip(aa,labels2,strict=True):
        estimates=[]
        for policy,col in (("C7",BLUE),("C8",RED)):
            rows=[r for r in prediction if r.get("policy")==policy and r.get("actual_complete_repeats")=="True"
                  and r.get(x) and r.get(y)]
            a,b=[number(r,x) for r in rows],[number(r,y) for r in rows]
            estimates.extend(a+b)
            ax.scatter(a,b,color=col,s=18,alpha=.62,label=policy)
        if estimates:
            hi=max(estimates)*1.03+.0001
            ax.plot([0,hi],[0,hi],color=GRAY,lw=1,ls="--")
        ax.set(xlabel="Frozen prediction",ylabel="Actual measurement",title=label)
    aa[0].legend(frameon=False)
    save(fig,out,"17_prediction_vs_serving",
         "One point per available policy, measured candidate, and held-out case. Use only complete "
         "registered starts. A point is not an independent start or a new selected configuration.")


def external_figures(out, external):
    data=read(external/"external_baseline_registry.json")
    order=("MineDraft","StarSD","SwiftSpec","SPECTRE")
    summaries=defaultdict(Counter)
    for r in data["attempts"]:
        summaries[r["system"]][r["evidence"]]+=1
    if any(summaries.values()):
        fig,ax=plt.subplots(figsize=(6.8,3.7),layout="constrained")
        stacks=[("OFFICIAL_CORRECTNESS_QUALIFIED",GREEN),("REFERENCE_ONLY",BLUE),
                ("OFFICIAL_CALIBRATION_ONLY",ORANGE),("HOLD_CORRECTNESS",RED),
                ("HOLD_ENVIRONMENT",GRAY),("DIAGNOSTIC","#ad91bc"),("NOT_RUN","#e1e1e1")]
        start=np.zeros(len(order))
        for state,color in stacks:
            values=[summaries[k][state] for k in order]
            if any(values):
                ax.barh(order,values,left=start,color=color,label=state.replace("_"," "))
                start+=values
        ax.set(xlabel="Registered attempts with results",title="External reference status")
        ax.legend(frameon=False,fontsize=7)
        save(fig,out,"18_external_reproduction",
             "Count attempts, not GPU ranks or performance wins. A correctness-qualified reference "
             "can differ from the common platform in its model, algorithm, and serving contract.")
    physical=table(external/"external_physical_activity.csv")
    for suffix,title,phys in (
            ("19_star_draft_activity","StarSD physical reference window",
             [r for r in physical if r.get("process") and r.get("system")!="PV/D+TP"]),
            ("21_tp2_activity","PV/D+TP2 physical reference window",
             [r for r in physical if r.get("system")=="PV/D+TP" and number(r,"kernel_records",0)>0])):
        if not phys:
            continue
        fig,ax=plt.subplots(figsize=(6.2,3.5),layout="constrained")
        bars=ax.bar([r["process"] for r in phys],[100*number(r,"kernel_active") for r in phys],
                   color=[GREEN if r["evidence"]=="QUALIFIED_PHYSICAL_REFERENCE" else GRAY for r in phys])
        ax.set(ylabel="Kernel-active share (%)",ylim=(0,108),title=title)
        for bar,row in zip(bars,phys,strict=True):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,
                    "Qualified" if row["evidence"].startswith("QUALIFIED") else "Diagnostic",
                    ha="center",fontsize=8)
        save(fig,out,suffix,
             "The window uses host NVTX boundaries and a union of physical kernels for each GPU. "
             "It does not mean the GPU transfer engines or the runtime were idle.")

    online=table(external/"external_baseline_online_results.csv")
    index={(r.get("role"),r.get("service")):r for r in online
           if r.get("system")=="SPECTRE" and number(r,"offered",0)>0 and r.get("service")}
    if all((role,s) in index for role in ("ar","spectre") for s in ("main","secondary")):
        fig,aa=plt.subplots(1,2,figsize=(8.1,3.4),layout="constrained")
        for ax,s in zip(aa,("main","secondary"),strict=True):
            ax.bar(["Two-service AR","SPECTRE"],[number(index[r,s],"slo_goodput") for r in ("ar","spectre")],
                   color=[GRAY,BLUE])
            ax.set(ylabel="SLO-goodput (req/s)",title=f"{s.capitalize()} service")
        qualified=index["spectre","main"].get("evidence")=="OFFICIAL_CORRECTNESS_QUALIFIED"
        fig.suptitle("SPECTRE isolated two-service reference"+("" if qualified else " (diagnostic)"))
        save(fig,out,"20_spectre_two_service",
             "Two devices in both reference arms. Plot the main and secondary services separately. "
             "The remote verifier does not use the ordinary overlap scheduler. "
             "This is not a matched Qwen3-8B DFlash or EAGLE3 comparison.")

    matched=[r for r in table(external/"tp_matched_online_results.csv")
             if r.get("slo")=="PRIMARY_STREAMING" and r.get("baseline") in ("pd","2p_1dv")]
    if matched:
        fig,aa=plt.subplots(1,2,figsize=(9.3,max(3.8,.5*len(matched))),layout="constrained")
        ix=np.arange(len(matched))
        for ax,key,title in zip(aa,("goodput","tpot_p95_ms"),
                                ("Streaming SLO-goodput (req/s)","TPOT p95 (ms/token)"),strict=True):
            for shift,arm,label,color in ((-.20,"tp","TP reference",ORANGE),(.20,"native","Native P/DV",BLUE)):
                ax.barh(ix+shift,[number(r,f"{arm}_{key}") for r in matched],
                        height=.36,color=color,label=label)
            ax.set_xlabel(title)
            ax.set_yticks(ix,[f"{r['system']} {r['budget']}G · {r['method']} K{r['k']}"
                              f" · {r['workload']} @ {r['qps']} · n={r['n']}"
                              for r in matched],fontsize=7)
            ax.invert_yaxis()
        aa[0].legend(frameon=False)
        fig.suptitle("Same-platform TP and Native P/DV serving")
        save(fig,out,"22_tp_platform_comparison",
             "Each pair matches the physical devices, model, K, inputs, output policy and scheduled arrivals. "
             "The streaming goodput includes SLO-ineligible configurations, which are not ranked. "
             "Native P/DV uses a fixed matched-K arm; it is not necessarily the selected C8 deployment.")


def fixed_k_confirmations(out, heldout):
    labels={"g3_eagle3_long_sustained":"3 GPUs · EAGLE3 · LongBench",
            "g4_dflash_generation":"4 GPUs · DFlash · 1K/512",
            "g5_dflash_generation":"5 GPUs · DFlash · 1K/512"}
    groups=defaultdict(list)
    for r in table(heldout/"joint_k_replication.csv"):
        if r.get("frozen_case") in labels and r.get("evidence") in (
                "MEASURED_FIXED_CHOICES","ORIGINAL_FROZEN_SINGLE_START"):
            groups[r["frozen_case"]].append(r)
    keys=[k for k in labels if k in groups]
    if not keys:
        return
    fig,axes=plt.subplots(3,len(keys),figsize=(3.8*len(keys),7.8),
                         squeeze=False,layout="constrained")
    for i,k in enumerate(keys):
        rows=groups[k]
        a,b,c=axes[:,i]
        ticks=sorted({int(r["repeat"]) for r in rows})
        ks=sorted({int(r["k"]) for r in rows})
        for j,v in enumerate(ks):
            arms=sorted([r for r in rows if int(r["k"])==v],key=lambda r:int(r["repeat"]))
            x=[int(r["repeat"])+(.1 if j else -.1) for r in arms]
            for ax,metric,factor in ((a,"attainment",100),(b,"tpot_ms_p95",1),(c,"ttft_ms_p95",1)):
                ax.scatter(x,[factor*number(r,metric) for r in arms],color=(BLUE,RED)[j],
                           marker=("o","s")[j],label=f"K{v}",zorder=3)
                ax.set_xticks(ticks,["Initial" if t==1 else f"Repeat {t-1}" for t in ticks])
        a.axhline(90,color=GRAY,ls=":",lw=1)
        floor=min(75,min(100*number(r,"attainment") for r in rows)-2)
        a.set(title=labels[k],ylabel="Joint attainment (%)",ylim=(max(0,floor),101))
        a.legend(frameon=False,fontsize=8,loc="lower right")
        b.set(ylabel="TPOT p95 (ms/token)")
        c.set(ylabel="TTFT p95 (ms)")
    fig.suptitle("Fixed-K contrasts at the same P/DV allocation")
    save(fig,out,"23_fixed_k_replication",
         "Each marker is a separate server start. Within a start pair, requests and scheduled arrivals match. "
         "Repeats use the initial held-out document bank with new arrival seeds. "
         "The p95 contrasts do not indicate the sign of the paired mean. "
         "Post-discovery runs test fixed candidates; they do not change the scored selector decisions.")


def index(out):
    html=["<!doctype html><meta charset='utf-8'><title>SD-PDV Phase X figures</title>",
          "<style>body{font:16px system-ui;max-width:70rem;margin:2rem auto}img{max-width:100%}"
          "details{margin:1rem}summary{cursor:pointer}</style><h1>SD-PDV Phase X figures</h1>"]
    for f in sorted(out.glob("*.caption.txt")):
        stem=f.name.removesuffix(".caption.txt")
        html.append(f"<details><summary>{escape(stem.replace('_',' '))}</summary>"
                    f"<p>{escape(f.read_text())}</p><a href='{stem}.pdf'>Vector PDF</a>"
                    f"<p><img loading='lazy' src='{stem}.png' alt='{escape(stem)}'></p></details>")
    with (out/"index.html").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(html))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("motivation","architecture","headroom","heldout","previous","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--external",type=Path)
    a=p.parse_args()
    a.out.mkdir()
    plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,"pdf.fonttype":42,"font.size":10})
    motivation(a.out,read(a.motivation/"qps_axis.json"),a.previous)
    architecture(a.out,read(a.architecture/"architecture_receipt.json")["outcomes"],
                 table(a.architecture/"architecture_slo_sensitivity.csv"))
    method(a.out,read(a.headroom/"headroom.json"),a.heldout)
    fixed_k_confirmations(a.out,a.heldout)
    if a.external:
        external_figures(a.out,a.external)
    index(a.out)


if __name__=="__main__":
    main()
