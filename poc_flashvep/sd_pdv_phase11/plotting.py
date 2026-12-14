"""Generate static English-language figures from the released evidence tables."""

import argparse
import ast
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

from ..sd_pdv_phase7.common import digest, read, write as write_json
from ..sd_pdv_phase8 import plotting as phase8
from ..sd_pdv_phase10.motivation import load_csv, valid
from .motivation import QPS


BLUE,RED="#2866a1","#bc4143"
STYLE={"HOM":("#305f8e","o","Tuned homogeneous"),
       "HOM_LAYOUT":("#6889a6","h","Homogeneous, matched allocation"),
       "H6":("#947846","d","Heterogeneous round-robin"),
       "H7":("#7d5b98","D","Heterogeneous queue-aware"),
       "H8":("#c47328","s","Heterogeneous aggregate (H8)"),
       "H9":("#167a6c","o","HSWA (H9)"),
       "FEEDBACK":("#9b5381","P","HSWA with feedback"),
       "TP_AGG2":("#383838","v","Agg TP2"),"TP_AGG4":("#383838","v","Agg TP4"),
       "TP_PVD2":("#a8565c","^","PV TP2 + D"),"TP_PVD4":("#a8565c","^","PV TP4 + D")}
WORK={"w6":"LongBench Natural EOS","w2":"8K/256 interactive","mix":"Mixed interactive",
      "shift":"Time-varying interactive","w4":"1K/512 control","w1":"Prefill-heavy"}


def f(row, key):
    try:
        return float(row.get(key,""))
    except (TypeError,ValueError):
        return np.nan


def ci(row, key):
    try:
        values=ast.literal_eval(row[key])
        return tuple(map(float,values)) if len(values)==2 else None
    except (TypeError,ValueError,KeyError,SyntaxError):
        return None


def write(fig, out, name, caption=None):
    for ext in ("png","pdf"):
        fig.savefig(out/f"{name}.{ext}",dpi=185,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    if caption:
        (out/f"{name}.caption.txt").write_text(caption+"\n",encoding="utf-8")


def format_ax(ax):
    ax.grid(axis="y",alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True)


def physical(rows, out):
    for family, title in (("CONTROLLED_2GPU","2 GPU • 8K input, 512 output"),
                          ("NATURAL_3GPU","3 GPU • LongBench Natural EOS")):
        all_rows=[r for r in rows if r["axis"]==family]
        qualified=[r for r in all_rows if valid(r)]
        fig,ax=plt.subplots(figsize=(7,3.9),layout="constrained")
        for metric,err,col,tag in (("mean_kv_ms","kv_exposed_ci95_ms",BLUE,"P/DV — initial KV handoff"),
                ("mean_recurrent_ms","dv_remote_boundary_ci95_ms",RED,"PV/D — recurrent D/V boundary")):
            use=qualified if family=="CONTROLLED_2GPU" else [r for r in qualified if r["source_phase"]=="XI"]
            # No interpolation across missing integer-QPS points.
            if family=="CONTROLLED_2GPU":
                grid=QPS[family]
            else:
                grid=(1.,2.,3.,4.,5.,6.)
            levels=[median([f(r,metric) for r in use if f(r,"qps")==q])
                    if any(f(r,"qps")==q for r in use) else np.nan for q in grid]
            ax.plot(grid,levels,c=col,lw=1.6,label=tag)
            for r in qualified:
                q,v=f(r,"qps"),f(r,metric)
                inter=ci(r,err)
                bars=[[max(0,v-inter[0])],[max(0,inter[1]-v)]] if inter else None
                mark="o" if r["source_phase"]=="XI" or family=="CONTROLLED_2GPU" else "s"
                ax.errorbar(q,v,yerr=bars,c=col,marker=mark,mfc=col if mark=="o" else "white",
                            ms=5,capsize=3,linestyle="none")
        absent=[q for q in QPS[family] if not any(f(r,"qps")==q for r in qualified)]
        if absent:
            ax.text(.99,.98,"Not qualified: "+", ".join(f"{x:g}" for x in absent)+" QPS",
                    color="#555",ha="right",va="top",fontsize=8,transform=ax.transAxes)
        ax.set(title="Exposed overhead by offered load\n"+title+" • DFlash K15, 8192 batched tokens",
               xlabel="Offered QPS (requests/s)",ylabel="Mean latency per request (ms)",ylim=(0,None))
        if family=="NATURAL_3GPU":
            ax.set_xticks(range(1,7))
        format_ax(ax)
        handles,_=ax.get_legend_handles_labels()
        if family=="NATURAL_3GPU":
            handles += [Line2D([],[],c="#555",marker="o",ls="none",label="Phase XI"),
                        Line2D([],[],c="#555",marker="s",mfc="white",ls="none",label="Phase X reference")]
        fig.legend(handles=handles,loc="outside lower center",ncol=2,fontsize=8,frameon=False)
        write(fig,out,"kv_dv_qps_"+family.lower(),
              "Only qualified physical observations appear as cost points. Intervals are document-bootstrap "
              "95% confidence intervals when available. The recurrent boundary is not remote-only overhead.")

    qualified=[r for r in rows if r["axis"]=="NATURAL_3GPU" and valid(r)]
    if not qualified:
        return
    fig,frames=plt.subplots(2,3,figsize=(10.6,5.8),layout="constrained")
    for ax,key,label in zip(frames.flat,("dv_boundary_ms_per_observed_cycle","remote_rounds_mean",
                                  "ratio_mean_boundary_to_kv","remote_draft_kernel_active_percent",
                                  "remote_admitted_outstanding_at_arrival_mean",
                                  "remote_observed_remote_outstanding_at_send_mean_mean"),
                           ("D/V boundary (ms per observed cycle)","Speculative rounds per request",
                            "Mean D/V boundary / mean KV handoff","Draft GPU kernel-active (%)",
                            "Outstanding at request arrival","Remote Draft outstanding at send"),strict=True):
        for r in qualified:
            if np.isfinite(f(r,key)):
                ax.scatter(f(r,"qps"),f(r,key),s=32,color=RED,
                           marker="o" if r["source_phase"]=="XI" else "s")
        ax.set(xlabel="Offered QPS (requests/s)",ylabel=label)
        format_ax(ax)
    fig.suptitle("Qualified LongBench physical captures • DFlash K15")
    write(fig,out,"physical_rounds_ratio_draft_activity",
          "Circles denote Phase XI and squares denote Phase X. The metrics describe the captured window "
          "or its paired request subset, not all scheduled requests.")


def component_figure(rows,out):
    rows=[r for r in rows if r.get("evidence") in
          {"QUALIFIED_HOST_COMPONENT","QUALIFIED_REMOTE_COMPONENT"} and np.isfinite(f(r,"mean_ms"))]
    if not rows:
        return
    fig,ax=plt.subplots(figsize=(6.6,3.5),layout="constrained")
    sides=(("KV",BLUE,"P/DV KV component (host)"),("DV",RED,"PV/D boundary component (physical)"))
    for side,color,label in sides:
        for i,r in enumerate(x for x in rows if x["component"]==side):
            y=f(r,"mean_ms")
            window=ci(r,"ci95_ms")
            bounds=[[max(0,y-window[0])],[max(0,window[1]-y)]] if window else None
            ax.errorbar(f(r,"qps"),y,yerr=bounds,linestyle="none",marker="o",capsize=3,
                        color=color,label=label if not i else None)
    ax.set(title="Independently qualified overhead components",
           xlabel="Offered QPS (requests/s)",ylabel="Mean component cost per request (ms)",ylim=(0,None))
    format_ax(ax)
    fig.legend(loc="outside lower center",ncol=2,fontsize=8,frameon=False)
    write(fig,out,"high_load_independent_components",
          "Each point passes its component gate. The host and physical cohorts are separate. "
          "Do not interpret the values as a paired decomposition or a causal comparison.")


def updated_motivation(natural, reference, out):
    """Reuse qualified Phase VIII evidence and replace just the load panel."""
    archive=reference/"results.json"
    selected=reference/"representative_workload_selection.json"
    data=read(archive)
    rows=data["estimates"]
    bank=dict(
        input=[r|dict(input_k=r["input_tokens"]/1024) for r in rows
               if r["run"].startswith("sweep_in_") and r["output_tokens"]==512
               and r["input_tokens"]],
        output=[r for r in rows if r["run"].startswith("sweep_out_")
                and r["input_tokens"]==8192],
        acceptance=[r|dict(acceptance_percent=100*r["remote_acceptance_mean"])
                    for r in data["acceptance"] if r["run"]=="sweep_in_i8k"
                    and r["unique_documents"]>=4 and r.get("remote_acceptance_mean") is not None],
        k=[r for r in phase8.k_contracts([r for r in rows if r["run"].startswith("sweep_k_")])
           if r["method"]=="dflash"])
    fig,ax=plt.subplots(2,3,figsize=(13.8,7.7),layout="constrained")
    for at,key,field,label,grid,title in (
            (ax[0,0],"input","input_k","Input tokens (Ki)",[1,4,8,16,32],
             "(a) Input length • DFlash K15, 512 output"),
            (ax[0,1],"output","output_tokens","Output tokens",[64,128,256,512,1024],
             "(b) Output length • DFlash K15, 8K input"),
            (ax[1,0],"acceptance","acceptance_percent","Draft acceptance (%)",[],
             "(d) Acceptance • DFlash K15, 8K/512"),
            (ax[1,1],"k","k","Speculation length K",[7,15],
             "(e) Speculation length • DFlash, 8K/512")):
        rate=phase8.aspect(bank[key],"qps")
        suffix=f", {rate:g} QPS" if rate is not None else ""
        phase8.curve(at,bank[key],field,label,expected=grid,
                     note=title+suffix+"\nPhase VIII, 2 GPU",legend=False,
                     styles="None" if key=="acceptance" else "-")
    case=read(selected)["displayed_case"]
    rep=next((r for r in rows if r["run"]==case),None)
    phase8.two_bars(ax[1,2],rep)
    ax[1,2].set_title("(f) Held-out representative • Phase VIII, 2 GPU"+
                     ("\n"+phase8.case_label(rep) if rep else ""),fontsize=8,wrap=True)
    at=ax[0,2]
    points=[r for r in natural if r["axis"]=="NATURAL_3GPU" and valid(r)
            and r["source_phase"]=="XI"]
    grid=range(1,7)
    for key,interval,col in (("mean_kv_ms","kv_exposed_ci95_ms",phase8.BLUE),
                             ("mean_recurrent_ms","dv_remote_boundary_ci95_ms",phase8.RED)):
        xy={f(r,"qps"):f(r,key) for r in points}
        at.plot(grid,[xy.get(q,np.nan) for q in grid],color=col)
        for r in points:
            y=f(r,key)
            c=ci(r,interval)
            error=[[max(0,y-c[0])],[max(0,c[1]-y)]] if c else None
            at.errorbar(f(r,"qps"),y,yerr=error,fmt="o",color=col,ms=4.7,capsize=2.5)
    at.set(title="(c) Load • DFlash K15, LongBench Natural EOS\nPhase XI, 3 GPU",
           xlabel="Offered QPS (requests/s)",ylabel=phase8.Y,xticks=list(grid),ylim=(0,None))
    at.title.set_fontsize(9)
    for at in ax.flat:
        format_ax(at)
    handles=[Line2D([],[],c=co,lw=1.8,marker="o",label=label) for co,label in
             ((phase8.BLUE,"Exposed KV handoff"),(phase8.RED,"Recurrent D/V boundary"))]
    fig.legend(handles=handles,loc="outside lower center",ncol=2,frameon=False)
    fig.suptitle("Initial KV handoff and recurrent execution boundaries • measured workloads")
    write(fig,out,"multifactor_motivation_update",
          "Panels a, b, d, e and f reuse Phase VIII qualified 2-GPU measurements. "
          "Panel c uses qualified joint Phase XI 3-GPU captures; missing loads are blank. "
          "The acceptance panel uses qualified bins of the Phase VIII 8K input anchor with "
          "at least four unique documents per bin. This comparison is observational. "
          "Panels use different workloads and are not one dose-response series. "
          "D/V boundary is not a measure of remote-only cost.")
    write_json(out/"multifactor_reference_sources.json",{
        str(x):digest(x) for x in (archive,selected)})


def serving(rows,out,*,extra=False):
    cohorts=defaultdict(list)
    for r in rows:
        if r.get("protocol")=="A" and r.get("system") in STYLE:
            cohorts[r["method"],r["budget"],r["workload"]].append(r)
    for (m,b,w),registered in sorted(cohorts.items()):
        good=[r for r in registered if r.get("evidence") in
              {"SUSTAINED_HELDOUT","SCREENING_HELDOUT"}]
        if not good:
            continue
        fig, axs=plt.subplots(2,2,figsize=(8.8,6),sharex=True,layout="constrained")
        groups={s:[r for r in good if r["system"]==s] for s in STYLE}
        qps=sorted({f(r,"qps") for r in registered})
        panels=(("attainment","Joint SLO attainment (%)",100.),
                ("burst_ms_p95","Request burst-gap tail (ms)",1.),
                ("throughput_tok_s","Committed output (tokens/s)",1.),
                ("goodput_per_gpu","SLO-goodput per GPU (requests/s)",1.)) if extra else (
                ("goodput","SLO-goodput (requests/s)",1.),
                ("ttft_ms_p95","TTFT p95 (ms)",1.),
                ("tpot_ms_p95","TPOT p95 (ms/token)",1.),
                ("e2e_ms_p95","E2E p95 (seconds)",.001))
        for ax,(metric,label,scale) in zip(axs.flat,panels,strict=True):
            if metric=="goodput":
                ax.plot([0,max(qps)],[0,max(qps)],color="#777",ls=":",lw=1)
            elif metric=="attainment":
                ax.axhline(90.,color="#777",ls=":",lw=1)
            for system,arms in groups.items():
                if not arms:
                    continue
                col,marker,_=STYLE[system]
                def value(points):
                    xs=[f(p,metric)*scale for p in points if np.isfinite(f(p,metric))]
                    return median(xs) if xs else np.nan
                ys=[]
                for q in qps:
                    sel=[r for r in arms if f(r,"qps")==q]
                    sustained=[r for r in sel if r["evidence"]=="SUSTAINED_HELDOUT"]
                    ys.append(value(sustained or sel))
                    y=ys[-1]
                    if np.isfinite(y):
                        ax.scatter(q,y,c=col if sustained else "white",edgecolors=col,
                                   marker=marker,zorder=4,s=36)
                        if len(sustained)>1:
                            vals=[f(r,metric)*scale for r in sustained]
                            ax.vlines(q,min(vals),max(vals),color=col,linewidth=1.8)
                        elif (bounds:=ci((sustained or sel)[0],metric+"_ci95")):
                            ax.vlines(q,*(z*scale for z in bounds),color=col,linewidth=1.1)
                        if sustained and any(r["primary_feasible"]!="True" for r in sustained):
                            ax.scatter(q,y,marker="x",color="#333",s=23,zorder=5)
                ax.plot(qps,ys,c=col,alpha=.8,lw=1.45)
            positive=[f(r,metric)*scale for r in good
                      if np.isfinite(f(r,metric)) and f(r,metric)>0]
            log_scale=(metric in {"ttft_ms_p95","tpot_ms_p95","e2e_ms_p95","burst_ms_p95"}
                       and positive and max(positive)>25*min(positive))
            if log_scale:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5)))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
                ax.set(ylabel=label+" (log scale)")
            else:
                ax.set(ylabel=label,ylim=(0,None))
            if metric=="attainment":
                ax.set_ylim(0,103.)
            format_ax(ax)
        for ax in axs[1]:
            ax.set_xlabel("Offered QPS (requests/s)")
            ax.set_xticks(qps,[f"{x:g}" for x in qps])
        handles=[Line2D([],[],c=STYLE[s][0],marker=STYLE[s][1],label=STYLE[s][2])
                 for s,v in groups.items() if v]
        handles += [Line2D([],[],c="#555",marker="o",mfc="white",ls="none",label="Short held-out"),
                    Line2D([],[],c="#333",marker="x",ls="none",label="Sustained ineligible")]
        fig.legend(handles=handles,loc="outside lower center",ncol=min(4,len(handles)),
                   fontsize=8,frameon=False)
        fig.suptitle(f"Fixed deployment across load • {WORK.get(w,w)} • {m.upper()}, {b} GPU")
        suffix="_quality_and_efficiency" if extra else ""
        write(fig,out,f"serving_qps_{m}_{b}g_{w}"+suffix,
              "Fixed deployment across offered load. Filled markers have at least a 180-second arrival window. "
              "Hollow markers are shorter held-out runs. Bars show the across-start range for repeated "
              "sustained points, otherwise the document-bootstrap 95% interval when available. "
              "Crosses mark sustained ineligible points. A burst-gap tail is the p95 across the request-level "
              "p95 values of positive token-delivery gaps.")


def headroom(rows,out):
    groups=defaultdict(list)
    for r in rows:
        if r.get("evidence")=="DEVELOPMENT_SCREEN_MEASURED_ORACLE_ONLY" and np.isfinite(f(r,"gain")):
            groups[r["method"],r["budget"]].append(r)
    for (m,b),subset in sorted(groups.items()):
        labels=sorted({r["workload"] for r in subset})
        fig,axs=plt.subplots(1,len(labels),figsize=(3*len(labels),3.1),sharey=True,
                            squeeze=False,layout="constrained")
        for w,ax in zip(labels,axs[0],strict=True):
            rows_w=[r for r in subset if r["workload"]==w]
            ax.scatter([f(r,"qps") for r in rows_w],[100*f(r,"gain") for r in rows_w],
                       color="#167a6c",s=30)
            ax.axhline(0,color="#555",ls="--",lw=1)
            ax.set(title=WORK.get(w,w),xlabel="Offered QPS (requests/s)")
            format_ax(ax)
        axs[0,0].set_ylabel("SLO-goodput difference (%)")
        fig.suptitle(f"Measured screening headroom • {m.upper()}, {b} GPU")
        write(fig,out,f"development_headroom_{m}_{b}g",
              "Oracle-like comparison over development arms only. Not a sustained capacity or held-out result.")


def allocation_screen(rows,out):
    subset=[r for r in rows if r.get("workload")=="w6" and r.get("budget")=="5"
            and r.get("method")=="dflash" and r.get("producer_k")=="15"
            and f(r,"qps")==12 and r.get("heterogeneous")=="False"
            and r.get("layout") in {"1p_4dv","2p_3dv","3p_2dv"}
            and r.get("evidence")=="DEVELOPMENT_SCREEN"]
    if not subset:
        return
    fig,axs=plt.subplots(1,3,figsize=(8,3.05),layout="constrained")
    for ax,key,label,scale in zip(axs,("ttft_ms_p95","tpot_ms_p95","attainment"),
            ("TTFT p95 (ms)","TPOT p95 (ms/token)","Joint SLO attainment (%)"),
            (1.,1.,100.),strict=True):
        for k,col,marker in ((7,BLUE,"s"),(15,RED,"o")):
            line=sorted((int(r["layout"][0]),f(r,key)*scale) for r in subset
                        if set(ast.literal_eval(r["workers_k"]))=={k})
            if line:
                a,b=zip(*line)
                ax.plot(a,b,color=col,marker=marker,label=f"DV K{k}")
        if key=="ttft_ms_p95":
            ax.axhline(2000.,c="#777",ls="--",lw=1)
        if key=="tpot_ms_p95":
            ax.axhline(10.,c="#777",ls="--",lw=1)
        if key=="attainment":
            ax.axhline(90.,c="#777",ls="--",lw=1)
        ax.set(xlabel="Number of Prefill workers",ylabel=label,xticks=(1,2,3))
        format_ax(ax)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False,fontsize=8)
    fig.suptitle("Worker allocation trade-off • 5 GPU, LongBench, QPS 12")
    write(fig,out,"fixed_k_allocation_development",
          "Matched 64-request development screens. P stays at K15. The number of DV workers is five minus "
          "the number of Prefill workers. Dashed lines indicate the primary SLO thresholds.")


def capacity(rows,out):
    groups=defaultdict(list)
    for r in rows:
        if r.get("evidence")=="MEASURED_SUSTAINED" and r.get("system") in STYLE:
            groups[r["method"],r["budget"],r["workload"],r.get("protocol","A")].append(r)
    for (m,b,w,protocol),series in sorted(groups.items()):
        fig,ax=plt.subplots(figsize=(6.6,2.7),layout="constrained")
        for i,r in enumerate(series):
            x=f(r,"maximum_measured_sustainable_qps")
            high=f(r,"minimum_tested_infeasible_qps_above")
            col,mark,_=STYLE[r["system"]]
            ax.scatter(x,i,color=col,marker=mark,s=44,zorder=3)
            if np.isfinite(high):
                ax.hlines(i,x,high,color=col,alpha=.6,linestyle=":")
                ax.scatter(high,i,c=col,marker="x",s=36)
            else:
                ax.text(x,i,"   lower bound",fontsize=8,va="center")
        ax.set_yticks(range(len(series)),[STYLE[r["system"]][2] for r in series])
        ax.set(title=f"Sustainable SLO load • {WORK.get(w,w)}, {m.upper()}, {b} GPU, Protocol {protocol}",
               xlabel="Offered QPS (requests/s)",xlim=(0,None))
        format_ax(ax)
        suffix="" if protocol=="A" else f"_protocol_{protocol.lower()}"
        write(fig,out,f"sustainable_capacity_{m}_{b}g_{w}"+suffix,
              "Filled markers give the highest measured eligible QPS. Crosses give the next measured "
              "ineligible bound. An absent upper marker means that the experiment did not measure an upper bound.")


def routes(evidence,workers,out):
    candidates=[r for r in evidence if r.get("system")=="H9" and r.get("workload")=="mix"
                and r.get("protocol")=="A"
                and r.get("evidence")=="SUSTAINED_HELDOUT"]
    if not candidates:
        return
    ref=max(candidates,key=lambda r:(r.get("primary_feasible")=="True",f(r,"qps"),f(r,"goodput")))
    paired=[r for r in evidence if r.get("system") in {"H8","H9"} and
            all(r.get(k)==ref.get(k) for k in ("workload","method","budget","qps","repeat","protocol"))]
    assigned=defaultdict(int)
    per_worker=defaultdict(list)
    for r in workers:
        if r.get("role")!="d" or r.get("workload")!="mix" or f(r,"qps")!=f(ref,"qps"):
            continue
        for arm in paired:
            if r["run"]==arm["run"]:
                assigned[arm["system"],r["cls"],r["k"]]+=int(r["assigned"])
                per_worker[arm["system"],int(r["gpu"]),int(r["k"])].append(r)
    if not assigned:
        return
    classes=sorted({x[1] for x in assigned})
    ks=sorted({x[2] for x in assigned},key=int)
    names=sorted({x[0] for x in assigned})
    fig,axs=plt.subplots(1,len(names),figsize=(3.4*len(names),3.4),sharey=True,
                        squeeze=False,layout="constrained")
    for name,ax in zip(names,axs[0],strict=True):
        counts=np.asarray([[assigned[name,c,k] for k in ks] for c in classes])
        totals=counts.sum(axis=1,keepdims=True)
        fractions=np.divide(counts,totals,out=np.zeros_like(counts,dtype=float),where=totals>0)
        im=ax.imshow(fractions,vmin=0.,vmax=1.,cmap="Blues",aspect="auto")
        for y,x in np.ndindex(counts.shape):
            ax.text(x,y,str(counts[y,x]),color="white" if fractions[y,x]>.60 else "#222",ha="center",va="center")
        ax.set(title=STYLE[name][2],xlabel="DV worker speculation length")
        ax.set_xticks(range(len(ks)),[f"K{k}" for k in ks])
        ax.set_yticks(range(len(classes)),[x.title() for x in classes])
    fig.colorbar(im,ax=list(axs[0]),label="Fraction of requests in class",shrink=.77)
    fig.suptitle(f"Actual routing • mixed interactive, {ref['budget']} GPU, QPS {ref['qps']}")
    write(fig,out,"observed_mixed_class_to_k",
          "Labels give assigned requests. Color shows within-class share. This is realized routing, not a "
          "counterfactual estimate of the best K for each class.")
    if len(names)<2 or not per_worker:
        return
    lanes=sorted({(g,k) for _,g,k in per_worker})
    fig,axs=plt.subplots(1,2,figsize=(7.55,3.5),layout="constrained")
    xx=np.arange(len(lanes))
    for i,name in enumerate(names):
        batches=[per_worker[name,g,k] for g,k in lanes]
        counts=[sum(int(r["assigned"]) for r in group) for group in batches]
        means=[sum(int(r["assigned"])*f(r,"avg_active_before") for r in g)/n if n else np.nan
               for g,n in zip(batches,counts,strict=True)]
        offsets=xx+(i-(len(names)-1)/2)*.35
        axs[0].bar(offsets,100*np.asarray(counts)/sum(counts),width=.34,
                   color=STYLE[name][0],label=STYLE[name][2])
        axs[1].bar(offsets,means,width=.34,color=STYLE[name][0])
    for at,yl in zip(axs,("Share of DV assignments (%)","Mean active before assignment"),
                     strict=True):
        at.set_xticks(xx,[f"GPU {g}\nK{k}" for g,k in lanes])
        at.set(ylabel=yl)
        format_ax(at)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,frameon=False,fontsize=8)
    fig.suptitle(f"Observed DV routing load • mixed interactive, {ref['budget']} GPU, QPS {ref['qps']}")
    write(fig,out,"observed_mixed_per_worker_load",
          "Denominators are routed requests. Active counts are observed when routing selects that worker. "
          "These counts are not GPU kernel utilization or a causal estimate of pool fragmentation.")


def feedback_timeline(rows,out):
    traces=defaultdict(list)
    for r in rows:
        if r.get("run") and np.isfinite(f(r,"epoch")):
            traces[r["run"],r["workload"],r["qps"]].append(r)
    if not traces:
        return
    (name,w,qps),data=max(traces.items(),key=lambda x:(x[0][1]=="shift",len(x[1])))
    zero=min(f(x,"epoch") for x in data)
    fig,ax=plt.subplots(figsize=(7,3.4),layout="constrained")
    groups=defaultdict(list)
    for r in sorted(data,key=lambda x:f(x,"epoch")):
        groups[r["gpu"],r["k"],r["cls"]].append(r)
    for (g,k,c),rs in sorted(groups.items()):
        x=[0.]+[f(x,"epoch")-zero for x in rs]
        y=[f(rs[0],"before")]+[f(x,"after") for x in rs]
        ax.step(x,y,where="post",label=f"GPU {g}, K{k}, {c}")
        ax.scatter(x[1:],y[1:],s=18)
    ax.set(title=f"Actual feedback updates • {WORK.get(w,w)}, QPS {qps}",
           xlabel="Seconds since the first feedback update",ylabel="Streaming-risk correction")
    format_ax(ax)
    fig.legend(loc="outside lower center",ncol=3,fontsize=7,frameon=False)
    write(fig,out,"feedback_timeline",
          f"Recorded updates in {name}. Updates use completed requests only. "
          "No worker changes K and no active request migrates.")


def prefill_response(rows,out):
    subset={(f(r,"qps"),r["system"]):r for r in rows
            if r.get("protocol")=="A" and r.get("repeat")=="1"
            and r.get("budget")=="5" and r.get("method")=="dflash" and r.get("workload")=="w6"
            and r.get("evidence")=="SUSTAINED_HELDOUT" and r.get("system") in {"HOM","H8","H9"}
            and f(r,"prefill_http_n")==f(r,"completed")>0}
    systems=("HOM","H8","H9")
    qps=(10.,14.)
    if not all((q,s) in subset for q in qps for s in systems):
        return
    fig,axs=plt.subplots(1,2,figsize=(7.9,3.7),layout="constrained")
    for q,ax in zip(qps,axs,strict=True):
        start=[f(subset[q,s],"prefill_http_ms_mean")/1000. for s in systems]
        rest=[f(subset[q,s],"prefill_ready_to_first_ms_mean")/1000. for s in systems]
        ax.bar(systems,start,color=BLUE,label="Prefill HTTP response")
        ax.bar(systems,rest,bottom=start,color="#d99955",label="Prefill response to first token")
        ax.set(title=f"QPS {q:g}",ylabel="Mean exposed interval (seconds)")
        format_ax(ax)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2,fontsize=8,frameon=False)
    fig.suptitle("Where first-token delay accumulates • LongBench, DFlash, 5 GPU")
    write(fig,out,"first_token_prefill_intervals_5g",
          "The panels use different vertical ranges. The bars include two ordered client intervals from "
          "completed split requests in the first sustained start. Prefill HTTP includes queueing, execution "
          "and response handling. It is not Prefill GPU time. Client dispatch time is outside the bars.")


def routing_ablation(rows,out):
    same=[r for r in rows if r.get("protocol")=="A" and r.get("scope")=="SUSTAINED_HELDOUT"
          and r.get("other") in {"H7","H8"} and r.get("same_worker_k_vector")=="True"
          and r.get("same_producer_k")=="True" and f(r,"paired_routing_observations")>0]
    if not same:
        return
    fig,axs=plt.subplots(1,2,figsize=(8.2,3.7),sharex=True,layout="constrained")
    for ax,metric,band,yl in (
            (axs[0],"paired_goodput_difference_req_s","paired_goodput_difference_ci95_req_s",
             "HSWA − baseline goodput (requests/s)"),
            (axs[1],"matched_output_tpot_mean_delta_ms","matched_output_tpot_delta_ci95_ms",
             "HSWA − baseline mean TPOT (ms/token)")):
        ax.axhline(0,color="#666",ls=":",lw=1)
        for r in same:
            x=100*f(r,"paired_different_k_assignments")/f(r,"paired_routing_observations")
            y=f(r,metric)
            if not np.isfinite(y):
                continue
            color=STYLE[r["other"]][0]
            ok=r["ours_feasible"]==r["other_feasible"]=="True"
            if (c:=ci(r,band)):
                ax.vlines(x,*c,color=color,alpha=.43)
            ax.scatter(x,y,s=31,facecolors=color if ok else "white",
                       edgecolors=color,marker=STYLE[r["other"]][1])
        ax.set(xlabel="Requests with a different assigned K (%)",ylabel=yl)
        format_ax(ax)
    handles=[Line2D([],[],ls="none",color=STYLE[s][0],marker=STYLE[s][1],label=STYLE[s][2])
             for s in ("H7","H8")]
    handles.append(Line2D([],[],ls="none",color="#777",marker="o",mfc="white",
                          label="At least one arm ineligible"))
    fig.legend(handles=handles,loc="outside lower center",ncol=3,fontsize=8,frameon=False)
    fig.suptitle("Routing changes and performance • same worker composition, sustained starts")
    write(fig,out,"routing_ablation_matched_sustained",
          "Each marker is one matched load and independent start. The TPOT panel uses only "
          "requests with identical full outputs. Bars give document-bootstrap 95% intervals. "
          "A different K assignment is not a randomized treatment.")


def history_comparison(rows,out):
    groups=defaultdict(list)
    for r in rows:
        if r.get("evidence")=="PREDICTED_DEVELOPMENT_ONLY":
            groups[r["history"]].append(r)
    names=[h for h in ("A","B","C","all","A_equal","B_equal","C_equal") if groups.get(h)]
    if not names:
        return
    fig,axs=plt.subplots(1,2,figsize=(8,3.45),layout="constrained")
    xx=np.arange(len(names))
    cols=["#476d91" if not h.endswith("_equal") else "#92a9bf" for h in names]
    labels=[h.replace("_equal","\n40 cohorts").replace("all","A+B+C") for h in names]
    passing=[[r for r in groups[h] if r.get("actual_development_feasible")=="True"] for h in names]
    rate=[100*len(ok)/len(groups[h]) for h,ok in zip(names,passing,strict=True)]
    axs[0].bar(xx,rate,color=cols)
    for x,h,ys,y in zip(xx,names,passing,rate,strict=True):
        axs[0].annotate(f"{len(ys)}/{len(groups[h])}",(x,y),xytext=(0,3),
                        textcoords="offset points",ha="center",fontsize=8)
    regret=[[100*f(r,"development_regret") for r in ok if np.isfinite(f(r,"development_regret"))]
            for ok in passing]
    axs[1].bar(xx,[median(g) if g else np.nan for g in regret],color=cols)
    for ax,yl in zip(axs,("Eligible choices (% of cells)",
                          "Median goodput regret of eligible choices (%)"),strict=True):
        ax.set_xticks(xx,labels,fontsize=7)
        ax.set(ylabel=yl)
        format_ax(ax)
    axs[0].set_ylim(0,112)
    fig.suptitle("History source comparison • offline ranking of measured development candidates")
    write(fig,out,"historical_capacity_replay",
          "Bars are from rankings of available homogeneous development configurations. "
          "They are not held-out deployment accuracy or measured capacity. Candidate K "
          "coverage can differ even when sources use the same number of historical cohorts.")


def method_overview(out):
    fig,ax=plt.subplots(figsize=(8.3,3.2),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    def box(x,y,w,h,txt,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.015",facecolor=color,
                                    edgecolor="#657483",linewidth=.8))
        ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=10,color="#203346")
    def arrow(x,y,a,b,text=None):
        ax.annotate("",xy=(a,b),xytext=(x,y),arrowprops=dict(arrowstyle="->",color="#586b7d",lw=1.35))
        if text:
            ax.text((x+a)/2,(y+b)/2+.038,text,ha="center",fontsize=8)
    box(.32,.77,.38,.14,"Historical capacity + development SLOs\nFreeze one worker composition", "#f0f1f3")
    box(.03,.38,.19,.17,"Native Prefill\nworker pool", "#dce8f4")
    box(.39,.35,.25,.22,"Online DV routing\nQueue + streaming risk", "#d7eee7")
    box(.79,.56,.18,.16,"DV pool: K7", "#f8e5d5")
    box(.79,.20,.18,.16,"DV pool: K15", "#f8e5d5")
    arrow(.51,.75,.51,.588)
    arrow(.24,.47,.375,.47,"KV descriptor")
    arrow(.65,.52,.775,.64)
    arrow(.65,.40,.775,.28)
    ax.text(.5,.075,"K stays fixed on each worker. A request never migrates.",ha="center",fontsize=10)
    fig.suptitle("Heterogeneous speculation-aware P/DV • conceptual")
    write(fig,out,"hswa_method_overview",
          "Example DFlash composition. Each DV pool can contain more than one worker. Only new requests route "
          "to a selected worker. The diagram does not imply a measured performance gain.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("motivation","serving","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--components",type=Path)
    p.add_argument("--phase8-tables",type=Path)
    p.add_argument("--history",type=Path)
    a=p.parse_args()
    a.out.mkdir()
    method_overview(a.out)
    physical_rows=load_csv(a.motivation/"qps_overhead_sweep.csv")
    physical(physical_rows,a.out)
    if a.phase8_tables:
        updated_motivation(physical_rows,a.phase8_tables,a.out)
    if a.components:
        component_figure(load_csv(a.components/"independent_components.csv"),a.out)
    actual=load_csv(a.serving/"main_qps_sweep.csv")
    serving(actual,a.out)
    serving(actual,a.out,extra=True)
    headroom(load_csv(a.serving/"heterogeneous_headroom.csv"),a.out)
    allocation_screen(load_csv(a.serving/"development_online.csv"),a.out)
    capacity(load_csv(a.serving/"sustainable_capacity.csv"),a.out)
    prefill_response(actual,a.out)
    routes(actual,load_csv(a.serving/"worker_utilization.csv"),a.out)
    feedback_timeline(load_csv(a.serving/"routing_feedback.csv"),a.out)
    routing_ablation(load_csv(a.serving/"method_ablation.csv"),a.out)
    if a.history:
        history_comparison(load_csv(a.history/"history_comparison.csv"),a.out)


if __name__=="__main__":
    main()
