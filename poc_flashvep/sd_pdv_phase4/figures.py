"""Generate Phase IV scientific figures from measured receipts."""

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

from .region import family


ARCH={"Agg":"#808080","P/DV":"#6489D0","PV/D":"#299C83","PD/V":"#D99A3B",
      "Full PDV":"#8763A9"}
STAGE={"P":"#6489D0","D":"#299C83","V":"#D99A3B","MIX":"#836DA3",
       "UNCLASSIFIED":"#909090","OTHER":"#AAB3BD"}
LAYOUT=["agg","pd","pv_d","pd_v"]
METHOD={"eagle3":"EAGLE3","dflash":"DFlash"}
WORKLOAD={"w1":"16K/128","w4":"1K/512","w6":"Natural LongBench"}


def export(fig,out,name,caption):
    fig.text(.025,.023,caption,ha="left",va="bottom",fontsize=8,wrap=True)
    fig.tight_layout(rect=(0,.08,1,.97))
    fig.savefig(out/(name+".png"),dpi=230,bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)


def blank(ax, text="Not measured"):
    ax.text(.5,.5,text,transform=ax.transAxes,ha="center",va="center",color="#555555")
    ax.set_xticks([])
    ax.set_yticks([])


def schematic(out):
    fig,ax=plt.subplots(figsize=(10.3,5.4))
    examples=[
        ("AR: prefill → decode",["P","AR","AR","AR"]),
        ("SD: prefill → draft → verify → commit",["P","D","V","D","V"]),
        ("Agg",["PDV","PDV"]),("P/DV",["P","DV"]),
        ("PV/D",["PV","D"]),("PD/V",["PD","V"]),
    ]
    for i,(name,blocks) in enumerate(examples):
        y=len(examples)-i-1
        for j,block in enumerate(blocks):
            x=j*.95
            for m,label in enumerate(block if block!="AR" else ("AR",)):
                n=len(block) if block!="AR" else 1
                ax.add_patch(Rectangle((x+m*.78/n,y-.23),.77/n,.46,
                                       color=STAGE.get(label,"#909090")))
            ax.text(x+.39,y,block,ha="center",va="center",color="white",weight="bold")
    ax.set_yticks(range(len(examples)),[r[0] for r in examples[::-1]])
    ax.set(xlim=(-.1,4.72),ylim=(-.55,5.55),title="Speculation restructures the decode stage")
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    export(fig,out,"fig01_decode_roles","Conceptual sequence and physical placement labels. The widths do not represent latency.")


def demand(profiles,out):
    for evidence,name in [("QUALIFIED_PHYSICAL_PROFILE","fig02_demand"),
                          ("DIAGNOSTIC_PROFILE","fig02b_demand_diagnostic")]:
        values=[r for r in profiles if r["evidence"]==evidence]
        fig,axes=plt.subplots(1,2,figsize=(12,max(2.7,.47*len(values)+1.65)),
                              gridspec_kw={"width_ratios":[1.65,1]})
        if not values:
            for ax in axes:
                blank(ax)
        else:
            def label(r):
                method=METHOD.get(r["method"],r["method"])
                work=WORKLOAD.get(r["workload"],r["workload"])
                return f"{method} K{r['k']} · {work} · Q{r['qps']:g} · {family(r['layout'])}"
            labels=[label(r) for r in values]
            frequency=Counter(labels)
            labels=[f"{name} · {'Full callbacks' if 'full_callbacks' in r['source'] else 'Short capture'}"
                    if frequency[name]>1 and evidence.startswith("QUALIFIED") else
                    f"{name} · {Path(r['source']).parent.name}" if frequency[name]>1 else name
                    for name,r in zip(labels,values,strict=True)]
            n=len(values)
            start=np.zeros(n)
            for stage in ("P","D","V","OTHER"):
                share=np.asarray([100*(r["physical_shares"][stage] if stage!="OTHER" else
                                      1-sum(r["physical_shares"].values())) for r in values])
                axes[0].barh(labels,share,left=start,label=stage,color=STAGE[stage])
                if stage in "PDV":
                    for i,(x,w) in enumerate(zip(start,share,strict=True)):
                        if w>=7:
                            axes[0].text(x+w/2,i,f"{w:.1f}%",ha="center",va="center",
                                         color="white",fontsize=8)
                    axes[1].barh(np.arange(n)+(dict(P=-.25,D=0,V=.25)[stage]),
                                 [(r.get("gpu_ms_per_emitted_token") or {}).get(stage,np.nan)
                                  for r in values],height=.24,color=STAGE[stage])
                start+=share
            axes[0].legend(ncols=4,loc="upper center",bbox_to_anchor=(.5,1.20),frameon=False)
            axes[0].set(xlim=(0,100),xlabel="Share of measured kernel-active GPU time (%)")
            axes[1].set(yticks=[],xlabel="Window GPU-ms per emitted token")
        fig.suptitle("Qualified physical demand" if evidence.startswith("QUALIFIED") else
                     "Diagnostic captures — observer gate not met")
        export(fig,out,name,"Kernel-active time is aggregated across the physical GPUs. Other includes mixed and unclassified work.")


def interference(replays,out):
    values=[]
    for data in replays:
        for role,r in data["summary"].items():
            if "p95_ratio" in r:
                values.append((f"{data['method']} K{data['k']} / {data['pair']} / {role}",
                               r["p95_ratio"],role,r["clean_drift"]<=.05))
    fig,ax=plt.subplots(figsize=(9,max(3,len(values)*.34+1.6)))
    if not values:
        blank(ax)
    for name,ratio,role,qualified in values:
        ax.barh(name,ratio,color=STAGE.get(role,"#AAAAAA"),
                hatch="" if qualified else "////",edgecolor="#555555")
        ax.text(ratio+.04,name,f"{ratio:.2f}×",va="center",fontsize=8)
    if values:
        ax.axvline(1,color="black",linewidth=.9)
        ax.set(xlabel="Colocated p95 / mean of standalone p95 values",xlim=(0,max(x[1] for x in values)+.35))
    ax.set_title("Cross-stage interference under fixed Native replay")
    export(fig,out,"fig03_interference","Offline GPU-event replay. Hatched bars exceed 5% standalone drift. The result is not online service latency.")


def case_panels(cases,rows,out):
    items=defaultdict(list)
    for row in rows:
        if (row["layout"] in LAYOUT and row["correctness_only"].lower()!="true"
                and row.get("observer_run",row["profile_offset"]).lower()!="true"
                and not row.get("runtime_gate")):
            items[(row["run"],row["workload"],row["qps"])].append(row)
    for metric,label in (("ttft_ms","TTFT p95 (ms)"),("tpot_ms","TPOT p95 (ms/token)"),
                         ("e2e_ms","E2E latency p95 (ms)"),("goodput","SLO goodput (answers/s)"),
                         ("burst_p99_ms","Positive burst gap p99 (ms)"),
                         ("slo_attainment","SLO attainment (fraction)"),
                         ("completed","Normal completions (requests)")):
        fig,axs=plt.subplots(4,2,figsize=(11.3,10.7))
        for ax,case in zip(axs.flat,cases,strict=False):
            runs=case.get("runs",[case.get("run")])
            value=[r for run in runs for r in
                   items.get((run,case.get("workload"),str(case.get("qps"))),())]
            ax.set_title(case["label"],fontsize=10)
            if not value:
                blank(ax,case.get("status","Not established"))
                continue
            arm=defaultdict(list)
            for r in value:
                if r.get(metric):
                    arm[r["layout"]].append(float(r[metric]))
            starts=len({r["arrival_schedule_sha256"] for r in value})
            subtitle=f"QPS {case['qps']}, N={value[0]['offered']}"
            if starts>1:
                subtitle+=f"/start, {starts} starts"
            ax.set_title(case["label"]+"\n"+subtitle,fontsize=9.5)
            for i,a in enumerate(LAYOUT):
                if arm[a]:
                    mid=median(arm[a])
                    err=([mid-min(arm[a])],[max(arm[a])-mid]) if len(arm[a])>1 else None
                    ax.bar(i,mid,color=ARCH[family(a)],yerr=err,capsize=2)
                else:
                    ax.text(i,0,"N/M",ha="center",fontsize=8)
            ax.set_xticks(range(4),[family(a) for a in LAYOUT])
            ax.set_ylabel(label)
        fig.suptitle("Placement cases — measured workloads and explicit gaps")
        export(fig,out,"fig04_"+metric,
               "Repeated cells show the median and start-to-start range. Compare bars within each panel. "
               "Metric-specific leads do not establish an overall winner.")


def region_point(ax,row,x,y):
    label=row["goodput_leader"]
    color=ARCH[family(label)] if label else "#C9CDD1"
    if row["status"]=="UNMEASURED":
        ax.scatter(x,y,color="#87909C",marker="x",s=48)
    elif row["status"]=="RUNTIME_INFEASIBLE":
        ax.scatter(x,y,facecolor="none",edgecolor="#87909C",marker="^",s=62)
    elif row["status"]=="ALL_SLO_INFEASIBLE":
        ax.scatter(x,y,color="#C9CDD1",marker="s",s=55)
    else:
        ax.scatter(x,y,color=color if row["status"]!="NEAR_TIE" else "none",
                   edgecolor=color,marker="o",s=62)


def region_scatter(regions,rows,out):
    shapes={(r["workload"],r["prompt_order_sha256"]):(
        int(r["input_contract"]),int(r["overall_max_output"]))
        for r in rows if r["natural_eos"].lower()=="false"}
    observed=[r | {"input":shapes[r["workload"],r["prompts"]][0],
                   "output":shapes[r["workload"],r["prompts"]][1]}
              for r in regions if r["gpu_budget"]=="2" and r["split"]=="screen" and
              (r["workload"],r["prompts"]) in shapes and not r["requested_total_kv_gib"]]
    fig,axs=plt.subplots(2,3,figsize=(13.2,7.3))
    for axes,(method,k) in zip(axs,(("eagle3","5"),("dflash","15")),strict=True):
        eligible=[r for r in observed if r["method"]==method]
        tag=METHOD[method]
        by_qps=defaultdict(list)
        for r in eligible:
            if r["k"]==k:
                by_qps[(r["offered_qps"],r["n"])].append(r)
        best_slice=max(by_qps,default=None,key=lambda q:len(
            {(r["input"],r["output"]) for r in by_qps[q]}))
        panels=[
            (by_qps.get(best_slice,()),"input","output","Input tokens","Max output tokens",
             f"{tag} K{k}, Q{best_slice[0]}" if best_slice else tag),
            ([r for r in eligible if r["k"]==k and r["output"]==512],
             "input","offered_qps","Input tokens","Offered QPS",f"{tag} K{k}, max 512 output"),
            ([r for r in eligible if r["input"]==1024 and r["output"]==512],
             "k","offered_qps","Draft length K","Offered QPS",f"{tag}, 1K/512"),
        ]
        for ax,(cells,x,y,xl,yl,title) in zip(axes,panels,strict=True):
            ax.set_title(title,fontsize=10)
            if not cells:
                blank(ax)
                continue
            for row in cells:
                region_point(ax,row,float(row[x]),float(row[y]))
            if x=="input":
                ax.set_xscale("log",base=2)
            if y=="output":
                ax.set_yscale("log",base=2)
            ax.set(xlabel=xl,ylabel=yl)
    fig.suptitle("Measured two-GPU region cells")
    axs[1,2].legend(handles=[Line2D([0],[0],marker="o",linestyle="",markersize=7,
                                  markerfacecolor=color,markeredgecolor=color,label=label)
                           for label,color in ARCH.items() if label!="Full PDV"],
                  title="Eligible leader",loc="best",fontsize=8)
    export(fig,out,"fig05_two_gpu_region",
           "Open circle: near tie. Cross: missing arm. Triangle: runtime hold. Gray square: no SLO-eligible arm. "
           "Colors identify measured leaders only. Blank areas are unmeasured.")


def budget_region_map(regions,out):
    widths=(("w1","16K/128"),("w4","1K/512"),("w6","Natural LongBench"))
    ylookup={key:i for i,(key,_) in enumerate(widths)}
    expected={"Agg","P/DV","PV/D","PD/V"}
    selected={}
    for row in regions:
        if (row["split"]!="screen" or row["requested_total_kv_gib"] or
                row["workload"] not in ylookup or row["batch_invariant"]!="False"):
            continue
        groups={family(x) for x in row["candidates"].split("/") if x}
        groups.update(family(x) for x in row["unobserved"].split("/") if x)
        if not expected<=groups:
            continue
        key=tuple(row[k] for k in ("method","k","workload","gpu_budget","gpus",
                                   "offered_qps","prompts","arrivals"))
        previous=selected.get(key)
        # Use the largest registered candidate set on the same trace, regardless of the winner.
        size=lambda v:int(v["candidate_count"])+len(v["unobserved"].split("/"))*bool(v["unobserved"])
        if previous is None or size(row)>size(previous):
            selected[key]=row
    fig,axes=plt.subplots(2,3,figsize=(13.5,6.7),sharex="row")
    for group,(method,k) in zip(axes,(("eagle3","5"),("dflash","15")),strict=True):
        for ax,n in zip(group,("2","3","4"),strict=True):
            points=defaultdict(list)
            for row in selected.values():
                if (row["method"],row["k"],row["gpu_budget"])==(method,k,n):
                    points[(float(row["offered_qps"]),row["workload"])].append(row)
            for (qps,workload),basis in points.items():
                basis.sort(key=lambda x:(x["gpus"],x["arrivals"]))
                offsets=np.linspace(-.22,.22,len(basis)) if len(basis)>1 else [0.]
                for row,offset in zip(basis,offsets,strict=True):
                    region_point(ax,row,qps,ylookup[workload]+offset)
            ax.set(title=f"{METHOD[method]} K{k} · {n} GPU",xlabel="Offered QPS",
                   ylim=(-.48,len(widths)-.52),yticks=range(len(widths)))
            ax.set_yticklabels([label for _,label in widths],fontsize=8)
            ax.grid(axis="x",alpha=.22)
    fig.suptitle("Observed SD architecture regions by GPU budget")
    handles=[Line2D([0],[0],marker="o",linestyle="",color=color,label=name)
             for name,color in ARCH.items()]
    axes[0,2].legend(handles=handles,ncol=2,loc="upper left",fontsize=7,frameon=False)
    export(fig,out,"fig07c_budget_regions",
           "Registered four-family comparisons only. Offsets separate traces at the same load. "
           "Gray markers indicate missing, runtime-held, or SLO-infeasible cells; open circles indicate near ties. "
           "Higher offered loads are distinct observations.")


def ratio_and_budget(rows,out):
    subset=[r for r in rows if r["correctness_only"].lower()!="true" and
            r.get("observer_run",r["profile_offset"]).lower()!="true" and
            not r.get("runtime_gate") and r["method"]!="ar"]
    ratio_arms=(("1p_2dv","2p_1dv"),("1pv_2d","2pv_1d"),("1pd_2v_replicas","2pd_1v"))
    cells=defaultdict(dict)
    for r in subset:
        keys=("gpus","method","k","workload","qps","prompt_order_sha256","arrival_schedule_sha256")
        # Keep the designated ratio paths. A graph-tuned ablation does not
        # replace its matched eager-path point after the result is known.
        if r["gpu_budget"]=="3" and "graph_online" not in r["run"]:
            cells[tuple(r[k] for k in keys)].setdefault(r["layout"],r)
    fig,axs=plt.subplots(1,3,figsize=(12.7,5.6))
    for (lo,hi),ax in zip(ratio_arms,axs,strict=True):
        both=[(key,match[lo],match[hi]) for key,match in cells.items() if lo in match and hi in match]
        # Sample an axis spread, not the biggest gains.
        both.sort(key=lambda x:(x[0][1],x[0][3],float(x[0][4]),x[0][0]))
        if len(both)>12:
            choices=np.linspace(0,len(both)-1,num=12,dtype=int)
            both=[both[i] for i in choices]
        ax.set_title(family(lo))
        if not both:
            blank(ax)
            continue
        labels=[f"{k[1]} · {k[3]} · Q{k[4]} · GPU {k[0]}" for k,_,_ in both]
        y=np.arange(len(both))
        for j,ratio in enumerate(("1:2","2:1"),start=1):
            ax.barh(y+(.18 if j==1 else -.18),[float(x[j]["goodput"]) for x in both],
                    height=.33,color=ARCH[family(lo)],alpha=(1 if j==1 else .45),label=ratio)
        ax.set_yticks(y,labels)
        ax.set_xlabel("SLO goodput (answers/s)")
        ax.legend(frameon=False)
    fig.suptitle("Matched three-GPU worker-ratio observations")
    export(fig,out,"fig06_worker_ratio","Same GPU set and offered trace within each pair. The 1PD/2V path uses private Draft replicas on the colocated GPU.")

    links=defaultdict(lambda:defaultdict(list))
    for r in subset:
        if r["split"]!="screen" or r["requested_total_kv_gib"] or r["batch_invariant"]!="False":
            continue
        key=(r["method"],r["k"],r["workload"],r["qps"],r["prompt_order_sha256"],r["arrival_schedule_sha256"])
        links[key][int(r["gpu_budget"])].append(r)
    fig,axs=plt.subplots(1,2,figsize=(11.6,4.9))
    for ax,method in zip(axs,("eagle3","dflash"),strict=True):
        n=0
        for key,groups in links.items():
            if key[0]!=method or len(groups)<2:
                continue
            pairs={}
            for budget,choices in sorted(groups.items()):
                eligible=[r for r in choices if float(r["slo_attainment"])>=.90]
                if eligible:
                    pairs[budget]=max(eligible,key=lambda r:(float(r["goodput"]),-float(r["e2e_ms"])))
            if len(pairs)<2:
                continue
            n+=1
            for budget,r in pairs.items():
                ax.scatter(budget,float(r["goodput"]),color=ARCH[r["family"]],s=58,zorder=3)
            ax.plot(list(pairs),[float(r["goodput"]) for r in pairs.values()],alpha=.55,
                    label=f"{key[2]} K{key[1]} Q{key[3]}")
        ax.set_title(method)
        if not n:
            blank(ax,"No matched eligible budget pair")
            continue
        ax.set(xticks=[2,3,4],xlabel="Physical GPU budget",ylabel="SLO goodput (answers/s)")
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Matched fixed-load GPU-budget comparisons")
    export(fig,out,"fig07_budget_migration","Markers show the best observed eligible candidate at a fixed offered trace. A missing GPU budget has no marker.")


def sustained_queues(rows,queue,out):
    panels=[("dflash_ratio_sustained_w4","1K/512, offered QPS 14"),
            ("dflash_ratio_sustained_w6","Natural LongBench, offered QPS 9.5")]
    recovery="dflash_ratio_recovery_w6"
    if any(row["run"]==recovery for row in rows):
        panels.append((recovery,"Natural LongBench, offered QPS 6.4"))
    ratios={"agg":("Agg",ARCH["Agg"],"-"),"1p_2dv":("1P/2DV",ARCH["P/DV"],"-"),
            "2p_1dv":("2P/1DV",ARCH["P/DV"],"--")}
    plotted=defaultdict(list)
    for sample in queue:
        plotted[sample["source"]].append(sample)
    def plot_scope(ax,runs,title,roles):
        if isinstance(runs,str):
            runs=(runs,)
        for r in rows:
            if r["run"] not in runs or r["layout"] not in roles or r.get("runtime_gate"):
                continue
            label,color,style=roles[r["layout"]]
            points=sorted(plotted[r["source"]],key=lambda q:float(q["t"]))
            if not points:
                continue
            ax.plot([float(q["t"]) for q in points],[int(q["users"]) for q in points],
                    linestyle=style,color=color,label=f"{label} ({r['slo_count']}/{r['offered']} SLO)")
        ax.set_title(title)
        if not ax.lines:
            blank(ax)
            return
        ax.set(xlabel="Seconds since first arrival",ylabel="Unfinished user requests")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False,fontsize=8)
    fig,axs=plt.subplots(1,len(panels),figsize=(5.85*len(panels),4.6))
    for ax,(run,title) in zip(axs,panels,strict=True):
        plot_scope(ax,run,title,ratios)
    fig.suptitle("Three-GPU DFlash K15 under sustained offered load")
    export(fig,out,"fig07b_sustained_queues",
           "Complete queue scrapes from 30% to 95% of the matched arrival window. "
           "Counts include requests running or waiting. Parentheses give whole-run SLO results.")
    scale="dflash_4g_sustained_w6"
    if any(row["run"]==scale for row in rows):
        fig,axs=plt.subplots(1,2,figsize=(11.7,4.6),sharey=True)
        four={"agg":ratios["agg"],"2p_2dv":("2P/2DV",ARCH["P/DV"],"-"),
             "3p_1dv":("3P/1DV",ARCH["P/DV"],"--"),
             "2pd_2v":("2PD/2V",ARCH["PD/V"],"-")}
        plot_scope(axs[0],"dflash_ratio_sustained_w6","Three GPUs",ratios)
        plot_scope(axs[1],(scale,"dflash_4g_sustained_pd_v_w6"),"Four GPUs",four)
        fig.suptitle("Fixed sustained trace at two GPU budgets: DFlash K15, QPS 9.5")
        export(fig,out,"fig07d_fixed_trace_sustained",
               "The scheduled requests and arrivals match. Both panels use the same backlog scale. "
               "Parentheses give SLO-qualified requests out of all offered requests.")
    boundary=("dflash_3g_sustained_boundary_q8","dflash_4g_sustained_boundary_q8")
    if all(any(row["run"]==name for row in rows) for name in boundary):
        fig,axs=plt.subplots(1,2,figsize=(11.7,4.6),sharey=True)
        plot_scope(axs[0],boundary[0],"Three GPUs",
                   {"agg":ratios["agg"],"2p_1dv":ratios["2p_1dv"]})
        plot_scope(axs[1],boundary[1],"Four GPUs",
                   {"agg":ratios["agg"],"2p_2dv":("2P/2DV",ARCH["P/DV"],"--")})
        fig.suptitle("Sustained scale-boundary check: DFlash K15, offered QPS 8.0")
        export(fig,out,"fig07e_fixed_trace_q8",
               "Matched prompt and arrival trace on nested GPU sets 4–6 and 4–7. "
               "This is a development pressure point with two candidates per device budget.")


def repeated_sustained(rows,out):
    sd=["dflash_ratio_recovery_w6","dflash_recovery_repeat_s2","dflash_recovery_repeat_s3"]
    ar=["ar_ratio_recovery_w6","ar_recovery_repeat_s2","ar_recovery_repeat_s3"]
    by_arm={(r["run"],r["layout"]):r for r in rows if r["workload"]=="w6"}
    if not any((run,"2p_1dv") in by_arm for run in sd):
        return
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.6))
    for label,runs,layout,color,style in (
            ("DFlash 2P/1DV",sd,"2p_1dv",ARCH["P/DV"],"-"),
            ("DFlash Agg",sd,"agg",ARCH["Agg"],"-"),
            ("AR Agg",ar,"agg",ARCH["Agg"],"--")):
        observations=[(i+1,by_arm[run,layout]) for i,run in enumerate(runs) if (run,layout) in by_arm]
        if observations:
            for ax,metric,scale in zip(axs,("slo_attainment","goodput"),(100,1),strict=True):
                ax.plot([i for i,_ in observations],[scale*float(r[metric]) for _,r in observations],
                        marker="o",linestyle=style,color=color,label=label)
    axs[0].axhline(90,color="#51616F",linestyle=":",label="Operating threshold")
    axs[0].set(ylabel="SLO attainment (%)",ylim=(0,101))
    axs[1].set(ylabel="SLO goodput (answers/s)",ylim=(0,None))
    for ax in axs:
        ax.set(xticks=(1,2,3),xlabel="Independent server start")
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Three-GPU sustained natural LongBench at offered QPS 6.4")
    export(fig,out,"fig06b_repeated_sustained",
           "Each start uses 1,280 requests from the same prompt bank. "
           "Arrival seeds and server starts differ. This is not a new prompt cohort per start.")


def repeated_pdv_ratio(rows,out):
    names={f"dflash_pdv_ratio_target_s{i}":i for i in (1,2,3)}
    lookup={(r["workload"],names[r["run"]],r["layout"]):r for r in rows if r["run"] in names}
    if not lookup:
        return
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.6),sharey=True)
    for ax,(workload,title) in zip(axs,(("w4","1K/512 · offered QPS 5.4"),
                                       ("w6","Natural LongBench · offered QPS 5.6")),strict=True):
        for layout,label,color,style in (
                ("1pd_2v_replicas","1PD/2V",ARCH["PD/V"],":"),
                ("2pd_1v","2PD/1V",ARCH["PD/V"],"-"),
                ("2p_1dv","Native 2P/1DV",ARCH["P/DV"],"--")):
            cohort=[(i,lookup[workload,i,layout]) for i in (1,2,3) if (workload,i,layout) in lookup]
            if not cohort:
                continue
            ax.plot([i for i,_ in cohort],[float(r["goodput"]) for _,r in cohort],
                    marker="o",label=label,color=color,linestyle=style)
            if workload=="w6":
                for i,r in cohort:
                    ax.annotate(r["slo_count"]+"/128",(i,float(r["goodput"])),
                                xytext=(0,7),textcoords="offset points",ha="center",fontsize=8)
        ax.set(title=title,xticks=(1,2,3),xlabel="Independent server start",ylim=(0,None))
        ax.legend(frameon=False,fontsize=8,loc="lower right")
    axs[0].set_ylabel("SLO goodput (answers/s)")
    fig.suptitle("Three-GPU DFlash K15: PD/V worker-ratio reversal")
    export(fig,out,"fig06c_pdv_repeated_ratios",
           "N128 per start on GPUs 0–2. Labels give SLO passes, not completion counts. "
           "The 1PD/2V layout uses two private Draft copies on one GPU. The Native control leads on natural LongBench.")


def bottlenecks(rows,out):
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.5))
    identified=[r for r in rows if r["correctness_only"].lower()!="true" and
                r.get("observer_run",r["profile_offset"]).lower()!="true" and r["method"]!="ar"]
    for ax,key,xlabel in zip(
            axs,("native_waiting_slope_req_s","p_rpc_ms"),
            ("Native waiting-queue slope (stage requests/s)",
             "Prefill HTTP p95 (ms; includes queue and protocol)"),strict=True):
        valid=[r for r in identified if r.get(key) not in ("",None)]
        if not valid:
            blank(ax)
            continue
        for group,color in ARCH.items():
            data=[r for r in valid if r["family"]==group]
            if data:
                ax.scatter([float(x[key]) for x in data],[float(x["slo_attainment"]) for x in data],
                           label=group,color=color,s=17,alpha=.65)
        ax.set(xlabel=xlabel,ylabel="SLO attainment",ylim=(-.03,1.04))
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Online queue and prefill-path diagnostics")
    export(fig,out,"fig08_bottlenecks","Measured associations. Prefill HTTP time is not raw KV-transfer time. A queue slope does not identify a physical cause.")


def actor_host_bottlenecks(receipts,out):
    online=[r for r in receipts if r.get("final_actor_stats") and
            any(v in r["source"] for v in ("online","packed_n64","mapped_host_n64"))]
    if not online:
        return
    fig,axs=plt.subplots(1,2,figsize=(12.6,max(3.9,.5*len(online)+2)))
    labels=[Path(r["source"]).parents[1].name for r in online]
    stats=[r["final_actor_stats"] for r in online]
    used=np.zeros(len(stats))
    for name,label in (("host_marshal_s","Batch preparation"),
                       ("host_proposer_call_s","Proposer call"),
                       ("host_result_s","Result staging")):
        count=np.array([v[name] for v in stats])
        axs[0].barh(labels,count,left=used,label=label)
        used+=count
    axs[0].legend(frameon=False,fontsize=8)
    axs[0].set_xlabel("Cumulative actor host wall (s)")
    for j,(key,label) in enumerate((("peer_payload_bytes","Features"),
                                    ("cpu_payload_bytes","Host inputs"),
                                    ("result_payload_bytes","Token replies"))):
        axs[1].barh(np.arange(len(stats))+(j-1)*.25,[r[key]/1e9 for r in stats],
                    height=.22,label=label)
    axs[1].set(xscale="log",yticks=[],xlabel="Recorded payload (GB, log scale)")
    axs[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Shared Draft actor host work and payloads")
    export(fig,out,"fig08b_shared_actor","Each row includes warm-up and all cohorts in that server start. Host wall is not GPU time. Payload is not link bandwidth.")


def trace_plot(profiles,out):
    shown={}
    for profile in profiles:
        if profile["evidence"]=="QUALIFIED_PHYSICAL_PROFILE" and profile.get("actual_excerpt"):
            shown.setdefault(profile["method"],profile)
    fig,axes=plt.subplots(max(1,len(shown)),1,figsize=(10,2.9*max(1,len(shown))+1.25),squeeze=False)
    if not shown:
        blank(axes[0,0],"No qualified kernel timeline for this campaign")
    for ax,profile in zip(axes.flat,shown.values()):
        segs=profile["actual_excerpt"]["segments"]
        known=profile.get("physical_gpu_ids",{})
        uuids=sorted(set(known)|{seg["gpu"] for seg in segs},
                     key=lambda u:(known.get(u,99),u))
        for seg in segs:
            left,right=seg["start_ns"],seg["end_ns"]
            ax.broken_barh([(left/1e6,(right-left)/1e6)],(uuids.index(seg["gpu"])-.32,.64),
                           facecolors=STAGE.get(seg["stage"],"#AAB3BD"),linewidth=0)
        ax.set_yticks(range(len(uuids)),[f"GPU {known[u]} · {u[:14]}" if u in known else
                                        u for u in uuids])
        ax.set(xlabel="Time from trace excerpt start (ms)",ylabel="Physical GPU UUID")
        ax.set_title(f"Actual CUDA activity — {profile['method']} K{profile['k']} · {profile['layout']}")
        ax.legend(handles=[Line2D([0],[0],color=STAGE[s],lw=5,label=s) for s in ("P","D","V","MIX")],
                  loc="upper right",ncols=4,frameon=False,fontsize=8)
    export(fig,out,"fig09_physical_trace",
           "Excerpts from qualified captures. Gray denotes other or unclassified activity. "
           "The interactive view retains recorded request and range annotations.")


def trace_html(profiles,out):
    """Use native SVG tooltips without copying raw prompts or unqualified traces."""
    title="Qualified physical CUDA timelines"
    parts=["<!doctype html><html lang='en'><meta charset='utf-8'>",
           f"<title>{title}</title><h1>{title}</h1>",
           "<p>Physical GPU on each row. The horizontal axis is time in ms. "
           "Hover over a bar for its source range and recorded request IDs.</p>"]
    for p in profiles:
        sample=p.get("actual_excerpt")
        if p["evidence"]!="QUALIFIED_PHYSICAL_PROFILE" or not sample or not sample["segments"]:
            continue
        known=p.get("physical_gpu_ids",{})
        devices=sorted(set(known)|{s["gpu"] for s in sample["segments"]},
                       key=lambda u:(known.get(u,99),u))
        name=escape(f"{p['method']} K{p['k']} / {p['workload']} / {p['layout']} / Q{p['qps']}")
        width,height,origin=840,40+55*len(devices),130
        total=sample["duration_ns"]
        if total<=0:
            continue
        parts.append(f"<details open><summary>{name}</summary>")
        parts.append(f"<svg viewBox='0 0 {width} {height}' width='100%' role='img' "
                     f"aria-label='{name}'>")
        for i,uuid in enumerate(devices):
            gpu=p.get("physical_gpu_ids",{}).get(uuid,"?")
            parts.append(f"<text x='3' y='{27+55*i}' font-size='13'>GPU {gpu}</text>")
        for s in sample["segments"]:
            x=origin+(width-origin-14)*s["start_ns"]/total
            w=(width-origin-14)*(s["end_ns"]-s["start_ns"])/total
            y=12+55*devices.index(s["gpu"])
            color=STAGE.get(s["stage"],STAGE["OTHER"])
            caption=escape(f"{s['stage']} | {s['start_ns']/1e6:.4f}–{s['end_ns']/1e6:.4f} ms "
                           f"| range {s['range_id']} | {s['source']} | "
                           +", ".join(s["requests"]))
            parts.append(f"<rect x='{x}' y='{y}' width='{w}' height='29' fill='{color}'>"
                         f"<title>{caption}</title></rect>")
        for tick in range(5):
            x=origin+(width-origin-14)*tick/4
            y=height-13
            parts.append(f"<text x='{x}' y='{y}' font-size='11' text-anchor='middle'>"
                         f"{total*tick/4e6:.2f} ms</text>")
        parts.append("</svg></details>")
    if len(parts)==3:
        parts.append("<p>No qualified physical trace available.</p>")
    (out/"fig09_physical_trace.html").write_text("\n".join(parts)+"\n</html>\n")


def optimizer(out):
    fig,ax=plt.subplots(figsize=(11.7,3.1))
    labels=["Traffic and prompt\ncharacteristics","Measured stage\nservice demand",
            "Candidate\narchitecture","Role-specific\nworker ratio","Static\ndeployment"]
    for i,label in enumerate(labels):
        ax.text(i,0,label,ha="center",va="center",fontsize=11,
                bbox=dict(boxstyle="round,pad=.55",facecolor="#E9EFF6",edgecolor="#677482"))
        if i:
            ax.annotate("",xy=(i-.38,0),xytext=(i-.64,0),arrowprops={"arrowstyle":"->"})
    ax.set(xlim=(-.6,4.6),ylim=(-.55,.55),title="Proposed direction for placement and allocation")
    ax.axis("off")
    export(fig,out,"fig10_optimizer","Conceptual workflow. Phase IV measures the candidate regions; it does not evaluate a new optimizer.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("online","regions","profiles","replays","cases","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--runtime-telemetry",type=Path)
    parser.add_argument("--queue",type=Path)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    load=lambda path:json.loads(path.read_text())
    def table(path):
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    rows=table(a.online)
    profiles=load(a.profiles)
    schematic(a.out)
    demand(profiles,a.out)
    interference(load(a.replays),a.out)
    case_panels(load(a.cases),rows,a.out)
    regions=table(a.regions)
    region_scatter(regions,rows,a.out)
    budget_region_map(regions,a.out)
    ratio_and_budget(rows,a.out)
    repeated_sustained(rows,a.out)
    repeated_pdv_ratio(rows,a.out)
    if a.queue:
        sustained_queues(rows,table(a.queue),a.out)
    bottlenecks(rows,a.out)
    if a.runtime_telemetry:
        actor_host_bottlenecks(load(a.runtime_telemetry),a.out)
    trace_plot(profiles,a.out)
    trace_html(profiles,a.out)
    optimizer(a.out)


if __name__=="__main__":
    main()
