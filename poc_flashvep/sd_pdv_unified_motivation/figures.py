"""Render the advisor figures using only recorded rows and frozen placeholders."""

import argparse
import csv
from collections import defaultdict
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from ..sd_pdv_phase8.intervals import union


ARMS=("a","b","c")
COLORS=dict(a="#1766A6",b="#DE7C1B",c="#BC3038")
NAMES=dict(a="P/DV",b="PV/D · Embedding ON",c="PV/D · Embedding OFF")
ARM_LABELS=("P/DV","PV/D\nEmbed. ON","PV/D\nEmbed. OFF")
LABELS=dict(a="P/DV — KV Overhead",b="PV/D — DV Overhead (Embedding ON)",
            c="PV/D — DV Overhead (Embedding OFF)")
MARKER=dict(a="o",b="s",c="^")
PALETTE=("#2F76AA","#50A0C3","#E69140","#5EA384","#B34352","#A286BF","#AAB2BD","#D4AD65")
GPU_COLORS={"P":"#1766A6","KV":"#568DB8","D":"#419060","D_MIX":"#419060","D_INIT":"#419060",
            "D_FEATURE":"#70A387",
            "V":"#E78326","MIX":"#C99A57","PEER_COPY":"#D23038","EMBED_LOOKUP":"#8A1125",
            "BOUNDARY":"#BBC1CA","HOST_SPAN":"#697889","READINESS":"#909DB1"}
FIGS={
    "01_input_length_overhead":"Input length and expanded overhead",
    "02_output_length_overhead":"Output length and expanded overhead",
    "03_qps_overhead":"Offered load and expanded overhead",
    "04_acceptance_rate_overhead":"Acceptance and expanded overhead",
    "05_speculation_length_overhead":"Speculation length and expanded overhead",
    "06_round_count_overhead":"Speculative rounds and expanded overhead",
    "07_expanded_overhead_breakdown":"Expanded overhead by direction and by cost type",
    "08_communication_volume":"Communication volume by payload component",
    "09_communication_count":"Logical, transport, and physical counts",
    "10_six_factor_motivation_composite":"Six-factor overhead sweep",
    "11_architecture_comparison_composite":"Matched architecture comparison",
    "12_conceptual_communication_timeline":"Conceptual communication timeline",
    "13_measured_gpu_timeline":"Measured request timeline",
    "14_measured_round_zoom_in":"Measured round zoom",
    "15_qualified_phase8_comparators":"Historical Phase VIII comparators",
    "16_isolated_transport_cost":"Isolated transport service calibration",
    "17_legacy_residual_location":"Where the Phase VIII boundary was observed",
}
DIRS=("initial_kv","initial_p_to_d","v_to_d","d_to_v","additional_embedding","other_exclusive","unclassified")
DR_LABEL=("Initial Target/Draft KV","Initial P→D features","Repeated V→D","Repeated D→V",
          "Additional embedding","Other named work","Unclassified direction")
COST=("data_movement","packing","startup","host_coordination","synchronization",
      "receiver_readiness","remote_computation","unclassified")
CO_LABEL=("Data movement","Packing / staging","Startup","Host coordination","Synchronization",
          "Receiver readiness","Remote computation","Unclassified cost")
VOLS=("target_kv","draft_kv","kv_unsplit","initial_features","repeated_features",
      "proposals","embedding_requests","embedding_vectors","control")
VO_LABELS=("Target KV","Draft KV","KV (unsplit)","Initial features","Repeated features",
           "Proposals","Embedding requests","Embedding vectors","Measured control / padding")
VO_COLORS=("#1766A6","#71A6C9","#568DB8","#F1AE63","#D47420",
           "#69956F","#AA2E3C","#8A1125","#8C98A6")

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":13,
    "axes.labelsize":11,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#9BA7B4","axes.labelcolor":"#263242","xtick.color":"#334256","ytick.color":"#334256",
    "figure.facecolor":"white","savefig.facecolor":"white","pdf.fonttype":42,"axes.titleweight":"normal"})


def load(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def val(r,k):
    v=r.get(k)
    if v in (None,"","UNMEASURED"):
        return None
    return float(v)


def close(fig,out,name):
    for suffix in ("png","pdf"):
        fig.savefig(out/f"{name}.{suffix}",dpi=230,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#DCE3EA",alpha=.8,linewidth=.65)
    ax.tick_params(length=3)


def topline(fig,message,detail=None):
    fig.suptitle(message,y=.99,fontsize=16,weight="bold",color="#1D2C3F")
    if detail:
        fig.text(.5,.945,detail,ha="center",va="top",fontsize=9,color="#45566B")


def not_available(ax,txt):
    ax.text(.5,.53,txt,ha="center",va="center",transform=ax.transAxes,color="#607287",
            fontsize=9,bbox=dict(boxstyle="round,pad=.4",fc="#F6F8FB",ec="#DCE3EA"))


def points(ax, data, axis, title, xkey, xlab, *, method="dflash", ticks=None, compact=False):
    style(ax)
    ax.set_title(title,loc="left",pad=7)
    ax.set_xlabel(xlab)
    ax.set_ylabel("Expanded Overhead (ms/request)")
    selected=[r for r in data if r.get("axis")==axis and r.get("method")==method]
    if axis=="k":
        selected += [r for r in data if r.get("case")=="qps60" and r.get("method")==method]
    xsall=[]
    for arm in ARMS:
        rr=sorted([r for r in selected if r["arm"]==arm and val(r,xkey) is not None and
                   val(r,"expanded_ms") is not None],key=lambda r:float(r[xkey]))
        preceding=None
        for q in rr:
            x,y=val(q,xkey),val(q,"expanded_ms")
            xsall.append(x)
            u,l=val(q,"ci_high_ms"),val(q,"ci_low_ms")
            ok=q["status"]=="MEASURED_QUALIFIED"
            if preceding and ok and preceding[2] and (ticks is None or
                   list(ticks).index(x)-list(ticks).index(preceding[0])==1):
                ax.plot([preceding[0],x],[preceding[1],y],color=COLORS[arm],lw=1.4,alpha=.75,zorder=2)
            yerr=[[y-l],[u-y]] if u is not None and l is not None and l<=y<=u else None
            ax.errorbar(x,y,yerr=yerr,fmt=MARKER[arm],ms=5.4,mfc=COLORS[arm] if ok else "white",
                        mec=COLORS[arm],ecolor=COLORS[arm],capsize=2,alpha=.98,zorder=3)
            attain=val(q,"streaming_attainment")
            if axis=="qps" and attain is not None and attain<.9:
                ax.annotate("†",(x,y),xytext=(5,4),textcoords="offset points",
                            color=COLORS[arm],fontsize=9)
            preceding=(x,y,ok)
            if axis in ("acceptance","round") and arm=="a" and not compact:
                ax.annotate("n="+q["n"],(x,y),xytext=(1,7),textcoords="offset points",
                            color="#4A627A",fontsize=7,ha="center")
    if not xsall:
        not_available(ax,"No matched capture")
    if ticks is not None:
        if axis in ("input","output"):
            ax.set_xscale("log",base=2)
        ax.set_xticks(ticks,[f"{int(t)//1024}K" if t>=1024 else f"{t:g}" for t in ticks])
        if axis=="qps":
            ax.set_xlim(min(ticks)-.065,max(ticks)+.065)
        if axis in ("k","eagle_k"):
            ax.set_xlim(min(ticks)-.55,max(ticks)+.55)
    if axis=="acceptance":
        ax.set_xlim(0,100)
    ax.set_ylim(bottom=0)


def legend(fig, *, extra="", fontsize=8.5):
    handles=[Line2D([],[],marker=MARKER[k],color=COLORS[k],label=LABELS[k],lw=1.3) for k in ARMS]
    handles.append(Line2D([],[],marker="o",color="#52677C",mfc="white",lw=0,label="Diagnostic"))
    fig.legend(handles=handles,ncol=4,loc="lower center",frameon=False,bbox_to_anchor=(.5,.042),fontsize=fontsize)
    fig.text(.5,.022,extra or "Filled: qualified. Open: diagnostic. Missing points are not zero. Bars: document-bootstrap 95% CI.",
             ha="center",va="center",fontsize=8,color="#45566B")


CONFIG=(
    ("input","Input length","input_tokens","Input Length (tokens)",(1024,4096,8192,16384,32768)),
    ("output","Output length","output_tokens","Output Length (tokens)",(64,128,256,512,1024)),
    ("qps","Offered load","qps","Offered QPS (requests/s)",(.2,.6,.8)),
    ("acceptance","Acceptance rate","bin_center","Observed Acceptance Rate (%)",None),
    ("k","Speculation length","k","Speculation Length (K)",(7,15)),
    ("round","Speculative round count","bin_center","Observed Speculative Rounds per Request",None),
)


def factors(data,out):
    for i,cfg in enumerate(CONFIG,1):
        axis,title,xk,xlab,ticks=cfg
        name=list(FIGS)[i-1]
        if i==5:
            fig,axes=plt.subplots(1,2,figsize=(10.6,4.55))
            points(axes[0],data,axis,"DFlash",xk,xlab,ticks=ticks)
            points(axes[1],data,"eagle_k","EAGLE3 · OFF not implemented",xk,xlab,
                   method="eagle3",ticks=(3,5,7))
            fig.subplots_adjust(left=.08,right=.98,bottom=.25,top=.79,wspace=.31)
        else:
            fig,ax=plt.subplots(figsize=(8.2,4.75))
            points(ax,data,axis,"DFlash K15",xk,xlab,ticks=ticks)
            fig.subplots_adjust(left=.12,right=.96,bottom=.23,top=.79)
        note=("Common bins from matched Embedding ON requests; observational, not causal."
              if axis in ("acceptance","round") else
              "Same request and arrival sequence within each point. The QPS and K controls are fixed within each sweep.")
        topline(fig,FIGS[name],note)
        legend(fig,extra=("†: Streaming SLO attainment <90% in matched screen. Open: diagnostic. Bars: document-bootstrap 95% CI."
                          if axis=="qps" else ""))
        close(fig,out,name)
    fig,axes=plt.subplots(2,3,figsize=(15.2,8.3))
    for ax,cfg in zip(axes.flat,CONFIG,strict=True):
        axis,title,xk,xlab,ticks=cfg
        points(ax,data,axis,title,xk,xlab,ticks=ticks,compact=True)
    fig.subplots_adjust(left=.075,right=.98,bottom=.15,top=.875,wspace=.34,hspace=.48)
    topline(fig,FIGS["10_six_factor_motivation_composite"],
            "DFlash. Acceptance and rounds are common ON-arm bins, not controlled interventions.")
    legend(fig,extra="Open: diagnostic. †: matched-screen SLO attainment <90%. Missing points are not zero. Bars: document-bootstrap 95% CI.")
    close(fig,out,"10_six_factor_motivation_composite")


def index_primary(rows,metric=None):
    return {(r.get("arm"),r.get(metric) if metric else None):r
            for r in rows if r.get("case")=="primary"}


def stacked(ax,table,components,labels,colors,field,divisor=1,annotate=False):
    seen=set()
    for i,arm in enumerate(ARMS):
        bottom=0.
        data=False
        uncertain=False
        for key,label,col in zip(components,labels,colors[:len(components)],strict=True):
            row=table.get((arm,key)) or table.get((arm,None),{})
            raw=val(row,key if field is None else field)
            if raw is None:
                continue
            data=True
            if raw==0:
                continue
            y=raw/divisor
            uncertain=row.get("status")!="MEASURED_QUALIFIED"
            ax.bar(i,y,bottom=bottom,width=.61,color=col,edgecolor="white",linewidth=.6,
                   hatch="///" if uncertain else None,alpha=.85 if uncertain else 1,
                   label=label if key not in seen else "_nolegend_")
            seen.add(key)
            bottom+=y
        if not data:
            ax.text(i,.05,"Not measured",ha="center",transform=ax.get_xaxis_transform(),
                    color="#64778D",fontsize=8)
        elif annotate and bottom:
            common=next((table[arm,k] for k in components if (arm,k) in table),table.get((arm,None),{}))
            ci_keys=("ci_low_ms","ci_high_ms") if field=="mean_ms" else (
                ("payload_ci_low_bytes","payload_ci_high_bytes") if components==VOLS else
                ("logical_ci_low","logical_ci_high") if "initial_handoff" in components else (None,None))
            low,high=(val(common,k) for k in ci_keys)
            if low is not None and high is not None and low/divisor<=bottom<=high/divisor:
                ax.errorbar(i,bottom,yerr=[[bottom-low/divisor],[high/divisor-bottom]],color="#26364A",
                            capsize=2,linewidth=1,fmt="none",zorder=4)
            label_top=max(bottom,high/divisor) if high is not None else bottom
            ax.annotate(f"{bottom:.2f}",(i,label_top),xytext=(0,4),textcoords="offset points",
                        ha="center",fontsize=9,weight="bold",color="#26364A")
    ax.set_xticks(range(3),ARM_LABELS)
    ax.set_xlim(-.58,2.58)
    ax.margins(y=.16)
    style(ax)


def matched_header(data):
    sel=data["selection"]["selected"].get("primary")
    if not sel:
        return "No common request set"
    n=len(sel["ordinals"])
    ids=" / ".join(str(x) for x in sel["pair"])
    status=sel["status"].replace("_"," ").lower()
    return f"DFlash K15 · 1K/1024 · 1.25 req/s · n={n} matched · GPU {ids} · {status}"


def breakout(data,out):
    direct=index_primary(data["direction"],"component")
    cost=index_primary(data["cost"],"component")
    volume=index_primary(data["volume"])
    count=index_primary(data["counts"])
    header=matched_header(data)
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.35))
    stacked(axes[0],direct,DIRS,DR_LABEL,PALETTE,"mean_ms",annotate=True)
    stacked(axes[1],cost,COST,CO_LABEL,PALETTE,"mean_ms",annotate=True)
    for ax,title in zip(axes,("A  Direction","B  Cost type"),strict=True):
        ax.set_title(title,loc="left")
        ax.set_ylabel("Expanded Overhead (ms/request)")
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.23),ncol=2,fontsize=7.4,frameon=False)
    fig.text(.5,.017,"The panels partition the same time. Do not add them. Unknown causes remain unclassified.",
             ha="center",color="#45566B",fontsize=8)
    fig.subplots_adjust(left=.075,right=.975,bottom=.28,top=.82,wspace=.28)
    topline(fig,FIGS["07_expanded_overhead_breakdown"],header)
    close(fig,out,"07_expanded_overhead_breakdown")
    fig,ax=plt.subplots(figsize=(8,5.1))
    stacked(ax,volume,VOLS,VO_LABELS,VO_COLORS,None,divisor=1e6,annotate=True)
    ax.set_ylabel("Inter-GPU Communication Volume (MB/request)")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.20),ncol=3,fontsize=8,frameon=False)
    fig.text(.5,.024,"Measured fields or NIXL-reported payload. Link traffic and unobserved descriptors are not included.",
             ha="center",color="#45566B",fontsize=8)
    fig.subplots_adjust(left=.13,right=.96,bottom=.25,top=.81)
    topline(fig,FIGS["08_communication_volume"],header)
    close(fig,out,"08_communication_volume")
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.85))
    stacked(axes[0],count,("initial_handoff","p_to_d","v_to_d","d_to_v"),
        ("Initial handoff","Initial P→D","Repeated V→D","D→V proposal"),PALETTE[:4],None,annotate=True)
    stacked(axes[1],count,("nixl_read","peer_submits"),
        ("NIXL READ","CUDA peer-copy submissions"),("#1766A6","#C46C39"),None,annotate=True)
    stacked(axes[2],count,("physical_experienced",),("Endpoint-resolved device copies",),
        ("#B44351",),None,annotate=True)
    for ax,title in zip(axes,("A  Logical exchanges","B  Transport submissions","C  Physical copies"),strict=True):
        ax.set_title(title,loc="left")
        ax.set_ylabel("Count per Request")
        handles,_=ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper center",bbox_to_anchor=(.5,-.2),ncol=2,fontsize=7.5,frameon=False)
    fig.text(.5,.016,"Counts are per-request incidences. A batch-shared transfer can be experienced by multiple requests.",
             ha="center",color="#45566B",fontsize=8)
    fig.subplots_adjust(left=.065,right=.975,bottom=.25,top=.81,wspace=.28)
    topline(fig,FIGS["09_communication_count"],header)
    close(fig,out,"09_communication_count")
    fig,axes=plt.subplots(1,3,figsize=(13.1,4.8))
    stacked(axes[0],direct,DIRS,DR_LABEL,PALETTE,"mean_ms",annotate=True)
    stacked(axes[1],volume,VOLS,VO_LABELS,VO_COLORS,None,divisor=1e6,annotate=True)
    stacked(axes[2],count,("initial_handoff","p_to_d","v_to_d","d_to_v"),
        ("Initial handoff","Initial P→D","Repeated V→D","D→V proposal"),PALETTE[:4],None,annotate=True)
    for ax,title,label in zip(axes,("A  Expanded boundary","B  Payload volume","C  Logical frequency"),
                              ("Milliseconds per Request","MB per Request","Exchanges per Request"),strict=True):
        ax.set_title(title,loc="left")
        ax.set_ylabel(label)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,fontsize=7.1,frameon=False)
    fig.subplots_adjust(left=.07,right=.985,bottom=.29,top=.81,wspace=.30)
    topline(fig,FIGS["11_architecture_comparison_composite"],header)
    close(fig,out,"11_architecture_comparison_composite")


def concept(out):
    fig,axes=plt.subplots(3,1,figsize=(11.5,5.8))
    for ax,arm in zip(axes,ARMS,strict=True):
        ax.set_title(NAMES[arm],loc="left",pad=7)
        ax.set_xlim(0,14)
        ax.set_ylim(-.55,1.65)
        ax.set_yticks([1,0],["P" if arm=="a" else "PV","DV" if arm=="a" else "D"])
        ax.set_xticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y in (0,1):
            ax.hlines(y,.3,13.6,color="#E2E7ED",linewidth=12,zorder=0)
        def block(y,x,w,name,k):
            ax.barh(y,w,left=x,height=.5,color=GPU_COLORS[k],edgecolor="white")
            ax.text(x+w/2,y,name,ha="center",va="center",fontsize=8.4,color="white",weight="bold")
        def transfer(x1,y1,x2,y2,label,dark=False):
            color="#8A1125" if dark else "#C22936"
            ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="->",lw=2,color=color,
                                                         shrinkA=2,shrinkB=2))
            ax.text((x1+x2)/2,.54,label,ha="center",va="center",fontsize=7.3,color=color,
                    bbox=dict(fc="white",ec="none",pad=.6))
        block(1,.4,2.1,"Target Prefill","P")
        if arm=="a":
            block(1,2.6,1.4,"Draft KV only","KV")
            transfer(4.05,1.,5.95,0.,"Target + Draft KV")
            for x,s,k in ((6,"Draft","D"),(7.6,"Verify","V"),(9.2,"Draft","D"),(10.8,"Verify","V")):
                block(0,x,1.45,s,k)
        else:
            extra=" + bonus vector" if arm=="c" else ""
            transfer(2.55,1.,4.65,0.,"Initial features"+extra,arm=="c")
            block(0,4.7,1.25,"Draft","D")
            transfer(6,0,7.75,1,"Proposals")
            block(1,7.8,1.35,"Verify","V")
            transfer(9.2,1,11.5,0,"Features + control"+extra,arm=="c")
            block(0,11.55,1.38,"Draft","D")
        ax.text(13.25,.05,"…",color="#708296",fontsize=17)
    top=FIGS["12_conceptual_communication_timeline"]
    topline(fig,top,"Conceptual only · not proportional to time · DFlash OFF coalesces the bonus vector")
    fig.subplots_adjust(left=.07,right=.98,bottom=.035,top=.84,hspace=.54)
    close(fig,out,"12_conceptual_communication_timeline")


def physical_timeline(data,out,zoom=False):
    name="14_measured_round_zoom_in" if zoom else "13_measured_gpu_timeline"
    fig,axes=plt.subplots(3,1,figsize=(11.4,6.6),sharex=True)
    traces=data.get("timeline",{})
    panels=traces.get("arms",{})
    pair=traces.get("pair",())
    limits=[]
    for arm in ARMS:
        p=panels.get(arm)
        if p and zoom and p["zoom_ns"]:
            limits.append((p["zoom_ns"][-1]-p["zoom_ns"][0])/1e6)
        elif p and not zoom:
            limits.append(p["done_ns"]/1e6)
    xmax=max(limits or [1])*1.02
    for ax,arm in zip(axes,ARMS,strict=True):
        ax.set_title(NAMES[arm],loc="left")
        ax.set_ylim(-.54,2.55)
        gpus=list(pair)+[None]
        if len(pair)==2:
            ax.set_yticks([2,1,0],[f"GPU {pair[0]}",f"GPU {pair[1]}","Boundary / protocol"])
        else:
            ax.set_yticks([2,1,0],["GPU 0","GPU 1","Boundary / protocol"])
        ax.grid(axis="x",linewidth=.45,color="#DCE3EA")
        selected=panels.get(arm)
        if not selected or (zoom and not selected["zoom_ns"]):
            not_available(ax,"No linked physical round" if zoom else "Not measured")
            continue
        left,right=(selected["zoom_ns"][0],selected["zoom_ns"][-1]) if zoom else (0,selected["done_ns"])
        groups=defaultdict(list)
        for gpu,label,x,y in selected["events"]:
            if gpu not in gpus or y<=left or x>=right:
                continue
            groups[(2-gpus.index(gpu),label)].append((max(x,left),min(y,right)))
        for (y,label),intervals in sorted(groups.items(),key=lambda v:v[0][1]!="BOUNDARY"):
            segments=[[( (x-left)/1e6,y),((r-left)/1e6,y)] for x,r in union(intervals)]
            ax.add_collection(LineCollection(segments,linewidths=7 if label=="BOUNDARY" else 5.3,
                colors=GPU_COLORS[label],alpha=.85 if label=="BOUNDARY" else 1))
        if zoom:
            named=set()
            for label,size,count,a,b in selected.get("copy_annotations",()):
                if label in named or not (left<=a<b<=right):
                    continue
                text="PV→D" if label=="UM_VD_COPY" else "D→PV"
                suffix=" · coalesced embedding" if arm=="c" and text=="PV→D" else ""
                ax.annotate(f"{text}  {size:,} B · {(b-a)/1000:.1f} µs · {count} copy{suffix}",
                            ((a-left)/1e6,0),xytext=(.29 if text=="PV→D" else .67,.13),
                            textcoords="axes fraction",fontsize=7.1,color="#9F2634",zorder=7,
                            bbox=dict(fc="white",ec="none",pad=1.1),
                            arrowprops=dict(arrowstyle="-",color="#9F2634",lw=.65,
                                            connectionstyle="angle,angleA=0,angleB=90,rad=2"))
                named.add(label)
    axes[-1].set_xlim(0,xmax)
    axes[-1].set_xlabel("Time from Linked Round Start (ms)" if zoom else "Time from Scheduled Arrival (ms)")
    legend_items=[("P","Prefill"),("D","Draft"),("V","Verify"),("MIX","Mixed Target"),("BOUNDARY","Expanded boundary"),
                  ("HOST_SPAN","Recorded host span"),("EMBED_LOOKUP","Embedding computation")]
    if any(e[1]=="PEER_COPY" for arm in panels.values() for e in arm["events"]):
        legend_items.append(("PEER_COPY","Endpoint-resolved device copy"))
    fig.legend(handles=[Patch(color=GPU_COLORS[k],label=s) for k,s in legend_items],ncol=4,loc="lower center",
               bbox_to_anchor=(.5,.027),frameon=False,fontsize=8)
    note=("Clocks aligned per engine. Unresolved copy endpoints are not painted as transfers. "+
          ("Different observed cycles; common time unit." if zoom else f"Common ordinal: {traces.get('ordinal','not available')}."))
    topline(fig,FIGS[name],note)
    fig.subplots_adjust(left=.17,right=.98,bottom=.17,top=.84,hspace=.69)
    close(fig,out,name)


def historic(data,out):
    old=data["legacy"]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.55))
    for ax,key,caption in zip(axes,("historic_1k1024","historic_32k64"),
                             ("1K input / 1024 output","32K input / 64 output"),strict=True):
        h=old.get(key,{})
        m=h.get("metrics",{})
        v=[m.get("kv_extended_ms"),m.get("dv_extended_remote_boundary_ms")]
        if all(x is not None for x in v):
            ax.bar([0,1],v,width=.58,color=[COLORS["a"],"#7B66A2"])
            for i,y in enumerate(v):
                ax.annotate(f"{y:.1f}",(i,y),xytext=(0,6),textcoords="offset points",ha="center")
        ax.set_xticks([0,1],["Native P/DV","Phase VIII\nPV/D actor"])
        ax.set_title(f"{caption} · n={h.get('n',0)} · {h.get('qps','?')} req/s")
        ax.set_ylabel("Expanded Overhead (ms/request)")
        ax.margins(y=.18)
        style(ax)
    topline(fig,FIGS["15_qualified_phase8_comparators"],
            "Historical matched physical captures. The actor path is not the new packed Graph PV/D arm.")
    fig.subplots_adjust(left=.09,right=.98,bottom=.18,top=.77,wspace=.30)
    close(fig,out,"15_qualified_phase8_comparators")


def calibration(rows,out,pair_hint=None):
    fig,ax=plt.subplots(figsize=(9.2,4.9))
    pairs=sorted({r.get("calibration_gpus","") for r in rows})
    pair=pair_hint if pair_hint in pairs else (pairs[-1] if pairs else "")
    for j,(transport,layout,caption) in enumerate((
        ("torch.copy_ CUDA peer",None,"CUDA peer copy · Target to Draft"),
        ("NIXL READ UCX","contiguous","NIXL READ · contiguous"),
        ("NIXL READ UCX","64KiB_strided","NIXL READ · 64 KiB strided descriptors"))):
        vals=sorted([(val(r,"payload_bytes"),val(r,"device_us_per_copy_median")) for r in rows
                    if r.get("calibration_gpus","")==pair and r.get("transport")==transport and
                                                        ((r.get("layout")==layout) if layout else
                                                        r.get("direction")=="V_TO_D")])
        if vals:
            ax.plot(*zip(*vals,strict=True),marker=("o","s","^")[j],lw=1.4,ms=4,alpha=.86,label=caption)
    ax.set(xscale="log",yscale="log",xlabel="Payload per Transport Operation (bytes)",
           ylabel="Median Transport Service (µs)")
    style(ax)
    ax.legend(frameon=False,loc="upper left")
    topline(fig,FIGS["16_isolated_transport_cost"],"Isolated measurements, not production DMA or exposed latency"
            +(f" · GPU {pair}" if pair else ""))
    fig.subplots_adjust(left=.12,right=.97,bottom=.14,top=.8)
    close(fig,out,"16_isolated_transport_cost")


def residual_located(rows,out):
    groups=defaultdict(list)
    for r in rows:
        if r["status"]=="HISTORICAL_MEASURED_OVERLAP_NOT_CAUSAL":
            groups[r["run"]].append(r)
    if not groups:
        return
    fig,ax=plt.subplots(figsize=(9,4.95))
    keys=("actor_queued_overlap_ms","receiver_input_staging_window_overlap_ms",
          "actor_materialization_window_overlap_ms","observed_sender_wait_span_overlap_ms","unresolved_overlap_ms")
    names=("Actor queue window","Drafter input staging window","Output materialization window",
           "Observed sender wait window","Not located in named windows")
    stack_colors=("#6682A9","#579D8B","#A58ABD","#CA8D58","#ADB5BF")
    for i,(run,subset) in enumerate(groups.items()):
        left=0.
        for key,label,col in zip(keys,names,stack_colors,strict=True):
            y=float(np.mean([float(r[key]) for r in subset]))
            ax.barh(i,y,left=left,height=.46,color=col,label=label if i==0 else "_nolegend_",
                    edgecolor="white")
            if y>32:
                ax.text(left+y/2,i,f"{y:.1f}",ha="center",va="center",fontsize=9,color="#192F3C")
            left+=y
    ax.set_yticks(range(len(groups)),
        [f"{int(v[0]['input_tokens'])//1024}K / {v[0]['output_tokens']}\n(n={len(v)})"
         for v in groups.values()])
    ax.invert_yaxis()
    ax.set_xlabel("Overlap with Previously Unclassified Boundary (ms/request)")
    ax.legend(loc="upper center",ncol=2,bbox_to_anchor=(.5,-.28),fontsize=8,frameon=False)
    topline(fig,FIGS["17_legacy_residual_location"],
            "Observed overlaps in the historical actor path — timing locations, not attributed causes")
    fig.subplots_adjust(left=.13,right=.97,bottom=.33,top=.8)
    close(fig,out,"17_legacy_residual_location")


def index(out):
    tags=["<!doctype html><html lang='en'><meta charset='utf-8'><title>SD-PDV communication motivation</title>",
          "<style>body{margin:2rem auto;max-width:1260px;padding:0 1rem;font:16px system-ui;color:#26364a}"
          "main{display:grid;grid-template-columns:repeat(auto-fit,minmax(345px,1fr));gap:1rem}"
          "section{border:1px solid #dce3ea;border-radius:10px;padding:1rem}img{width:100%;height:auto}"
          "a{color:#1766a6}h2{font-size:1rem}</style>",
          "<h1>SD-PDV communication motivation</h1><p>Filled / solid marks denote qualified samples. "
          "Open / hatched marks denote diagnostics. Blank marks are not zero.</p><main>"]
    for key,title in FIGS.items():
        if (out/f"{key}.png").is_file():
            tags.append(f'<section><h2>{escape(title)}</h2><a href="{key}.pdf">PDF</a> · '
                        f'<a href="{key}.png">PNG</a><img src="{key}.png" loading="lazy" alt="{escape(title)}"></section>')
    tags.append("</main></html>")
    (out/"index.html").write_text("\n".join(tags))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables",type=Path)
    p.add_argument("--out",type=Path)
    x=p.parse_args()
    t=x.tables
    out=x.out or t/"figures"
    out.mkdir(parents=True)
    data={k:load(t/f"{v}.csv") for k,v in dict(sweep="six_factor_sweep",direction="direction_breakdown",
          cost="cost_type_breakdown",volume="communication_volume",counts="communication_count",
          micro="communication_microbenchmark").items()}
    data.update(selection=json.loads((t/"selection.json").read_text()),
                legacy=json.loads((t/"legacy_reference.json").read_text()))
    trace=t/"raw_traces"/"measured_timeline.json"
    if trace.is_file():
        data["timeline"]=json.loads(trace.read_text())
    factors(data["sweep"],out)
    breakout(data,out)
    concept(out)
    if trace.is_file():
        physical_timeline(data,out)
        physical_timeline(data,out,zoom=True)
    historic(data,out)
    pair_hint=",".join(map(str,data["selection"]["selected"].get("primary",{}).get("pair",())))
    calibration(data["micro"],out,pair_hint)
    loc=t/"legacy_residual_location.csv"
    if loc.is_file():
        residual_located(load(loc),out)
    index(out)


if __name__=="__main__":
    main()
