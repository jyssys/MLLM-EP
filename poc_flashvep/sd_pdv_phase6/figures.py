"""Render Phase VI figures from matched observations and clearly labeled controls."""

import argparse
from collections import defaultdict
import csv
from html import escape
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np

from ..pd_prefill_acceleration_composability import benchmark as bench
from .account import MS, read


ROLE={"P":"#6489D0","D":"#299C83","V":"#D99A3B","Wait":"#BD4F51","Idle":"#C4C6CA"}
ARCH={"Agg":"#666D78","P/DV":ROLE["P"],"PV/D":ROLE["D"],"PD/V":ROLE["V"]}
NAME={"agg":"Agg DP","agg_tp2":"Agg TP2 × DP","pd":"P/DV","pv_shared_ref":"PV/D",
      "pd_v":"PD/V","2pv_1d":"2PV / 1D","3pv_1d":"3PV / 1D","4pv_1d":"4PV / 1D",
      "pd_tp2":"P TP2 / DV TP2","pd_p_tp2":"P TP2 / DV TP1","pd_dv_tp2":"P TP1 / DV TP2"}
METHOD={"ar":"AR","dflash":"DFlash","eagle3":"EAGLE3"}
FONT=dict(fontsize=10)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelsize":10,"axes.titlesize":11,"figure.dpi":130,
                     "pdf.fonttype":42,"font.family":"DejaVu Sans"})


def label(value,method=None):
    name=NAME.get(value,value.replace("_"," / ").upper())
    return name.replace("DV","D") if method=="ar" else name


def save(fig, root, name, caption):
    with (root/(name+".caption.txt")).open("x") as f:
        f.write(caption+"\n")
    for suffix in (".png",".pdf"):
        fig.savefig(root/(name+suffix),dpi=220,bbox_inches="tight")
    plt.close(fig)


def missing(root,name,title,reason):
    fig,ax=plt.subplots(figsize=(7,1.85))
    ax.axis("off")
    ax.text(.5,.80,title,ha="center",fontsize=13,weight="medium")
    ax.text(.5,.42,reason,ha="center",va="center",wrap=True,**FONT)
    save(fig,root,name,reason)


def boundaries(root):
    fig,axes=plt.subplots(1,4,figsize=(12,3.25),sharey=True,layout="constrained")
    for ax,((arch,replicas),assign) in zip(axes,[
        (("Agg","Two independent replicas"),[("P","D","V"),("P","D","V")]),
        (("P/DV","Initial Target KV handoff"),[("P",),("D","V")]),
        (("PV/D","Remote D/V per round"),[("P","V"),("D",)]),
        (("PD/V","Both boundaries"),[("P","D"),("V",)])],strict=True):
        ax.axis("off")
        ax.set(xlim=(0,1),ylim=(0,1),title=arch)
        pos={}
        for index,stages in enumerate(assign):
            y=.73-.36*index
            ax.text(.03,y-.12,f"Worker group {index+1}",color="#32394A",fontsize=9)
            for i,role in enumerate(stages):
                x=.21+i*.29
                ax.text(x,y,role,ha="center",va="center",color="white",weight="bold",
                        bbox=dict(boxstyle="round,pad=.45",facecolor=ROLE[role],edgecolor="none"))
                pos[role]=x,y
        if arch in {"P/DV","PD/V"}:
            q,r=pos["P"],pos["V"]
            ax.add_patch(FancyArrowPatch(q,r,arrowstyle="-|>",mutation_scale=12,
                                        color=ROLE["P"],shrinkA=17,shrinkB=17))
        if arch in {"PV/D","PD/V"}:
            ax.add_patch(FancyArrowPatch(pos["D"],pos["V"],arrowstyle="<|-|>",mutation_scale=10,
                                         color=ROLE["Wait"],shrinkA=17,shrinkB=17,
                                         connectionstyle="arc3,rad=-.34"))
        ax.text(.5,.10,replicas,ha="center",va="top",fontsize=9,wrap=True)
    fig.suptitle("Model-centric vs. Phase-centric Disaggregation",fontsize=14,weight="medium")
    save(fig,root,"01_disaggregation_boundaries",
         "Conceptual illustration. Blue arrows represent the initial Target KV handoff. Red arrows represent recurrent remote Draft/Verify control and feature exchange. Logical groups are not a claim about all initialization kernels.")


def breakdown_groups():
    return [
        ("Client / routing", "#788EA8",lambda k:k in {"client_dispatch","http_admission",
                   "route_generation","kv_descriptor_delivery","first_token_delivery","last_token_delivery","finish_delivery"}),
        ("Queue / admission",ROLE["Wait"],lambda k:k in {"initial_ready_to_dispatch","after_kv_ready_wait","draft_actor_queue"}),
        ("Initial KV dependency","#7DA6C4",lambda k:k=="initial_kv_dependency"),
        ("Initial Draft prep.","#59A394",lambda k:k.startswith("initial_") or k in {"draft_init_kernel","local_draft_init_submit_host"}),
        ("Target kernel / host submit",ROLE["P"],lambda k:k.startswith(("prefill_","verify_","ar_kernel","target_mixed"))),
        ("Proposal return to verify submit","#9B6C79",lambda k:k=="proposal_return_to_verify_submit"),
        ("Draft kernel / host path",ROLE["D"],lambda k:k.startswith(("draft_execute","draft_kernel","draft_submit","draft_rollback","draft_mixed","draft_feature","context_"))),
        ("Remote host messages","#8C6CB2",lambda k:k in {"v_to_d_control_protocol","d_to_v_reply_protocol"}),
        ("Target packing / device wait",ROLE["V"],lambda k:k.startswith(("target_pack_","target_control_","target_blocking_"))),
        ("Actor staging / reply","#BD8C6F",lambda k:k.startswith(("actor_","target_reply_"))),
        ("Sampling / commit path","#B49B66",lambda k:k.startswith("sampl")),
    ]


def means(parts):
    acc=defaultdict(int)
    for p in parts:
        for k,v in p.items():
            acc[k]+=v
    return {k:v/len(parts)/MS for k,v in acc.items()} if parts else {}


def group_components(values):
    keys=dict(values)
    result=[]
    for display,color,contains in breakdown_groups():
        selected=[k for k in keys if contains(k)]
        result.append((display,color,sum(keys.pop(k) for k in selected)))
    result.append(("Residual / overlap",ROLE["Idle"],sum(keys.values())))
    return result


def stacked(ax, rows, xlabel):
    for i,(name,values) in enumerate(rows):
        left=0
        for display,color,val in group_components(values):
            if val:
                ax.barh(i,val,left=left,color=color,height=.55,label=display if i==0 else None)
            left+=val
    ax.set_yticks(range(len(rows)),[r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x",alpha=.18,linewidth=.65)


def legend(fig):
    keys=[Patch(fc=c,label=t) for t,c,_ in breakdown_groups()]
    keys+=[Patch(fc=ROLE["Idle"],label="Residual / overlap")]
    fig.legend(handles=keys,loc="outside lower center",ncols=4,frameon=False,fontsize=8)


def full_parts(root, selected, rounds):
    if not selected:
        for n,title in (("02_initial_and_ttft","Initial Processing and TTFT Breakdown"),
                        ("03_request_breakdown","Request Accounting"),
                        ("04_round_breakdown","Speculative Round Accounting")):
            missing(root,n,title,"No matched request-accounting input was selected.")
        return
    def title(q):
        g=q["gate"]
        state="Qualified host" if g["valid_request_accounting"] else "Diagnostic"
        return f"{label(q['layout'])} · {g['stream_matched']}/{g['offered']}\n{state}"
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout="constrained")
    stacked(axes[0],[(title(q),means([r["ttft"] for r in q["rows"] if r["matched"]]))
                     for q in selected],"Mean scheduled arrival to first token (ms)")
    xs=[]
    for q in selected:
        values=[r for r in q["rows"] if r["matched"]]
        for key,name in (("kv_need_ns","External KV request"),("kv_ready_ns","KV ready"),
                         ("engine_first_commit_ns","First Engine commit"),("first_visible_ns","First visible token")):
            v=[(r[key]-r["arrival_ns"])/MS for r in values if r.get(key) is not None]
            if v:
                xs.append((title(q),name,median(v)))
    marker={"External KV request":"s","KV ready":"D","First Engine commit":"^","First visible token":"o"}
    for group in dict.fromkeys(g for g,_,_ in xs):
        for g,k,a in xs:
            if group==g:
                axes[1].scatter(a,g,marker=marker[k],s=36,label=k)
    handles,labels=axes[1].get_legend_handles_labels()
    axes[1].legend(dict(zip(labels,handles)).values(),dict(zip(labels,handles)).keys(),frameon=False,fontsize=7)
    axes[1].set_xlabel("Median time from scheduled arrival (ms)")
    axes[1].set_title("Observed milestones, not additive intervals")
    legend(fig)
    fig.suptitle("Initial Processing and TTFT Breakdown")
    save(fig,root,"02_initial_and_ttft",
         "Each bar is a mean of matched request partitions, including residual. Milestones are separate medians. A host submission span is not GPU service. The accompanying source table specifies the observer gates.")
    fig,ax=plt.subplots(figsize=(9,3.8),layout="constrained")
    stacked(ax,[(title(q),means([r["e2e"] for r in q["rows"] if r["matched"]])) for q in selected],
            "Mean scheduled arrival to completion (ms)")
    legend(fig)
    fig.suptitle("Full Request Critical-path Accounting")
    save(fig,root,"03_request_breakdown",
         "Disjoint observed host intervals plus residual. Mean bars close to mean client latency by construction. The plot is not a complete causal decomposition. See the qualification and residual table.")
    if not rounds:
        missing(root,"04_round_breakdown","Speculative Round Accounting","No eligible commit-to-commit observation input.")
        return
    fig,ax=plt.subplots(figsize=(9,3.8),layout="constrained")
    stacked(ax,[(k,means([r["components_ns"] for r in v if r["candidate_tokens"]>0]))
                for k,v in rounds if v],"Mean interval between Engine token commits (ms)")
    legend(fig)
    fig.suptitle("Observed Speculative Round Intervals")
    save(fig,root,"04_round_breakdown",
         "A round here is an Engine commit boundary with scheduled proposals. Components partition the observed interval and can include multi-request batch service. A host span enclosing work is not the raw device transfer or kernel duration.")


def short(row):
    return f"{METHOD.get(row['method'],row['method'])} K{row['k']} · {row['workload']}"


def communication(root,pairs,primary_cases=(),share_cases=()):
    if not pairs:
        missing(root,"05_communication_crossover","Communication Cost Crossover","No matched communication measurement.")
        missing(root,"06_communication_share","Contribution to User-visible Latency","No matched communication measurement.")
        return
    fig,axes=plt.subplots(1,2,figsize=(11,4.05),layout="constrained")
    for ax,mode in zip(axes,("output","input"),strict=True):
        selected=[p for p in pairs if (not primary_cases or p.get("case") in primary_cases)
                  and p["workload"].startswith("i") and p["paired"] and
                  (p["workload"].startswith("i1k_") if mode=="output" else p["workload"].endswith("_o64"))]
        ticks=set()
        for (m,k,q,devices),group in groups(selected,lambda p:(
                p["method"],p["k"],p["qps"],tuple(p["gpus"]))).items():
            for key,color in (("kv_ms",ROLE["P"]),("protocol_ms",ROLE["D"])):
                def x(row):
                    return row["pv_output"]["p50"] if mode=="output" else int(row["workload"].split("k")[0][1:])*1024
                group=sorted(group,key=x)
                ticks.update(x(r) for r in group)
                qual=[g for g in group if g["observation"]=="QUALIFIED_PAIRED_HOST"]
                ax.plot([x(g) for g in qual],[g[key]["p50"] for g in qual],color=color,marker="o",
                        linewidth=1 if m=="dflash" else .8,alpha=.88,linestyle="-" if k==15 else ":",
                        label=f"{METHOD.get(m,m)} K{k} · {q:g} req/s · {'KV' if key=='kv_ms' else 'D/V'}")
                diag=[g for g in group if g["observation"]!="QUALIFIED_PAIRED_HOST"]
                ax.scatter([x(g) for g in diag],[g[key]["p50"] for g in diag],
                           edgecolors=color,facecolors="none",marker="o",s=31)
        if not selected:
            ax.text(.5,.5,"No length-controlled measurement",transform=ax.transAxes,ha="center")
        else:
            ax.set_xscale("log",base=2)
            xlabels=sorted(ticks)
            ax.set_xticks(xlabels,[f"{int(x):,}" if mode=="output" else f"{int(x)//1024}K"
                                   for x in xlabels])
        ax.set_xlabel("Actual output tokens" if mode=="output" else "Actual input tokens")
        ax.set_title("Fixed 1K input" if mode=="output" else "Fixed 64-token output")
        ax.set_ylabel("Per-request exposed median (ms)")
        ax.grid(alpha=.2,linewidth=.7)
    h,l=axes[0].get_legend_handles_labels()
    if h:
        h.append(Line2D([],[],marker="o",color="#444",markerfacecolor="none",linestyle="none"))
        l.append("Diagnostic only")
        fig.legend(h,l,loc="outside lower center",frameon=False,ncols=3,fontsize=8)
    fig.suptitle("Initial KV Handoff vs. Repeated D/V Host Messages")
    save(fig,root,"05_communication_crossover",
         "Filled marks indicate qualified paired host accounting. Open marks are diagnostic. Each point uses matched requests. Lines connect measured points and do not estimate missing cells. The D/V boundary excludes actor computation, feature staging, and ambiguous stream synchronization.")
    picked=[q for q in pairs if q["paired"] and q["generation_protocol_fraction"]["p50"] is not None
            and (not share_cases or q.get("case") in share_cases)]
    picked.sort(key=lambda q:(q["observation"]!="QUALIFIED_PAIRED_HOST",q["method"],q["k"],q["workload"]))
    picked=picked[:15]
    fig,ax=plt.subplots(figsize=(9.5,max(3.,.36*len(picked)+1.4)),layout="constrained")
    for j,q in enumerate(picked):
        hatch="//" if q["observation"]!="QUALIFIED_PAIRED_HOST" else None
        for i,(k,color) in enumerate((("generation_protocol_fraction",ROLE["D"]),("e2e_protocol_fraction",ROLE["P"]))):
            v=q[k]
            ax.barh(j+(i-.5)*.28,100*v["p50"],height=.24,color=color,alpha=.8,hatch=hatch)
            ax.plot([100*v["p50"],100*v["p95"]],[j+(i-.5)*.28]*2,"-",color="#303745",lw=.8)
    ax.set_yticks(range(len(picked)),[f"{short(q)} · {q['qps']:g} req/s" for q in picked])
    ax.set_xlabel("Share of observed latency (%)")
    ax.invert_yaxis()
    ax.legend(handles=[Patch(fc=ROLE["D"],label="Generation"),Patch(fc=ROLE["P"],label="E2E"),
                       Patch(fc="white",ec="#757575",hatch="//",label="Diagnostic")],frameon=False)
    fig.suptitle("Cumulative Remote Host Message Contribution")
    save(fig,root,"06_communication_share",
         "Bars show request-level median shares. Thin lines end at p95. Only strict remote host-message intervals are counted; no unclassified synchronization is added to them.")


def groups(rows,key):
    result=defaultdict(list)
    for r in rows:
        result[key(r)].append(r)
    return result


def source_lines(case):
    return sorted(case.get("device_ids",{}),key=case.get("device_ids",{}).get)


def physical(root,records):
    active=[p for p in records if p.get("joint")]
    if not active:
        missing(root,"07_physical_activity","Physical Device Activity","No Shared Draft CUPTI capture.")
        return
    active=sorted(active,key=lambda p:(len(p["device_ids"]),p["method"],p["qps"]))[:12]
    record=next((p for p in active if p["evidence"]=="QUALIFIED_PHYSICAL_PROFILE"),active[0])
    fig,(ax,tl)=plt.subplots(2,1,figsize=(10,max(6.65,4+.33*len(active))),layout="constrained")
    keys=[("target_active_draft_idle_ns",ROLE["P"],"Target active, Draft idle"),
          ("draft_active_target_idle_ns",ROLE["D"],"Draft active, Target idle"),
          ("both_active_ns",ROLE["V"],"Both active"),("both_idle_ns",ROLE["Idle"],"Both idle")]
    for i,p in enumerate(active):
        left=0
        for key,color,_ in keys:
            val=100*p["joint"][key]/p["window_ns"]
            ax.barh(i,val,left=left,height=.55,color=color,
                    hatch="//" if p["evidence"]!="QUALIFIED_PHYSICAL_PROFILE" else None)
            left+=val
        ready=p["joint"].get("target_active_draft_idle_with_enqueued_work_ns")
        if ready is not None:
            ax.barh(i,100*ready/p["window_ns"],height=.16,color=ROLE["Wait"])
    ax.set_yticks(range(len(active)),[
        f"{len(p['device_ids'])} GPU · {METHOD.get(p['method'],p['method'])} K{p['k']} · {p['qps']:g} req/s"
        for p in active])
    ax.set(xlim=(0,100),xlabel="Share of common capture window (%)")
    ax.invert_yaxis()
    fig.legend(handles=[Patch(fc=c,label=l) for _,c,l in keys]+[
        Patch(fc=ROLE["Wait"],label="Observed enqueued work"),
        Patch(fc="white",ec="#777",hatch="//",label="Diagnostic")],loc="outside upper center",
        bbox_to_anchor=(.5,.93),ncols=3,frameon=False,fontsize=8)
    gpus=source_lines(record)
    for s in record["actual_excerpt"]:
        color=ROLE.get(s["stage"],"#9C9EAB")
        tl.broken_barh([(s["start_ns"]/MS,(s["end_ns"]-s["start_ns"])/MS)],
                        (gpus.index(s["gpu"])-.3,.6),facecolors=color,linewidth=0)
    tl.set_yticks(range(len(gpus)),[f"GPU {record['device_ids'][g]}" for g in gpus])
    tl.set_xlabel("Time from excerpt start (ms)")
    tl.set_title("Actual kernel activity excerpt · "+label(record["layout"])+" · "+record["evidence"].replace("_"," ").title())
    tl.invert_yaxis()
    fig.legend(handles=[Patch(fc=ROLE[k],label=v) for k,v in (("P","Prefill"),("D","Draft"),("V","Verify"))]+[
        Patch(fc="#9C9EAB",label="Mixed / other")],loc="outside lower center",ncols=4,frameon=False,fontsize=8)
    fig.suptitle("Physical GPU Activity and Observed Draft Queue")
    save(fig,root,"07_physical_activity",
         "Target active means at least one Target GPU recorded a kernel. The red subset is Draft-kernel idle time with a message observed in the actor queue. Time without an observed queue is not proof of dependency idle. The excerpt shows physical kernels, not host RPC spans.")
    html_timeline(root,record)


def service_demand(root,records):
    selected=sorted((p for p in records if "physicalk_" in p["source"] and
                     p.get("window_committed_tokens",0)>0),key=lambda p:(p["method"],p["k"]))
    if not selected:
        return
    color=[ROLE["P"],ROLE["D"],ROLE["V"],ROLE["Idle"]]
    fig,ax=plt.subplots(figsize=(8.4,3.5),layout="constrained")
    for i,p in enumerate(selected):
        n=p["window_committed_tokens"]
        spent=[sum(d["stage_ns"].get(key,0) for d in p["devices"].values()) for key in ("P","D","V")]
        spent.append(sum(d["kernel_active_ns"] for d in p["devices"].values())-sum(spent))
        left=0
        for value,fc in zip(spent,color,strict=True):
            size=value/n/MS
            ax.barh(i,size,left=left,height=.53,color=fc,
                    hatch="//" if p["evidence"]!="QUALIFIED_PHYSICAL_PROFILE" else None)
            left+=size
    ax.set_yticks(range(len(selected)),[f"{METHOD[r['method']]} K{r['k']} · {r['window_ns']/1e9:.1f}s capture"
                                      for r in selected])
    ax.invert_yaxis()
    ax.set_xlabel("Physical GPU-ms per emitted committed token in the capture")
    ax.legend(handles=[Patch(fc=c,label=k) for c,k in zip(color,("P","D","V","Mixed / other"),strict=True)]+[
        Patch(fc="white",ec="#777",hatch="//",label="Diagnostic")],frameon=False,ncols=5,fontsize=8)
    fig.suptitle("Stage Service Demand under a Controlled K Sweep")
    save(fig,root,"13_k_physical_service_demand",
         "Matched shape, offered load, physical GPU group and Native P/DV. The denominator is committed tokens emitted during the common capture, not future output. Mixed and unclassified GPU time remains separate. Hatched bars did not pass the observer gate.")


def html_timeline(root,record):
    gpus=source_lines(record)
    blocks=record["actual_excerpt"]
    if not blocks:
        return
    maximum=max(s["end_ns"] for s in blocks)/MS
    with (root/"07_physical_gpu_timeline.html").open("x") as f:
        f.write('<!doctype html><html lang="en"><meta charset="utf-8"><title>Physical GPU kernel timeline</title>')
        f.write('<body style="font: 14px system-ui"><h1>Physical GPU kernel timeline</h1>')
        f.write(f'<p>{escape(record["evidence"])} · {escape(label(record["layout"]))}. Hover to see the recorded range and request IDs.</p>')
        f.write(f'<svg aria-label="Physical GPU kernel timeline" width="100%" viewBox="0 0 1000 {75+40*len(gpus)}">')
        for i,uuid in enumerate(gpus):
            f.write(f'<text x="10" y="{45+40*i}">GPU {record["device_ids"][uuid]}</text>')
        for s in blocks:
            start,end=s["start_ns"]/MS,s["end_ns"]/MS
            y=29+40*gpus.index(s["gpu"])
            detail=f'{s["stage"]} · {start:.5f}–{end:.5f} ms · range {s["range_id"]} · '+", ".join(s["requests"])
            f.write(f'<rect x="{87+890*start/maximum:.4f}" y="{y}" width="{890*(end-start)/maximum:.4f}" height="23" fill="{ROLE.get(s["stage"],"#9C9EAB")}"><title>{escape(detail)}</title></rect>')
        f.write(f'<text x="90" y="{65+40*len(gpus)}">0 ms</text><text x="915" y="{65+40*len(gpus)}">{maximum:.2f} ms</text></svg></body></html>')


def replay(root,replays,profiles):
    points=[]
    for data in replays:
        pair="+".join(role for role in ("P","D","V") if role in data["summary"])
        for role,stats in data["summary"].items():
            if "p95_ratio" in stats:
                points.append((METHOD.get(data["method"],data["method"]),pair,role,stats["p95_ratio"],stats["clean_drift"],
                               min(stats["n"][key] for key in ("co",role+"0",role+"1")),
                               stats.get("exact_replay")))
    if not points:
        missing(root,"08_interference","Cross-stage Interference","No controlled replay with comparable standalone intervals.")
        return
    qualified=[p for p in profiles if p["evidence"]=="QUALIFIED_PHYSICAL_PROFILE"
               and any(d.get("pv_mixed_batch_ranges",0) for d in p["devices"].values())]
    fig,axes=plt.subplots(1,2 if qualified else 1,
                         figsize=(11.8 if qualified else 9,max(3.3,len(points)*.29+1.6)),
                         squeeze=False,layout="constrained")
    ax=axes[0,0]
    for i,(method,pair,role,val,drift,n,exact) in enumerate(points):
        passed=bool(n>=32 and drift<=.05 and exact)
        ax.scatter(val,i,color=ROLE.get(role,"#777"),marker="o" if passed else "x",s=50)
    ax.axvline(1,color="#2A3038",ls="--",lw=1)
    ax.set_yticks(range(len(points)),[f"{m} · {p} · {r} (n ≥ {n})" for m,p,r,_,_,n,_ in points])
    ax.set_xlabel("Coexistence / standalone CUDA-event p95 (×)")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2,linewidth=.7)
    ax.set_title("Fixed-shape offline replay")
    if qualified:
        series=sorted(qualified,key=lambda p:(len(p["device_ids"]),p["method"],p["qps"]))[:9]
        right=axes[0,1]
        ylabels=[]
        for i,p in enumerate(series):
            count=sum(d["pv_mixed_batch_ranges"] for d in p["devices"].values())
            duration_s=p["window_ns"]/1e9
            right.barh(i,count/duration_s,color=ROLE["P"],height=.54)
            ylabels.append(f"{label(p['layout'])} · {METHOD[p['method']]} K{p['k']} · {p['qps']:g} req/s")
        right.set_yticks(range(len(series)),ylabels,fontsize=8)
        right.invert_yaxis()
        right.set_xlabel("Observed mixed Target forward ranges / capture second")
        right.set_title("Online P/V mixed batching")
    fig.suptitle("Cross-stage Interference and Online P/V Coexistence")
    save(fig,root,"08_interference",
         "In the offline replay, a circle passes exact replay, at most 5% clean drift, and at least 32 observations per phase. A cross is diagnostic. The online panel counts qualified physical Target ranges with both Prefill and Verify tokens. Mixed ranges demonstrate coexistence, not a causal online slowdown.")


def tail(root,pressure,pair,qualified_pair=None):
    if not pressure:
        missing(root,"09_streaming_tail","Tail Streaming Latency","No matched natural-EOS serving comparison.")
        return
    comparisons=[pair]+([qualified_pair] if qualified_pair is not None else [])
    fig,axes=plt.subplots(1,len(comparisons)+1,
                         figsize=(12.3 if len(comparisons)==2 else 11.8,4.15),layout="constrained")
    ax=axes[0]
    for d in pressure:
        values=[]
        for r in d["rows"]:
            if r["status"]=="OK":
                value=bench.percentile(bench.request_metrics(r)["positive_delivery_gaps_ms"],.95)
                if value is not None:
                    values.append(value)
        v=sorted(values)
        if v:
            ax.step(v,np.arange(1,len(v)+1)/len(v),label=f"{label(d['layout'])} · {len(v)} requests",
                    color=ARCH.get("PV/D" if "pv" in d["layout"] else "P/DV" if "dv" in d["layout"] else "Agg"))
    ax.axvline(150,color=ROLE["Wait"],ls=":",label="SLO: 150 ms")
    ax.set(xscale="log",xlabel="Per-request positive burst gap p95 (ms)",
           ylabel="Fraction of completed requests")
    ax.set_title(f"{METHOD.get(pressure[0]['method'],pressure[0]['method'])} K{pressure[0]['k']} · ordinary serving")
    ax.legend(frameon=False,fontsize=8)
    ax.grid(alpha=.2,linewidth=.7)
    for part,comparison in zip(axes[1:],comparisons,strict=True):
        components=(comparison or {}).get("violating_largest_burst_interval_fraction",{})
        if not components:
            part.axis("off")
            part.text(.5,.5,"No paired breakdown of violating requests",ha="center",va="center")
            continue
        grouped=group_components({k:v*100 for k,v in components.items()})
        selected=[(a,b,c) for a,b,c in sorted(grouped,key=lambda x:-x[2]) if c>=.1]
        part.barh(range(len(selected)),[x[2] for x in selected],color=[x[1] for x in selected])
        for i,(name,_,value) in enumerate(selected):
            if i==0 or name=="Remote host messages":
                part.text(value+1.,i,f"{value:.2f}%",va="center",fontsize=7)
        part.set_yticks(range(len(selected)),[x[0] for x in selected],fontsize=7)
        part.invert_yaxis()
        part.set(xlim=(0,100),xlabel="Share of selected largest gaps (%)")
        name=METHOD.get(comparison["method"],comparison["method"])
        scope=("Qualified host" if comparison["observation"]=="QUALIFIED_PAIRED_HOST" else "Diagnostic")
        part.set_title(f"{name} K{comparison['k']} · {scope}\n{comparison['pd_slo_but_not_pv']} matched violations")
    fig.suptitle("Tail Streaming Latency")
    save(fig,root,"09_streaming_tail",
         "The empirical CDF uses the per-request p95 of positive delivery gaps. It excludes zero gaps inside a burst. The component panels use the largest gap per matched violating request in the labeled instrumented runs. Their shares are not a causal decomposition of the largest-gap distribution."
         +(" The qualified EAGLE3 panel uses the batch-invariant path." if qualified_pair and
            qualified_pair.get("method")=="eagle3" else ""))


def region(root,cells):
    if not cells:
        missing(root,"10_pareto","Agg vs. P/DV Latency Trade-off","No matched, qualified ordinary Online Serving cells.")
        missing(root,"11_goodput","SLO Attainment and Goodput","No matched, qualified ordinary Online Serving cells.")
        missing(root,"12_sd_specific","Speculation-specific Worker Allocation","No controlled, qualified ordinary Online Serving cells.")
        return
    representative=[c for c in cells if c["method"]=="dflash" and c["k"]==15 and c["workload"]=="w6"]
    budgets=sorted({c["gpu_budget"] for c in representative})
    if representative:
        fig,axes=plt.subplots(2,max(1,len(budgets)),figsize=(max(7,2.45*len(budgets)),6.0),
                             squeeze=False,layout="constrained")
        for j,b in enumerate(budgets):
            cohort=sorted((c for c in representative if c["gpu_budget"]==b),
                          key=lambda c:(c["duration_class"]!="SUSTAINED",-c["qps"],c["arrival_sha256"]))
            anchor=cohort[0]
            for i,metric in enumerate(("tpot_ms_p95","e2e_ms_p95")):
                ax=axes[i,j]
                for cell in cohort:
                    for d in cell["deployments"]:
                        if d["family"] not in {"Agg","P/DV"}:
                            continue
                        ax.scatter(d["ttft_ms_p95"],d[metric],c=ARCH[d["family"]],s=23,
                                   marker="o" if d["every_start_slo"] else "x",alpha=.78)
                ready=[d for d in anchor["deployments"]
                       if d["family"] in {"Agg","P/DV"} and d["every_start_slo"]]
                boundary=sorted((d for d in ready if not any(
                    e["ttft_ms_p95"]<=d["ttft_ms_p95"] and e[metric]<=d[metric] and
                    (e["ttft_ms_p95"]<d["ttft_ms_p95"] or e[metric]<d[metric]) for e in ready)),
                    key=lambda d:d["ttft_ms_p95"])
                if boundary:
                    ax.plot([d["ttft_ms_p95"] for d in boundary],[d[metric] for d in boundary],
                            color="#303641",lw=.75,marker="o",mfc="none",ms=7,mew=.7)
                    ax.text(.03,.05,f"Frontier: {anchor['qps']:g} req/s",transform=ax.transAxes,fontsize=7)
                ax.set(xscale="log",yscale="log",xlabel="TTFT p95 (ms)")
                if j==0:
                    ax.set_ylabel("TPOT p95 (ms/token)" if i==0 else "E2E p95 (ms)")
                if i==0:
                    ax.set_title(f"{b} physical GPUs")
                ax.grid(alpha=.19,linewidth=.6)
        fig.legend(handles=[Patch(fc=ARCH[k],label=k) for k in ("Agg","P/DV")]+[
                   Line2D([],[],color="#303641",marker="o",mfc="none",label="One matched SLO-eligible frontier"),
                   Line2D([],[],color="#303641",marker="x",ls="none",label="Below SLO eligibility")],
                   frameon=False,loc="outside lower center",ncols=4,fontsize=8)
        fig.suptitle("Agg vs. P/DV · DFlash K15 Natural-EOS Latency Trade-offs")
        save(fig,root,"10_pareto",
             "Points are measured matched-cell medians. Each outlined frontier contains only eligible Agg and P/DV deployments in one matched cell at the annotated QPS per budget. Select a sustained cell first, then the highest measured QPS. The plot does not join unmatched workloads as a frontier.")
    else:
        missing(root,"10_pareto","Agg vs. P/DV Latency Trade-off","No matched DFlash K15 Natural-EOS cell.")
    good=[]
    for _,cohorts in sorted(groups(representative or cells,lambda c:c["gpu_budget"]).items()):
        by_load=sorted(cohorts,key=lambda c:(c["qps"],c["duration_class"]!="SUSTAINED",c["arrival_sha256"]))
        sustained=[c for c in by_load if c["duration_class"]=="SUSTAINED"]
        for c in (by_load[0],*(sustained[-1:]),by_load[-1]):
            if c not in good:
                good.append(c)
    deploy=list(dict.fromkeys(d["layout"] for c in good for d in c["deployments"]))
    fig,axes=plt.subplots(2,1,figsize=(max(8,len(good)*.82),6.0),sharex=True,layout="constrained")
    width=.82/max(1,len(deploy))
    for i,c in enumerate(good):
        for d in c["deployments"]:
            x=i+(deploy.index(d["layout"])-(len(deploy)-1)/2)*width
            options=dict(color=ARCH.get(d["family"],"#A18DA7"),width=width*.90,
                         hatch="//" if not d["every_start_slo"] else None)
            axes[0].bar(x,100*d["slo_attainment"],**options)
            axes[1].bar(x,d["goodput"],**options)
            if d["goodput"]>0:
                axes[1].text(x,d["goodput"],label(d["layout"],c["method"]),rotation=90,
                             ha="center",va="bottom",fontsize=6)
    axes[0].axhline(90,linewidth=1,color=ROLE["Wait"],linestyle="--")
    axes[0].set_ylabel("Joint SLO attainment (%)")
    axes[1].set_ylabel("SLO goodput (req/s)")
    axes[1].margins(y=.25)
    axes[1].set_xticks(range(len(good)),[f"{c['gpu_budget']} GPU\n{c['qps']:g} req/s"+
                                        ("\nsustained" if c["duration_class"]=="SUSTAINED" else "")
                                        for c in good],fontsize=8)
    handles=[Patch(fc=v,label=k) for k,v in ARCH.items() if any(d["family"]==k for c in good for d in c["deployments"])]
    fig.legend(handles=handles,frameon=False,ncols=4,loc="outside lower center")
    fig.suptitle("SLO Attainment and Measured Goodput")
    save(fig,root,"11_goodput",
         "Show low and high measured QPS and one sustained case where available for each GPU budget. Only matched known configurations enter the published cells. Hatched bars include deployments below eligibility. An absent bar is unmeasured, not zero.")
    candidates=groups(cells,lambda c:tuple(c[k] for k in ("gpu_budget","gpus","workload","qps",
                                                         "prompt_sha256","arrival_sha256","duration_class","apc")))
    valid=[cs for cs in candidates.values() if len({(c["method"],c["k"]) for c in cs})>1]
    if not valid:
        missing(root,"12_sd_specific","Speculation-specific Worker Allocation","No matched cell changes SD method or K across qualified runs.")
        return
    def coverage(cs):
        common=set.intersection(*[{d["layout"] for d in c["deployments"]} for c in cs])
        return len(cs),len(common),sum(len(c["deployments"]) for c in cs),cs[0]["workload"]=="w6",cs[0]["qps"]
    valid.sort(key=coverage,reverse=True)
    groups_to_plot=[group[0] for group in (
        [x for x in valid if x[0]["duration_class"]!="SUSTAINED"],
        [x for x in valid if x[0]["duration_class"]=="SUSTAINED"]) if group]
    fig,axes=plt.subplots(1,len(groups_to_plot),figsize=(10.8 if len(groups_to_plot)==2 else 7.8,4.35),
                         squeeze=False,layout="constrained")
    for ax,cell in zip(axes[0],groups_to_plot,strict=True):
        cs=sorted(cell,key=lambda c:(c["method"]!="ar",c["method"],c["k"]))
        dnames=list(dict.fromkeys(d["layout"] for c in cs for d in c["deployments"]))
        w=.8/max(1,len(dnames))
        for i,c in enumerate(cs):
            for d in c["deployments"]:
                x=i+(dnames.index(d["layout"])-(len(dnames)-1)/2)*w
                ax.bar(x,d["goodput"],width=w*.95,color=ARCH.get(d["family"],"#A18DA7"),
                       alpha=.95 if d["every_start_slo"] else .43)
                if d["layout"]!="agg" and d["goodput"]>0:
                    ax.text(x,d["goodput"],label(d["layout"],c["method"]),rotation=90,fontsize=6,ha="center",va="bottom")
        ax.set_xticks(range(len(cs)),["AR" if c["method"]=="ar" else
                     f"{METHOD.get(c['method'],c['method'])}\nK{c['k']}" for c in cs])
        ax.set_ylabel("SLO goodput (req/s)")
        ax.margins(y=.28)
        run_type="Sustained" if cs[0]["duration_class"]=="SUSTAINED" else "Screening"
        workload={"w6":"LongBench, natural EOS","w4":"Fixed 1K/512"}.get(cs[0]["workload"],cs[0]["workload"])
        ax.set_title(f"{run_type} · {workload}\n{cs[0]['gpu_budget']} GPUs · {cs[0]['qps']:g} req/s · matched arrivals")
    families={d["family"] for panel in groups_to_plot for cell in panel for d in cell["deployments"]}
    fig.legend(handles=[Patch(fc=color,label=family) for family,color in ARCH.items() if family in families]+[
                        Patch(fc="#aaa",alpha=.43,label="Below joint SLO eligibility")],
               loc="outside lower center",ncols=3,frameon=False,fontsize=8)
    fig.suptitle("Controlled SD Configuration and Worker Allocation")
    save(fig,root,"12_sd_specific",
         "Measured request goodput with a common input, output contract, arrival trace and GPU set within each panel. Translucent bars do not reach 90% joint SLO eligibility. Do not merge the screening and sustained cohorts. A change in feasibility across AR and DFlash is not a K-only crossover.")


def slo_thresholds(root,source,runs):
    with source.open(newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["run"] in runs and float(r["minimum_attainment"])==.9]
    if not rows:
        return
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.7),sharey=True,layout="constrained")
    shades={"agg":ARCH["Agg"],"agg_tp2":"#707FAB","2p_2dv":ARCH["P/DV"],"3pv_1d":ARCH["PV/D"],
            "pd_tp2":"#52618D"}
    for ax,(policy,key,scale,xlabel) in zip(axes,(
        ("ttft_only","ttft_slo_ms",1000.,"TTFT threshold (s)"),
        ("burst_only","burst_p95_slo_ms",1.,"Positive burst gap threshold (ms)")),strict=True):
        for (run,method,layout),group in groups((r for r in rows if r["policy"]==policy),
                                        lambda r:(r["run"],r["method"],r["layout"])).items():
            group=sorted(group,key=lambda r:float(r[key]))
            if len(group)!=len({r[key] for r in group}):
                raise ValueError(f"Select a single recorded serving cohort per sensitivity curve: {run}, {layout}")
            xx=[float(r[key])/scale for r in group]
            yy=[100*float(r["attainment"]) for r in group]
            color=shades.get(layout,"#756D78")
            ax.plot(xx,yy,marker="o",ms=3.5,ls="--" if method=="ar" else "-",
                    lw=1.25,color=color,label=f"{METHOD.get(method,method)} · {label(layout,method)}")
        ax.axhline(90,color=ROLE["Wait"],lw=1,ls=":",label="Minimum eligibility")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=.18,linewidth=.65)
    axes[0].set_ylabel("Joint SLO attainment (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=4,frameon=False,fontsize=8)
    fig.suptitle("SLO Threshold Sensitivity on the Recorded Requests")
    save(fig,root,"11b_slo_threshold_sensitivity",
         "Offline sensitivity, not new serving measurements. Change only the named threshold in each panel. Retain all offered requests and the original end-to-end deadline. Lines connect only evaluated policy thresholds.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True,help="Frozen selection of raw evidence.")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    opt=read(a.inputs)
    a.out.mkdir(parents=True)
    parts,rounds=[],[]
    for row in opt.get("breakdown",[]):
        data=read(Path(row["source"]))
        cohort=data["cohorts"][row.get("index",0)]
        parts.append(cohort)
        if "rounds" in data:
            reqs={r["request"] for r in cohort["rows"]}
            state="Qualified host" if cohort["gate"]["valid_request_accounting"] else "Diagnostic"
            rounds.append((f"{label(cohort['layout'])}\n{state}",[r for r in data["rounds"] if r["req"] in reqs]))
    pairs=[row for f in opt.get("paired_comparisons",[]) for row in read(Path(f))]
    devices=[read(Path(x)) for x in opt.get("physical",[])]
    replays=[read(Path(x)) for x in opt.get("replay",[])]
    pressures=[read(Path(x)) for x in opt.get("pressure",[])]
    comparison=opt.get("tail_pair")
    paired_tail=read(Path(comparison["source"]))[comparison.get("index",0)] if comparison else None
    qualified=opt.get("qualified_tail_pair")
    qualified_tail=read(Path(qualified["source"]))[qualified.get("index",0)] if qualified else None
    regions=read(Path(opt["regions"])) if opt.get("regions") else []
    boundaries(a.out)
    full_parts(a.out,parts,rounds)
    communication(a.out,pairs,opt.get("primary_communication_cases",()),opt.get("share_communication_cases",()))
    physical(a.out,devices)
    service_demand(a.out,devices)
    replay(a.out,replays,devices)
    tail(a.out,pressures,paired_tail,qualified_tail)
    region(a.out,regions)
    if opt.get("slo_sensitivity_file") and opt.get("slo_sensitivity_runs"):
        slo_thresholds(a.out,Path(opt["slo_sensitivity_file"]),opt["slo_sensitivity_runs"])


if __name__=="__main__":
    main()
