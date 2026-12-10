"""Draw advisor figures from matched receipts and physical kernel traces."""

import argparse
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ROLE={"P":"#6489D0","D":"#299C83","V":"#D99A3B","Queue":"#B94C4C",
      "Idle":"#DADCE2","Mixed":"#7969A2","Other":"#A7AAB0"}
FAMILY={"Agg":"#777F8B","P/DV":"#6489D0","PV/D":"#299C83","PD/V":"#D99A3B",
        "Full PDV":"#7969A2"}
TEXT="#243042"


def read_table(path):
    if not path.exists():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(row,key):
    return float(row[key]) if row and row.get(key) not in (None,"") else None


def find(rows,query):
    spec={k:v for k,v in query.items() if k!="label"}

    def same(row,key,value):
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            actual=number(row,key)
            return actual is not None and actual==value
        return row.get(key)==str(value)

    hits=[r for r in rows if all(same(r,k,v) for k,v in spec.items())]
    if len(hits)>1:
        raise ValueError(f"Specify one serving receipt: {query}")
    return (query.get("label") or query.get("layout") or query["run"],next(iter(hits),None))


def matched(pairs):
    checks={(r["gpus"],r["prompt_order_sha256"],r["arrival_schedule_sha256"])
            for _,r in pairs if r}
    if len(checks)>1:
        raise ValueError("A comparable panel must have one physical budget and offered trace.")


def no_data(ax,text="Not measured"):
    ax.text(.5,.52,text,transform=ax.transAxes,ha="center",va="center",color="#596779")
    ax.set_xticks([])
    ax.set_yticks([])


def finish(fig,folder,stem,title,note):
    fig.suptitle(title,color=TEXT,weight="bold",fontsize=16,x=.08,ha="left")
    fig.text(.08,.025,note,fontsize=8,color="#47556A",ha="left",va="bottom",wrap=True)
    fig.tight_layout(rect=(.04,.08,.98,.91))
    fig.savefig(folder/(stem+".png"),dpi=240,bbox_inches="tight")
    fig.savefig(folder/(stem+".pdf"),bbox_inches="tight")
    plt.close(fig)


def topologies(out):
    arms=[
        ("Agg DP2",("PDV","PDV")),
        ("Agg TP2",("PDV rank 0","PDV rank 1")),
        ("Agg TP2 × DP2",("PDV group 0","PDV group 0","PDV group 1","PDV group 1")),
        ("MineDraft example",("PV rank 0","PV rank 1","PV rank 2","PV rank 3","D")),
        ("StarSD-style",("PV worker 0","PV worker 1","D")),
        ("SwiftSpec split example",("PV rank 0","PV rank 1","PV rank 2","PV rank 3","D rank 0")),
        ("Native P/DV",("P","DV")),
        ("PD/V",("PD","V")),
        ("Full PDV",("P","D","V")),
    ]
    fig,ax=plt.subplots(figsize=(10.8,5.6))
    ax.set(xlim=(-2.35,5),ylim=(-.7,len(arms)-.2))
    for i,(name,devices) in enumerate(arms[::-1]):
        ax.text(-2.25,i,name,va="center",weight="medium",color=TEXT)
        for j,role in enumerate(devices):
            prefix=role.split()[0]
            color=ROLE.get(prefix,FAMILY["Agg"] if prefix=="PDV" else ROLE["Mixed"])
            ax.add_patch(Rectangle((j,i-.29),.93,.58,facecolor=color,alpha=.20,edgecolor=color))
            ax.text(j+.465,i,role,ha="center",va="center",fontsize=8,color=TEXT)
    ax.set_xticks([i+.46 for i in range(5)],["GPU "+str(i) for i in range(5)])
    ax.set_yticks([])
    ax.spines[["left","right","top"]].set_visible(False)
    finish(fig,out,"01_architectures","Multi-GPU speculative serving architectures",
           "Conceptual mapping. GPU IDs are relative. TP ranks are parts of a model instance, not independent workers.")


def timelines(out,profiles):
    profiles=[x for x in profiles if x.get("actual_excerpt") or
              (x.get("cross_device") or {}).get("short_actual_timeline")]
    labels={"P":"P","D":"D","V":"V","D_INIT":"D","D_MIX":"Mixed","MIX":"Mixed"}
    fig,axes=plt.subplots(max(1,len(profiles)),1,figsize=(10.7,max(3.,len(profiles)*2.1)),squeeze=False)
    for ax,row in zip(axes.flat,profiles):
        excerpt=row.get("actual_excerpt") or {"segments":row["cross_device"]["short_actual_timeline"]}
        trace=excerpt["segments"]
        devices=sorted(set(s["gpu"] for s in trace))
        known=gpu_numbers(row)
        for index,gpu in enumerate(devices):
            for item in (s for s in trace if s["gpu"]==gpu):
                color=ROLE[labels.get(item["stage"],"Other")]
                start,stop=item["start_ns"]/1e6,item["end_ns"]/1e6
                ax.broken_barh([(start,stop-start)],(index-.28,.56),facecolors=color,linewidth=0)
        ax.set_yticks(range(len(devices)),["GPU "+str(known[uid]) if uid in known
                                           else str(uid)[:12] for uid in devices])
        ax.set_xlabel("Time within selected excerpt (ms)")
        ax.set_ylabel("Physical GPU")
        ax.set_facecolor("#F1F3F6")
        title=row.get("display") or f"{row['layout']} · {row['method']} K{row['k']}"
        ax.set_title(title+" · "+row["evidence"].replace("_"," ").title(),loc="left",fontsize=10)
    if not profiles:
        no_data(axes[0,0],"No physical GPU trace")
    fig.legend([Line2D([],[],color=ROLE[k],lw=6) for k in ("P","D","V","Mixed","Other")],
               ["P","D","V","Mixed","Other"],loc="upper right",ncols=5,frameon=False)
    finish(fig,out,"02_physical_overlap","Draft and Verify on physical GPUs",
           "CUPTI intervals, not host RPC intervals. These excerpts show an overlap event, not its frequency.")
    interactive_trace(out,profiles)


def gpu_numbers(row):
    if row.get("physical_gpu_numbers"):
        return row["physical_gpu_numbers"]
    known={}
    path=Path(row["source"])/"plan.json"
    if path.is_file():
        for worker in json.loads(path.read_bytes())["servers"]:
            known.update(zip(worker.get("target_uuids",[worker["uuid"]]),
                             worker.get("target_physical_gpus",[worker["gpu"]]),strict=True))
            if "draft_uuid" in worker:
                known[worker["draft_uuid"]]=worker["draft_physical_gpu"]
    return known


def interactive_trace(out,profiles):
    chunks=["<!doctype html><html lang='en'><meta charset='utf-8'>",
            "<title>Physical GPU traces</title><style>"
            "body{font:16px system-ui;color:#243042;max-width:1120px;margin:3em auto;padding:0 1em}"
            "details{border-top:1px solid #ced7e4;padding:1em 0} summary{cursor:pointer}"
            "svg{display:block;width:100%;margin-top:1em} rect:hover{stroke:#272a30;stroke-width:1}"
            "</style><h1>Physical GPU traces</h1>",
            "<p>Measured CUPTI excerpts. Expand a capture and hover over an interval to inspect its GPU, "
            "stage, range ID, and requests. Ranges do not show host wait time.</p>"]
    for row in profiles:
        excerpt=row.get("actual_excerpt") or {"segments":row["cross_device"]["short_actual_timeline"]}
        segments=excerpt["segments"]
        end=max((s["end_ns"] for s in segments),default=0)
        if not end:
            continue
        known=gpu_numbers(row)
        ids=sorted({s["gpu"] for s in segments},key=lambda v:str(known.get(v,v)))
        height=60+42*len(ids)
        title=row.get("display") or f"{row['layout']} / {row['method']} K{row['k']}"
        chunks.append(f"<details><summary>{escape(title)} — {escape(row['evidence'])}</summary>"
                      f"<svg role='img' aria-label='GPU kernel timeline' viewBox='0 0 1010 {height}'>")
        for index,uid in enumerate(ids):
            y=18+42*index
            gpu="GPU "+str(known[uid]) if uid in known else str(uid)[:12]
            chunks.append(f"<text x='4' y='{y+19}'>{escape(gpu)}</text>")
            for s in (x for x in segments if x["gpu"]==uid):
                color=ROLE.get(s["stage"],ROLE["Mixed"] if "MIX" in s["stage"] else ROLE["Other"])
                start,stop=s["start_ns"],s["end_ns"]
                label=(f"{gpu} · {s['stage']} · {start/1e6:.5f}–{stop/1e6:.5f} ms "
                       f"· range {s.get('range_id','unknown')} · "
                       +", ".join(map(str,s.get("requests",[]))))
                chunks.append(f"<rect x='{110+870*start/end:.5f}' y='{y}' "
                              f"width='{870*(stop-start)/end:.5f}' height='29' fill='{color}'>"
                              f"<title>{escape(label)}</title></rect>")
        for tick in range(6):
            x=110+tick*174
            chunks.append(f"<text x='{x}' y='{height-18}' text-anchor='middle'>"
                          f"{tick*end/5e6:.2f}</text>")
        chunks.append(f"<text x='545' y='{height-1}' text-anchor='middle'>Time in excerpt (ms)</text>"
                      "</svg></details>")
    chunks.append("</html>")
    (out/"02_physical_overlap.html").write_text("\n".join(chunks),encoding="utf-8")


def bars(ax,pairs,key,unit):
    for i,(_,r) in enumerate(pairs):
        value=number(r,key)
        if value is None:
            ax.text(i,0,"N/M",rotation=90,ha="center",va="bottom",color="#697482",fontsize=8)
            continue
        held=r.get("eligible_for_placement_comparison")=="False"
        ax.bar(i,value,width=.68,color=FAMILY.get(r.get("family"),"#607A93"),
               hatch="///" if held else None,edgecolor="#47556A" if held else None,
               alpha=.55 if held else 1)
    ax.set_xticks(range(len(pairs)),[label for label,_ in pairs],rotation=37,ha="right",fontsize=8)
    ax.set_ylabel(unit)
    ax.grid(axis="y",alpha=.20)
    ax.set_axisbelow(True)


def comparison(out,rows,spec,stem,title,note):
    metrics=[("ttft_ms","TTFT p95 (ms)"),("tpot_ms","TPOT p95 (ms/token)"),
             ("e2e_ms","E2E p95 (ms)"),("goodput","SLO goodput (req/s)")]
    fig,axes=plt.subplots(max(1,len(spec)),4,figsize=(13,max(3.2,len(spec)*3.0)),squeeze=False)
    if not spec:
        for ax,(_,unit) in zip(axes.flat,metrics,strict=True):
            no_data(ax)
            ax.set_ylabel(unit)
    has_hold=False
    for panels,group in zip(axes,spec):
        pairs=[find(rows,x) for x in group["arms"]]
        matched(pairs)
        has_hold |= any(r and r.get("eligible_for_placement_comparison")=="False" for _,r in pairs)
        for ax,(key,unit) in zip(panels,metrics,strict=True):
            bars(ax,pairs,key,unit)
        panels[0].set_title(group["title"],loc="left",fontsize=10)
    finish(fig,out,stem,title,note+(" Hatched bars have a Runtime hold." if has_hold else ""))


def batching(out,rows,src,query,context=None):
    pairs=[]
    for item in query:
        label,row=find(rows,item)
        batch=src.get(row["source"]) if row else None
        if batch:
            batch={"family":"PV/D",**batch,
                   "merge_pct":100*float(batch["merge_fraction"]),
                   "weighted_pct":100*float(batch["request_weighted_merge_fraction"])}
        pairs.append((label,batch))
    fig,axes=plt.subplots(1,5,figsize=(16.2,4.5))
    for ax,key,unit in zip(axes[:4],("merge_pct","weighted_pct","batch_p95","queue_wait_p95_ms"),
                          ("Merged batches (%)","Rows in merged batches (%)",
                           "Draft batch p95 (requests)","Draft queue wait p95 (ms)"),strict=True):
        if pairs:
            bars(ax,pairs,key,unit)
        else:
            no_data(ax)
            ax.set_ylabel(unit)
    ax=axes[-1]
    for label,row in pairs:
        if row and row.get("batch_size_histogram"):
            hist={int(k):v for k,v in json.loads(row["batch_size_histogram"]).items()}
            total=sum(hist.values())
            sizes=list(range(1,max(hist)+1))
            ax.step(sizes,[100*hist.get(n,0)/total for n in sizes],where="mid",label=label)
    ax.set(xlabel="Draft requests per batch",ylabel="Batch share (%)")
    if ax.lines:
        ax.legend(fontsize=6,frameon=False)
    else:
        no_data(ax)
    finish(fig,out,"03_shared_batching","Shared Drafter batch formation",
           (context+" " if context else "")+
           "Telemetry excludes warm-up. A merged batch contains requests from two or more Target workers.")


def costs(out,profiles,actor_rows):
    fig,(a,b)=plt.subplots(1,2,figsize=(11.2,4.4))
    for i,p in enumerate(profiles):
        left=0.
        shares=p["physical_shares"]
        for key in ("P","D","V","Other"):
            part=shares[key] if key!="Other" else max(0,1-sum(shares.values()))
            a.barh(i,100*part,left=left,color=ROLE[key],height=.60,label=key if i==0 else None)
            left+=100*part
    if profiles:
        a.set_yticks(range(len(profiles)),[p["layout"]+"\n"+
                       ("Qualified" if p["evidence"].startswith("QUALIFIED") else "Diagnostic")
                       for p in profiles],fontsize=8)
        a.legend(loc="lower right",fontsize=8,frameon=False,ncols=2)
    else:
        no_data(a)
    a.set_xlabel("Exclusive GPU-active time (%)")
    metrics=("host_marshal_mean_ms","host_submit_mean_ms","host_result_mean_ms","queue_wait_mean_ms")
    for i,(label,row) in enumerate(actor_rows):
        if row:
            vals=[float(row[k]) for k in metrics]
            b.plot(vals,range(4),marker="o",label=label)
    b.set_yticks(range(4),["Marshal","Proposer submission","Encode/proposal reply","Queue wait"])
    b.set_xlabel("Mean measured host time (ms)")
    if any(row for _,row in actor_rows):
        b.legend(frameon=False,fontsize=8,loc="upper right")
    else:
        no_data(b)
    finish(fig,out,"04_runtime_cost","GPU work and host-side costs",
           "Left: kernel activity, including an unattributed/mixed remainder. Right: separate host boundaries, not additive critical-path latency.")


def pressure(out,rows,queues,query):
    pairs=[find(rows,x) for x in query]
    matched(pairs)
    fig,grid=plt.subplots(2,3,figsize=(12.7,7.1))
    axes=grid.flat
    for index,(label,row) in enumerate(pairs):
        if not row:
            continue
        color=FAMILY[row["family"]]
        style=("-","--",":","-.")[index%4]
        data=[x for x in queues if x["source"]==row["source"]]
        if data:
            axes[0].plot([float(x["t"]) for x in data],[float(x["users"]) for x in data],
                         color=color,label=label,linestyle=style)
        try:
            hit=json.loads(row["pressure_quartile_slo_count"])
            full=json.loads(row["pressure_quartile_offered"])
        except (KeyError,ValueError):
            continue
        axes[1].plot(range(1,5),[100*x/y for x,y in zip(hit,full,strict=True)],
                     color=color,marker="o",label=label,linestyle=style)
        if row.get("arrival_quartile_metrics"):
            quartiles=json.loads(row["arrival_quartile_metrics"])
            for ax,field in zip((axes[2],axes[3],axes[4],axes[5]),
                                ("goodput_during_arrivals","ttft_p95","tpot_p95","completed"),
                                strict=True):
                ax.plot(range(1,5),[x.get(field) for x in quartiles],
                        color=color,marker="o",label=label,linestyle=style)
    axes[0].set(xlabel="Time since first offered request (s)",ylabel="Unfinished user requests")
    axes[1].set(xlabel="Arrival-order quartile",ylabel="SLO attainment (%)",xticks=[1,2,3,4])
    for ax in axes[:2]:
        if ax.lines:
            ax.legend(frameon=False,fontsize=8)
        else:
            no_data(ax)
    for j,unit in enumerate(("Good completions during arrivals (req/s)","TTFT p95 (ms)",
                             "TPOT p95 (ms/token)","Normal completions"),2):
        ax=axes[j]
        ax.set(xlabel="Arrival-order quartile",ylabel=unit,xticks=[1,2,3,4])
        if not ax.lines:
            no_data(ax)
    finish(fig,out,"09_sustained","Sustained open-loop serving",
           "The rate counts good completions within each arrival time bin, before drain. "
           "The other quartile panels group requests by scheduled arrival.")


def prefill_recovery(out,rows,groups):
    metrics=[("queue_wait_p_req_s","Prefill queue slope (req/s)"),
             ("queue_wait_d_req_s","Consumer queue slope (req/s)"),
             ("ttft_ms","TTFT p95 (ms)"),("goodput","SLO goodput (req/s)")]
    fig,axes=plt.subplots(max(1,len(groups)),5,figsize=(16,max(3.2,len(groups)*3.0)),squeeze=False)
    if not groups:
        for ax in axes.flat:
            no_data(ax)
    for panels,group in zip(axes,groups):
        pairs=[find(rows,x) for x in group["arms"]]
        matched(pairs)
        for ax,(key,unit) in zip(panels[:4],metrics,strict=True):
            bars(ax,pairs,key,unit)
        ax=panels[4]
        for label,row in pairs:
            if not row or not row.get("pressure_quartile_slo_count"):
                continue
            hit=json.loads(row["pressure_quartile_slo_count"])
            total=json.loads(row["pressure_quartile_offered"])
            held=row.get("eligible_for_placement_comparison")=="False"
            ax.plot(range(1,5),[100*n/d for n,d in zip(hit,total,strict=True)],
                    marker="o",linestyle="--" if held else "-",color=FAMILY[row["family"]],label=label)
        if ax.lines:
            ax.set(xlabel="Arrival-order quartile",ylabel="SLO attainment (%)",xticks=[1,2,3,4])
            ax.legend(frameon=False,fontsize=6)
        else:
            no_data(ax,"No sustained comparison")
        panels[0].set_title(group["title"],loc="left",fontsize=10)
    finish(fig,out,"07_pdv_recovery","PD/V Prefill queue diagnosis",
           "Queue slopes use the common middle arrival interval. Hatched bars and dashed lines "
           "mark correctness-held diagnostics.")


def regions(out,rows,definitions):
    entries=[]
    for group in definitions:
        pairs=[find(rows,x) for x in group["arms"]]
        matched(pairs)
        ready=[(n,r) for n,r in pairs if r and r["eligibility_at_least_90"]=="True"
               and r.get("eligible_for_placement_comparison")!="False"]
        ready.sort(key=lambda p:-float(p[1]["goodput"]))
        if any(r is None for _,r in pairs):
            label,color="Unmeasured","#E4E7EC"
        elif group.get("correctness_hold") or any(
                r and r.get("eligible_for_placement_comparison")=="False" for _,r in pairs):
            label,color="Runtime hold","#E4E7EC"
            if ready:
                label+="\nEligible leader: "+ready[0][0]
        elif not ready:
            label,color="All SLO-infeasible","#E4E7EC"
        elif len(ready)>1 and float(ready[1][1]["goodput"])>=.95*float(ready[0][1]["goodput"]):
            label,color="Near tie","#CED7E4"
        else:
            label,r=ready[0]
            color=FAMILY[r["family"]]
            label+="\nScreen leader" if group.get("screen",True) else "\nConfirmed"
        entries.append((group,label,color))
    if entries and all("budget" in g and "scenario" in g for g,_,_ in entries):
        budgets=sorted({g["budget"] for g,_,_ in entries})
        scenarios=list(dict.fromkeys(g["scenario"] for g,_,_ in entries))
        lookup={(g["budget"],g["scenario"]):(g["title"],label,color) for g,label,color in entries}
        if len(lookup)!=len(entries):
            raise ValueError("One registered region status per budget and scenario.")
        fig,ax=plt.subplots(figsize=(max(8,2.4*len(scenarios)),.8*len(budgets)+2.1))
        for y,budget in enumerate(budgets):
            for x,scenario in enumerate(scenarios):
                title,label,color=lookup.get((budget,scenario),("","Unmeasured","#EEF0F3"))
                ax.add_patch(Rectangle((x-.49,y-.49),.98,.98,facecolor=color,alpha=.42,edgecolor="white"))
                ax.text(x,y-.11 if title else y,label,ha="center",va="center",fontsize=8)
                if title:
                    ax.text(x,y+.33,title,ha="center",va="center",fontsize=7,color="#47556A")
        ax.set(xlim=(-.5,len(scenarios)-.5),ylim=(len(budgets)-.5,-.5))
        ax.set_xticks(range(len(scenarios)),scenarios,fontsize=8)
        ax.set_yticks(range(len(budgets)),[str(x) for x in budgets],fontsize=8)
        ax.set_ylabel("Physical GPUs")
        ax.tick_params(length=0)
    else:
        fig,ax=plt.subplots(figsize=(10,4))
        for i,(_,label,color) in enumerate(entries):
            ax.add_patch(Rectangle((i-.49,-.45),.98,.90,facecolor=color,alpha=.45,edgecolor="white"))
            ax.text(i,0,label,ha="center",va="center",fontsize=9)
        if entries:
            ax.set(xlim=(-.5,len(entries)-.5),ylim=(-.5,.5))
            ax.set_xticks(range(len(entries)),[x[0]["title"] for x in entries],
                          rotation=28,ha="right",fontsize=8)
            ax.set_yticks([])
        else:
            no_data(ax)
    finish(fig,out,"10_regions","Registered architecture regions",
           "Same GPU budget and request trace within each cell. A screen leader is not an independently confirmed winner.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",required=True,type=Path)
    p.add_argument("--views",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    view=json.loads(a.views.read_text())
    online=read_table(a.analysis/"serving.csv")
    queues=read_table(a.analysis/"queues.csv")
    tele={r["cohort"]:r for r in read_table(a.analysis/"draft_batches.csv")}
    traces=json.loads((a.analysis/"physical.json").read_text())
    trace_by_source={p["source"]:p for p in traces}
    trace_pick=[]
    for entry in view.get("physical",[]):
        source=entry if isinstance(entry,str) else entry["source"]
        if source in trace_by_source:
            row=trace_by_source[source]
            trace_pick.append(row if isinstance(entry,str) else row|{"display":entry["label"]})
    topologies(a.out)
    timelines(a.out,trace_pick)
    batch=view.get("batching",[])
    batching(a.out,online,tele,batch,view.get("batching_context"))
    actor=[(label,tele.get(r["source"]) if r else None) for label,r in (find(online,x) for x in batch)]
    costs(a.out,trace_pick,actor)
    for key,stem,title,note in (
        ("native","05_native_baselines","Native TP, DP and disaggregation",
         "Matched Native deployments. Targets and drafters keep the registered model revisions and GPU reservation."),
        ("mine_star","06_tp_vs_shared","TP-based and worker-based PV/D",
         "The total includes the dedicated Draft GPU. These are same-runtime mechanisms, not full upstream reproductions."),
        ("ablation","08_runtime_ablation","Fixed-placement Runtime ablations",
         "Each panel holds its workload, physical GPUs and arrivals fixed. N/M means the arm was not measured."),
    ):
        comparison(a.out,online,view.get(key,[]),stem,title,note)
    prefill_recovery(a.out,online,view.get("pdv",[]))
    pressure(a.out,online,queues,view.get("pressure",[]))
    regions(a.out,online,view.get("regions",[]))


if __name__=="__main__":
    main()
