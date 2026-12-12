"""Draw observed costs and retain unmeasured cells."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np

from ..sd_pdv_phase7.common import read
from ..sd_pdv_phase7.plotting import save
from .summary import MATCHED, UNMATCHED


BLUE="#6489D0"
RED="#CE4B54"
DARK="#8D2438"
GRAY="#94999F"
KVM="kv_exposed_ms_mean"
BOUND="dv_remote_noncompute_boundary_ms_mean"
Y="Mean latency per request (ms)"
QUAL=(MATCHED,UNMATCHED)


def empty(ax,note="No qualified paired observation"):
    ax.text(.5,.5,note,ha="center",va="center",wrap=True,
            transform=ax.transAxes,fontsize=9,color=GRAY)
    ax.set_xticks([])
    ax.set_yticks([])


def curve(ax,rows,x,xlabel,expected=(),note="",legend=True,styles="-"):
    observations=[r for r in rows if r["evidence"] in QUAL and r.get(x) is not None
                  and r.get(KVM) is not None and r.get(BOUND) is not None]
    if not observations:
        empty(ax)
    else:
        table={v[x]:v for v in sorted(observations,key=lambda r:r["run"],reverse=True)}
        xx=sorted(set(expected)|set(table))
        for label,color,key,band in (("Exposed KV handoff",BLUE,KVM,"kv_exposed_ci95_ms"),
                                     ("Remote D/V boundary",RED,BOUND,"dv_remote_boundary_ci95_ms")):
            yy=[table[xi].get(key,np.nan) if xi in table else np.nan for xi in xx]
            ax.plot(xx,yy,color=color,ls=styles,lw=1.65,label=label)
            for xi,r in table.items():
                ym=r[key]
                ci=r.get(band)
                interval=[[max(0.,ym-ci[0])],[max(0.,ci[1]-ym)]] if ci else None
                ax.errorbar(xi,ym,yerr=interval,fmt="s" if r["evidence"]==UNMATCHED else "o",
                            ms=4.7,color=color,capsize=2.5,
                            markerfacecolor=color if r["sustainable_scope"]=="COMMON_SUSTAINABLE_SCREEN" else "white")
        if legend:
            ax.legend(frameon=False,fontsize=7,loc="best")
        if x in ("input_k","output_tokens"):
            ax.set_xscale("log",base=2)
            ax.set_xlim(xx[0]/1.09,xx[-1]*1.09)
            ax.minorticks_off()
        elif len(xx)>1:
            padding=.045*(xx[-1]-xx[0])
            ax.set_xlim(xx[0]-padding,xx[-1]+padding)
        if len(xx)<=8:
            ax.set_xticks(xx,[f"{v:.1f}" if x=="acceptance_percent" else f"{v:g}" for v in xx])
        ax.set_ylim(bottom=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(Y)
    if note:
        ax.set_title(note,fontsize=9)


def aspect(rows,key):
    values=sorted({r[key] for r in rows if r.get(key) is not None})
    if len(values)==1:
        return values[0]
    return None


def k_contracts(rows):
    groups=defaultdict(list)
    for r in rows:
        if r["input_tokens"]==8192 and r["output_tokens"]==512:
            groups[r["method"],r["qps"],tuple(r.get("physical_gpu_ids",[])),r.get("warm_output_cap")].append(r)
    chosen=[]
    for method in ("dflash","eagle3"):
        options=[v for key,v in groups.items() if key[0]==method]
        if options:
            def order(rows):
                return (-len({r["k"] for r in rows if r["evidence"] in QUAL}),
                        rows[0]["qps"]!=.85,
                        min(r["run"] for r in rows))
            chosen.extend(sorted(options,key=order)[0])
    return chosen


def fig1d(out,name,title,rows,key,axis,expected=(),note="",styles="-"):
    fig,ax=plt.subplots(figsize=(6.7,4.15),layout="constrained")
    curve(ax,rows,key,axis,expected,note,styles=styles)
    fig.suptitle(title)
    save(fig,out,name,"Qualified paired requests only. Blue and red use the same request set. "
         "Error bars use a document bootstrap. Squares have no same-shape cycles. "
         "Open marks lack a common sustainable-load screen.")


def plots_for_run(args):
    d=read(args.results)
    e=d["estimates"]
    inp=[r for r in e if r["run"].startswith("sweep_in_") and r["output_tokens"]==512]
    out=[r for r in e if r["run"].startswith("sweep_out_") and r["input_tokens"]==8192]
    load=[r for r in e if r["run"].startswith("sweep_load_")]
    krows=k_contracts([r for r in e if r["run"].startswith("sweep_k_")])
    acc=[r|dict(acceptance_percent=r.get("remote_acceptance_mean",0.)*100)
         for r in d["acceptance"] if r["run"]==args.acceptance_run and r["unique_documents"]>=4]
    rbins=[r for r in d["rounds"] if r["run"]==args.acceptance_run and r["unique_documents"]>=4]
    rstats={"input":inp,"output":out,"load":load,"acceptance":acc,"k":krows}
    for rows in (inp,):
        for r in rows:
            r["input_k"]=(r["input_tokens"]/1024 if r["input_tokens"] is not None else None)
    speed=aspect(out,"qps")
    load_points=d.get("registered_physical_qps",[])
    fixed_rate=(f"{speed:g} req/s" if speed is not None else "registered load")
    acceptance_case=next((r for r in e if r["run"]==args.acceptance_run),None)
    acceptance_note=(case_label(acceptance_case) if acceptance_case else
                     "DFlash K15 · Registered 8K/512 anchor")
    for name,title,rows,key,axis,expected,note in (
        ("01_input_length","Impact of input length",inp,"input_k","Input tokens (Ki)",[1,4,8,16,32],
            f"DFlash K15 · 512 output tokens · {fixed_rate}"),
        ("02_output_length","Impact of output length",out,"output_tokens","Output tokens",[64,128,256,512,1024],
            f"DFlash K15 · 8K input · {fixed_rate}"),
        ("03_serving_load","Impact of offered serving load",load,"qps","Offered requests/s",load_points,
            "DFlash K15 · 8K input · 512 output tokens"),
        ("04_acceptance","Impact of naturally measured acceptance",acc,"acceptance_percent","Mean draft acceptance in bin (%)",[],
            acceptance_note),
    ):
        fig1d(args.out,name,title,rows,key,axis,expected,note,
              styles="None" if key=="acceptance_percent" else "-")
    extended_input(args.out,inp,fixed_rate)
    fig,aa=plt.subplots(1,2,figsize=(9.1,4.1),layout="constrained")
    for ax,m,kk in zip(aa,("dflash","eagle3"),([7,15],[3,5,7]),strict=True):
        series=[r for r in krows if r["method"]==m]
        rate=aspect(series,"qps")
        label=f"{rate:g} req/s" if rate is not None else "registered rate"
        curve(ax,series,"k","Speculation length K",kk,
              f"{'DFlash' if m=='dflash' else 'EAGLE3'} · 8K/512 · {label}")
    fig.suptitle("Impact of speculation length within each algorithm")
    save(fig,args.out,"05_speculation_length","Each panel holds the algorithm and registered workload fixed. "
         "Use one physical GPU set, arrival rate, and warmup contract per method. "
         "Lines do not compare EAGLE3 K with DFlash K.")
    k_mechanics(args.out,krows)
    fig,aa=plt.subplots(1,3,figsize=(12.2,4.),layout="constrained")
    for ax,key,axis in zip(aa,("remote_rounds_mean","actual_rounds_per_committed_token",
                              "committed_tokens_per_reported_round"),
                              ("Reported speculative rounds","Rounds per committed token",
                               "Committed output tokens per round"),strict=True):
        curve(ax,rbins,key,axis)
    fig.suptitle("Cumulative boundary versus measured speculative progress")
    save(fig,args.out,"06_round_count","Points summarize observed round-count bins. "
         "Missing physical cycles are not extrapolated.")
    contrasts=[d["interaction"],*(r for r in d.get("additional_factorials",[])
                                    if r["factorial"].startswith(("output_by","input_by_output")))]
    shown=next((r for r in contrasts if r.get("contrast_ms")),contrasts[0])
    draw_interaction(args.out,shown,{r["run"]:r for r in e})
    plotted=[r for r in e if r["evidence"] in QUAL and r["split"]=="screen"]
    matrix(args.out,"08_input_output_map","Input–output crossover",plotted,
           "input_tokens","output_tokens","Input tokens","Output tokens",
           lambda r:r["method"]=="dflash" and r["k"]==15 and r["qps"]==speed
                    and r["run"].startswith(("sweep_","interaction_")),
           x_grid=[1024,4096,8192,16384,32768],y_grid=[64,128,256,512,1024])
    matrix(args.out,"09_output_load_map","Output–load crossover",plotted,
           "output_tokens","qps","Output tokens","Offered requests/s",
           lambda r:r["method"]=="dflash" and r["k"]==15 and r["input_tokens"]==8192
                    and r["run"].startswith(("sweep_","interaction_")),
           x_grid=[64,128,256,512,1024],y_grid=load_points)
    acc_map=[r for r in d["acceptance"] if r["input_tokens"]==8192 and r["output_tokens"]==512
             and r["k"]==15 and r["method"]=="dflash" and r["unique_documents"]>=4
             and r["evidence"] in QUAL and r["run"].startswith(("sweep_out_","sweep_load_"))]
    matrix(args.out,"10_acceptance_load_map","Measured acceptance–load crossover",acc_map,
           "bin_low","qps","Lower acceptance-bin edge","Offered requests/s",
           x_grid=[0,.1,.2,.3,.4],y_grid=load_points)
    matrix(args.out,"20_input_k_map","Input–K crossover",plotted,
           "input_tokens","k","Input tokens","Speculation length K",
           lambda r:r["method"]=="dflash" and r["output_tokens"]==512 and r["qps"]==speed,
           x_grid=[1024,4096,8192,16384,32768],y_grid=[7,15])
    rr_map=[r|dict(round_intensity_bin=round(r["actual_rounds_per_committed_token"],1))
            for r in d["rounds"] if r["input_tokens"]==8192 and r["output_tokens"]==512
            and r["method"]=="dflash" and r["k"]==15 and r["evidence"] in QUAL
            and r["unique_documents"]>=4 and r["actual_rounds_per_committed_token"] is not None
            and r["run"].startswith(("sweep_out_","sweep_load_"))]
    matrix(args.out,"21_round_intensity_load_map","Speculative progress–load crossover",rr_map,
           "round_intensity_bin","qps","Rounds per output token (bin)","Offered requests/s")
    load_indicators(args.out,load)
    if any(r["run"].startswith("lowload_in_") for r in e):
        lower_load_length(args.out,e)
    return d,rstats


def draw_interaction(out,contrast,rows):
    fig,aa=plt.subplots(1,2,figsize=(8.7,3.7),layout="constrained")
    order=contrast.get("runs",[])
    four=[rows.get(k) for k in order]
    input_case=contrast.get("factorial","").startswith("input_by_output")
    if input_case:
        names=[f"{r['input_tokens']//1024}K / {r['output_tokens']}" if r and r.get("input_tokens")
               else "Unmeasured" for r in four]
    else:
        names=["Short / low","Long / low","Short / high","Long / high"]
    for i,r in enumerate(four):
        if r and r["evidence"] in QUAL:
            aa[0].bar(i,r.get(BOUND,0),color=RED)
    if aa[0].patches:
        aa[0].set_xticks(range(4),names,rotation=16,ha="right")
        aa[0].set_ylabel(Y)
    else:
        empty(aa[0])
    c=contrast.get("contrast_ms")
    if c:
        ci=contrast.get("ci95_ms")
        y=c["mean"]
        aa[1].bar([0],[y],color=DARK)
        if ci:
            aa[1].errorbar([0],[y],yerr=[[max(0,y-ci[0])],[max(0,ci[1]-y)]],color="black",capsize=5)
        aa[1].axhline(0,color=GRAY,lw=.8)
        aa[1].set_ylabel("Difference of differences (ms)")
        aa[1].set_xticks([0],[f"{contrast['common_documents']} common documents"])
    else:
        empty(aa[1],"No qualified four-cell common-document contrast")
    low,high=contrast.get("low_qps"),contrast.get("high_qps")
    if input_case:
        title="Output length by input length"
        qps=f" · {low:g} req/s" if low is not None else ""
    else:
        title="Output length by offered load"
        qps=f" · {low:g} vs {high:g} req/s" if low is not None and high is not None else ""
    fig.suptitle(title+qps)
    save(fig,out,"07_interaction","The interaction uses only documents observed in all four qualified cells. "
         "It is not a transport-only effect.")


def matrix(out,key,title,rows,x,y,xlabel,ylabel,pred=lambda _:True,*,x_grid=(),y_grid=()):
    rows=[r for r in rows if pred(r) and r.get(x) is not None and r.get(y) is not None]
    xx=sorted({r[x] for r in rows}|set(x_grid))
    yy=sorted({r[y] for r in rows}|set(y_grid))
    fig,aa=plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
    specs=(("Gross Level 3 / exposed KV","ratio_mean_boundary_to_kv"),
           ("Extended observed / extended KV","ratio_extended_to_extended_kv"),
           ("Matched transition difference / KV","ratio_matched_transition_difference_to_kv"))
    for ax,(label,field) in zip(aa,specs,strict=True):
        ax.set_title(label,fontsize=9)
        if not rows:
            empty(ax)
            continue
        a=np.full((len(yy),len(xx)),np.nan)
        # Selection is lexical. Do not select the strongest replicate for a cell.
        for r in sorted(rows,key=lambda r:r["run"],reverse=True):
            if r.get(field) is not None:
                a[yy.index(r[y]),xx.index(r[x])]=r[field]
        if not np.isfinite(a).any():
            empty(ax)
            continue
        norm=TwoSlopeNorm(vcenter=1.,vmin=min(.99,float(np.nanmin(a))),
                           vmax=max(1.01,float(np.nanmax(a))))
        z=ax.pcolormesh(np.arange(len(xx)+1)-.5,np.arange(len(yy)+1)-.5,
                        np.ma.masked_invalid(a),cmap="coolwarm",norm=norm,rasterized=False,
                        linewidth=.3,edgecolors="#ECECF0")
        ax.set_aspect("auto")
        for j,i in zip(*np.where(np.isfinite(a)),strict=True):
            ax.text(i,j,f"{a[j,i]:.2f}",ha="center",va="center",fontsize=7)
        ax.set_xticks(range(len(xx)),[f"{v:g}" for v in xx],rotation=30,ha="right")
        ax.set_yticks(range(len(yy)),[f"{v:g}" for v in yy])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        bar=fig.colorbar(z,ax=ax,shrink=.69)
        bar.solids.set_rasterized(False)
    fig.suptitle(title)
    save(fig,out,key,"Blank cells have no qualified measurement under the displayed definition. "
         "Each cell uses matched arms on the same GPU set. Different cells can use different GPU sets. "
         "The right panel shows a matched difference, not a causal transport cost.")


def case_label(r):
    meth="DFlash" if r["method"]=="dflash" else "EAGLE3"
    shape=f"{r['input_tokens']//1024}K/{r['output_tokens']}" if r.get("input_tokens") else "Natural EOS"
    acc=r.get("aggregate_acceptance")
    rd=r.get("actual_rounds_per_committed_token")
    detail=f" · acceptance {acc:.1%} · {rd:.3f} reported rounds/token" if acc is not None and rd is not None else ""
    return f"Qwen3-8B · {meth} K{r['k']} · {shape} · {r['qps']:g} req/s · {r['budget']} GPUs"+detail


def two_bars(ax,r,extended=False):
    if not r or r["evidence"] not in QUAL:
        empty(ax,"No qualified representative comparison")
        return
    kk=("kv_extended_ms_mean","remote_dv_extended_remote_boundary_ms_mean") if extended else (KVM,BOUND)
    if any(r.get(k) is None for k in kk):
        empty(ax,"Comparable endpoints are unmeasured")
        return
    colors=(BLUE,DARK if extended else RED)
    ticks=("Extended KV","Extended remote boundary") if extended else ("Initial KV handoff","Recurrent D/V boundary")
    y=[r[k] for k in kk]
    ax.bar(range(2),y,color=colors,width=.57)
    label_height=y.copy()
    if not extended:
        for i,k in enumerate(("kv_exposed_ci95_ms","dv_remote_boundary_ci95_ms")):
            c=r.get(k)
            if c:
                ax.errorbar([i],[y[i]],yerr=[[max(0,y[i]-c[0])],[max(0,c[1]-y[i])]],color="#20222A",capsize=4)
                label_height[i]=max(y[i],c[1])
    for j,val in enumerate(y):
        ax.annotate(f"{val:.1f}",(j,label_height[j]),xytext=(0,4),textcoords="offset points",
                    ha="center",va="bottom")
    ax.set_ylim(0,max(label_height)*1.16)
    ax.set_xticks(range(2),ticks)
    ax.set_ylabel(Y)
    ax.set_title(case_label(r),fontsize=8,wrap=True)


def extended_bars(ax,r,accounted):
    if not r or r["evidence"] not in QUAL:
        empty(ax,"No qualified extended comparison")
        return
    rows=read(accounted/(r["run"]+".json"))["pairs"]
    rows=[s for s in rows if s["evidence"] in QUAL and s["kv_extended_ms"] is not None
          and s["dv_remote_noncompute_boundary_ms"] is not None
          and s["remote"].get("extended_observed_components_ms")]
    if not rows:
        two_bars(ax,r,True)
        return
    a=float(np.mean([s["kv_extended_ms"] for s in rows]))
    ax.bar([0],[a],color=BLUE,width=.56)
    bottom=0.
    for key,label,color in (
        ("recurrent","Recurrent boundary",RED),("initial","Additional initial boundary","#AD324C"),
        ("new_gpu_region","Recorded remote GPU work",DARK),
        ("external_coordination","Other identified remote region","#65313F")
    ):
        y=float(np.mean([s["remote"]["extended_observed_components_ms"][key] for s in rows]))
        if y>0:
            ax.bar([1],[y],bottom=bottom,color=color,width=.56,label=label)
            bottom+=y
    for i,v in enumerate((a,bottom)):
        ax.text(i,v,f"{v:.1f}",ha="center",va="bottom")
    ax.set_xticks([0,1],["Extended KV","Extended D/V boundary"])
    ax.set_ylabel(Y)
    ax.set_title(case_label(r),fontsize=8,wrap=True)
    if bottom:
        ax.legend(frameon=False,fontsize=6.5)


def stacked(ax,x,bins,labels,colors,ylabel):
    left=np.zeros(len(x))
    for y,lab,col in zip(bins,labels,colors,strict=True):
        ax.bar(x,y,bottom=left,color=col,label=lab,width=.65)
        left+=np.asarray(y)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False,fontsize=7)


def comparison_plots(args,d,rep):
    out=args.out
    e=d["estimates"]
    q=sorted([r for r in e if r["workload"]=="w6" and r["qps"]==6.4 and r["evidence"] in QUAL],
             key=lambda r:(r.get("batch_invariant",True),r["split"]!="confirm",r["run"]))
    reps=[rep,q[0] if q else None]
    for name,title,extended in (("11_representative","Representative paired cost",False),
                                ("12_extended_boundary","Extended observed separation boundary",True)):
        fig,aa=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for ax,r in zip(aa,reps,strict=True):
            if extended:
                extended_bars(ax,r,args.accounted)
            else:
                two_bars(ax,r)
        fig.suptitle(title)
        save(fig,out,name,"The recurrent red bar is a gross observed boundary. "
             "Extended values use both sides of the accounting contract. This is not a causal speedup.")
    sample=rep or next((r for r in e if r["evidence"] in QUAL),None)
    data=read(args.accounted/(sample["run"]+".json"))["pairs"] if sample else []
    data=[r for r in data if r["evidence"] in QUAL and r[BOUND.removesuffix("_mean")] is not None]
    peer=next((r for r in e if r["run"]=="runtime_peer" and r["evidence"] in QUAL),None)
    blocking_rows=([r for r in read(args.accounted/(peer["run"]+".json"))["pairs"] if r["evidence"] in QUAL
                    and r[BOUND.removesuffix("_mean")] is not None] if peer else data)
    fig,(ax,after)=plt.subplots(1,2,figsize=(10.5,4.0),layout="constrained")
    if blocking_rows:
        keys=["verification_gpu","mixed_target_gpu","other_common_target_gpu","normal_draft_gpu","tagged_remote_operation",
              "other_request_target_activity","unresolved"]
        bins=[[np.mean([r["remote"][scope].get(v,0.) for r in blocking_rows]) for scope in
               ("blocking_components_ms","max_burst_blocking_components_ms")] for v in keys]
        x=["Recurrent blocking","Largest burst overlap"]
        labels=[v.replace("_"," ") for v in keys]
        colors=[BLUE,"#A0B8D9","#B0B1D7","#8DB4A6",DARK,"#CAB79F",GRAY]
        stacked(ax,x,bins,labels,colors,Y)
        stacked(after,x,bins[4:],labels[4:],colors[4:],Y)
    else:
        empty(ax)
        empty(after)
    ax.set_title("Observed blocking")
    after.set_title("After excluding same-request common GPU work")
    fig.suptitle("Blocking partition after physical compute classification"+
                 ("\nPeer-control PV/D · "+case_label(peer) if peer else ""),fontsize=10)
    save(fig,out,"13_blocking_decomposition","Common GPU work is shown separately. "
         "Other-request activity is not proof that it caused the wait.")
    fig,ax=plt.subplots(figsize=(6.3,3.9),layout="constrained")
    comparable=[r for r in data if r["same_shape_cycles"]]
    if comparable:
        ys=[np.mean([r[k] for r in comparable]) for k in ("dv_matched_local_ms","dv_matched_remote_ms")]
        ax.bar(["Local D/V","Remote D/V"],ys,color=[BLUE,RED])
        ax.set_ylabel(Y)
    else:
        empty(ax,"No qualified same-shape cycles")
    fig.suptitle("Local and remote transition on matched shapes")
    save(fig,out,"14_matched_transitions","The two bars use the same verified positions and batch shapes. "
         "They exclude unpaired cycles.")
    gap(out,data,d["serving"],sample)
    sustained(out,e,d["serving"])
    long_input(args,e,d["serving"])
    robust(out,e,d["serving"])


def gap(out,data,serving,sample):
    fig,axes=plt.subplots(2,4,figsize=(12.8,6.4),layout="constrained")
    aa,normal=axes
    if data:
        profile=(f"{sample['input_tokens']//1024}K/{sample['output_tokens']}" if sample and sample["input_tokens"]
                 else "Natural EOS")
        aa[0].set_title(f"{profile} · matched profile",fontsize=8)
        for ax,key,unit in zip(aa[:3],("ttft_ms","tpot_ms","e2e_ms"),
                               ("TTFT (ms)","TPOT (ms/token)","End to end (ms)"),strict=True):
            ax.bar(["P/DV","PV/D"],[np.mean([r[a][key] for r in data]) for a in ("local","remote")],
                  color=[BLUE,RED])
            ax.set_ylabel("Mean "+unit)
        observed=[r for r in data if r["remote"]["identified_in_generation_ms"] is not None]
        if observed:
            delta=float(np.mean([r["delta_generation_ms"] for r in observed]))
            known=float(np.mean([r["remote"]["identified_in_generation_ms"] for r in observed]))
            aa[3].bar(range(3),[delta,known,delta-known],color=[RED,DARK,GRAY])
            aa[3].axhline(0,color=GRAY,lw=.8)
            aa[3].set_xticks(range(3),["Signed gap","Identified","Remainder"],rotation=22,ha="right")
            aa[3].set_ylabel("Mean generation time (ms)")
        else:
            empty(aa[3],"No identified generation cost")
    else:
        for ax in aa:
            empty(ax)
    normal_rows=[r for r in serving if r["run"]=="longbench_q64_serving" and r["part"]==0
                 and r["observer"]=="off" and not r["batch_invariant"]]
    layouts=("2p_1dv","2pv_1d","agg")
    names=("P/DV","PV/D","Agg")
    if normal_rows:
        mapped={r["layout"]:r for r in normal_rows}
        for ax,key,label in zip(normal,
                ("ttft_ms_p95","tpot_ms_p95","e2e_ms_p95","slo_goodput"),
                ("TTFT p95 (ms)","TPOT p95 (ms/token)","End to end p95 (ms)","SLO goodput (req/s)"),
                strict=True):
            for i,(layout,color) in enumerate(zip(layouts,(BLUE,RED,GRAY),strict=True)):
                value=mapped.get(layout,{}).get(key)
                if value is not None:
                    ax.bar([i],[value],color=color)
            ax.set_ylabel(label)
            ax.set_xticks(range(3),names)
        normal[0].set_title("Ordinary 3-GPU LongBench · 6.4 req/s",fontsize=8)
    else:
        for ax in normal:
            empty(ax,"No ordinary-serving result for this cohort")
    fig.suptitle("Actual serving latency and the measured boundary account")
    save(fig,out,"15_actual_latency_gap","Top panels use matched request means from the observed profile. "
         "The top-row remainder is the signed mean difference minus identified work. It is not a causal component. "
         "The bottom row reports separate ordinary LongBench serving results. Do not apply the top-row account to it.")


def sustained(out,e,serving):
    fig,aa=plt.subplots(1,2,figsize=(9.4,4),layout="constrained")
    relevant=[r for r in serving if r["run"] in ("longbench_q64_serving","longbench_q32_q48_serving",
                                               "longbench_q32_q48_agg_serving")
              and r["observer"]=="off" and not r["batch_invariant"]
              and r["workload"]=="w6" and r["budget"]==3]
    heldout=[r for r in serving if r["run"]=="longbench_q64_heldout_serving" and r["observer"]=="off"]
    for layout,col in (("2p_1dv",BLUE),("2pv_1d",RED),("agg",GRAY)):
        points=sorted((r["qps"],r["slo_goodput"]) for r in relevant if r["layout"]==layout)
        if points:
            aa[0].plot(*zip(*points),marker="o",color=col,label=layout)
        held=next((r for r in heldout if r["layout"]==layout),None)
        if held:
            aa[0].scatter(held["qps"],held["slo_goodput"],facecolors="none",edgecolors=col,marker="D")
    if relevant:
        aa[0].set(xlabel="Offered requests/s",ylabel="SLO goodput (requests/s)",title="Ordinary serving")
        aa[0].legend(frameon=False,fontsize=7)
    else:
        empty(aa[0],"No sustained ordinary-serving receipt")
    controls=[r for r in e if r["workload"]=="w6" and r["run"].endswith("_bi_kernel_only")]
    curve(aa[1],controls,"qps","Offered requests/s",[3.2,4.8,6.4],
          "Batch-invariant physical observations")
    fig.suptitle("Sustained LongBench load")
    save(fig,out,"16_sustained_longbench","Ordinary-serving goodput and physical costs come from separate cohorts. "
         "Hollow diamonds show the disjoint-source confirmation at 6.4 requests/s. "
         "The physical panel uses the same batch-invariant profile protocol at all shown rates. "
         "Diagnostic profiles do not fill the qualified curve.")


def long_input(args,e,serving):
    candidates=[r for r in e if r["workload"]=="i32k_o64"]
    use=next((r for r in sorted(candidates,key=lambda row:row["qps"]!=.65)
              if r["evidence"] in QUAL),None)
    fig,(service,ax)=plt.subplots(1,2,figsize=(11.1,4.72),layout="constrained")
    ordinary=[r for r in serving if r["run"]=="dflash_k15_32k64_serving"]
    if ordinary:
        for j,(kind,col) in enumerate((("pd",BLUE),("pv_shared_ref",RED))):
            point=next((r for r in ordinary if r["layout"]==kind),None)
            if point:
                service.bar(np.arange(2)+(j-.5)*.32,
                            [point["ttft_ms_p95"],point["e2e_ms_p95"]],width=.31,
                            color=col,label="P/DV" if j==0 else "PV/D")
        service.set_xticks([0,1],["TTFT","End to end"])
        service.set_ylabel("Latency p95 (ms)")
        service.legend(frameon=False,fontsize=7)
        service.set_title("32K/64 ordinary serving · 0.65 req/s")
    else:
        empty(service,"No ordinary-serving receipt")
    rows=read(args.accounted/(use["run"]+".json"))["pairs"] if use else []
    if rows:
        categories=(
            ("Admission and queue",("client_dispatch","http_admission","route_generation",
                                    "initial_ready_to_dispatch","after_kv_ready_wait")),
            ("Prefill GPU",("prefill_kernel",)),
            ("Mixed target GPU",("target_mixed_kernel",)),
            ("KV dependency and descriptors",("initial_kv_dependency","kv_descriptor_delivery")),
            ("Draft GPU and local initialization",("draft_init_kernel","draft_mixed_kernel",
                                                  "draft_kernel","local_draft_init_submit_host")),
            ("Observed initial remote spans",("initial_actor_after_output_ready","initial_actor_input_staging",
                "initial_d_to_v_reply_protocol","initial_draft_actor_queue","initial_draft_execute_or_materialize",
                "initial_target_blocking_cpu_copy_or_prior_gpu","initial_target_control_prepare_host",
                "initial_target_control_serialize_host","initial_target_pack_or_feature_wait",
                "initial_target_reply_decode_submit","initial_v_to_d_control_protocol")),
            ("Unresolved",("unattributed","overlap_unresolved")),
        )
        stack=[[np.mean([sum(r[a]["ttft_components_ms"].get(k,0) for k in keys) for r in rows])
                for a in ("local","remote")] for _,keys in categories]
        residual=[max(0.,np.mean([r[a]["ttft_ms"] for r in rows])-sum(y[i] for y in stack))
                  for i,a in enumerate(("local","remote"))]
        stacked(ax,["Native P/DV","Graph PV/D"],stack+[residual],
                [k for k,_ in categories]+["Other classified time"],
                ["#D2B1A7","#8095C7","#B9B7CC",BLUE,"#8DB4A6",DARK,GRAY,"#DDDDDD"],"Mean TTFT (ms)")
        ax.legend(frameon=False,fontsize=6.7,ncols=2,loc="upper center",bbox_to_anchor=(.5,-.13))
        ax.set_title(f"Qualified physical profile · {use['qps']:g} req/s")
    else:
        empty(ax,"No qualified 32K/64 profile. Diagnostic rows are in the CSV.")
    fig.suptitle("Long-input, short-output TTFT breakdown")
    save(fig,args.out,"17_long_input_ttft","The panels use separate actual serving and physical-profile cohorts. "
         "Initial blocking can include ordinary GPU work.")


def robust(out,e,serving):
    fig,(ax,online,held)=plt.subplots(1,3,figsize=(14.,4.1),layout="constrained")
    rows=[r for r in e if r["run"].startswith("runtime_") and r["evidence"] in QUAL]
    if rows:
        ax.bar(range(len(rows)),[r[BOUND] for r in rows],color=RED)
        ax.set_xticks(range(len(rows)),[r["run"].removeprefix("runtime_").replace("_"," ") for r in rows],
                      rotation=19,ha="right")
        ax.set_ylabel(Y)
    else:
        empty(ax,"No qualified transport intervention")
    ax.set_title("Qualified physical transport observations")
    names={"reference":"Reference","merge0":"No merge window","budget4096":"4,096-token budget"}
    measured={r["run"].split("sensitivity_",1)[1]:r for r in serving
              if r["run"].startswith("longbench_q64_sensitivity_") and r["observer"]=="off"}
    use=[(k,measured[k]) for k in names if k in measured]
    if use:
        online.bar(range(len(use)),[r["slo_goodput"] for _,r in use],color=RED)
        online.set_xticks(range(len(use)),[names[k] for k,_ in use],rotation=14,ha="right")
        online.set_ylabel("SLO goodput (requests/s)")
    else:
        empty(online,"No completed ordinary-serving intervention")
    tuned=runtime_qos(out,serving)
    if tuned:
        for i,k in enumerate(("native","reference","budget4096")):
            if k in tuned:
                held.bar(i,tuned[k]["slo_goodput"],color={"native":BLUE,"reference":RED,"budget4096":DARK}[k])
        held.set_xticks(range(3),["Native P/DV","Reference PV/D","4,096-token PV/D"],rotation=14,ha="right")
        held.set_ylabel("SLO goodput (requests/s)")
    else:
        empty(held,"No completed held-out budget confirmation")
    online.set_title("Original LongBench · 6.4 req/s")
    held.set_title("Held-out LongBench · 6.4 req/s")
    fig.suptitle("Runtime sensitivity at a fixed deployment")
    save(fig,out,"18_runtime_sensitivity","A runtime change can alter batching and exposed dependencies. "
         "The mapped-host control failed physical qualification. "
         "The panels use separate cohorts and do not isolate a transport effect.")


def runtime_qos(out,serving):
    held={r["run"].removeprefix("longbench_q64_tuning_heldout_"):r for r in serving
          if r["run"].startswith("longbench_q64_tuning_heldout_") and r["part"]==0}
    look={r["run"]:r for r in serving if r["part"]==0
          and (r["run"]!="longbench_q64_serving" or r["layout"]=="2p_1dv")}
    model_names=("native","reference","budget4096")
    original={k:look.get(name) for k,name in zip(model_names,(
        "longbench_q64_serving","longbench_q64_sensitivity_reference","longbench_q64_sensitivity_budget4096"),strict=True)}
    if not all(original.values()):
        return held
    fig,axes=plt.subplots(2,3,figsize=(11.,6.5),layout="constrained")
    titles=("Original source bank","Held-out source bank")
    metrics=(("request_burst_p95_ms_p95","Burst-gap p95 (ms)",150),
             ("tpot_ms_p95","TPOT p95 (ms/token)",33),("e2e_ms_p95","End to end p95 (ms)",None))
    for row,label,arms in zip(axes,titles,(original,held),strict=True):
        for j,(ax,(field,unit,target)) in enumerate(zip(row,metrics,strict=True)):
            for i,(k,color) in enumerate(zip(model_names,(BLUE,RED,DARK),strict=True)):
                y=(arms.get(k) or {}).get(field)
                if y is not None:
                    ax.bar(i,y,color=color)
            if ax.patches:
                ax.set_xticks(range(3),["Native P/DV","Default PV/D","4,096 PV/D"],rotation=15,ha="right")
                ax.set_ylabel(unit)
                if target is not None:
                    ax.axhline(target,color=GRAY,lw=.9,ls="--")
            else:
                empty(ax,"No completed held-out result")
            if j==0:
                ax.set_title(label,fontsize=8)
    fig.suptitle("Effect of the global batched-token budget on streaming latency")
    save(fig,out,"26_budget_streaming_sensitivity","The burst statistic is the p95 over per-request positive-gap p95 values. "
         "The dashed lines mark the unchanged per-request SLO thresholds. "
         "The 4,096-token setting does not change the placement or isolate Prefill. "
         "This ordinary-serving intervention does not measure changes in physical transfer time.")
    return held


def load_indicators(out,rows):
    axes=(
        ("remote_admitted_outstanding_at_arrival_mean","Scheduled unfinished requests at arrival"),
        ("remote_observed_remote_outstanding_at_send_mean_mean","Outstanding remote calls at send"),
        ("remote_observed_actor_queue_depth_at_entry_mean_mean","Draft actor queue depth at entry"),
        ("remote_clean_achieved_steady_req_s","Achieved steady completion rate (req/s)"),
        ("remote_target_kernel_active_percent","Target kernel-active fraction (%)"),
        ("remote_draft_kernel_active_percent","Draft kernel-active fraction (%)"),
    )
    fig,panel=plt.subplots(2,3,figsize=(12.,6.7),layout="constrained")
    for j,(ax,(key,label)) in enumerate(zip(panel.flat,axes,strict=True)):
        curve(ax,rows,key,label,legend=j==0,styles="None")
    fig.suptitle("Serving load, observed occupancy, and D/V boundaries")
    save(fig,out,"22_load_indicators","Each point is a qualified load-cell mean, not a request-level causal fit. "
         "Outstanding counts include the current event. Kernel-active fraction excludes copy-only activity.")


def extended_input(out,rows,rate):
    comparable=[r|{KVM:r.get("paired_extended_kv_ms_mean"),BOUND:r.get("paired_extended_dv_ms_mean"),
                    "kv_exposed_ci95_ms":r.get("paired_extended_kv_ci95_ms"),
                    "dv_remote_boundary_ci95_ms":r.get("paired_extended_dv_ci95_ms")}
                for r in rows]
    fig,ax=plt.subplots(figsize=(6.7,4.),layout="constrained")
    curve(ax,comparable,"input_k","Input tokens (Ki)",[1,4,8,16,32],
          "DFlash K15 · 512 output tokens · "+rate,legend=False,styles="--")
    labels=("Extended KV","Extended D/V boundary")
    lines,_=ax.get_legend_handles_labels()
    if lines:
        ax.legend(lines[:2],labels,frameon=False,fontsize=7)
    fig.suptitle("Impact of input length on the extended cost boundary")
    save(fig,out,"23_input_extended","The two means use the same captured request set. "
         "The extended remote boundary can include unidentified work. It is not net communication time.")


def k_mechanics(out,rows):
    fig,plots=plt.subplots(2,2,figsize=(8.5,6.1),layout="constrained")
    axes=(("remote_rounds_mean","Reported rounds per request"),
          ("committed_tokens_per_reported_round","Committed tokens per reported round"),
          ("dv_boundary_ms_per_observed_cycle","Remote boundary (ms/observed cycle)"),
          ("recurrent_payload_bytes_per_committed_token","Feature and reply payload (B/token)"))
    for ax,(key,label) in zip(plots.flat,axes,strict=True):
        for method,color,symbol in (("dflash",RED,"o"),("eagle3",DARK,"s")):
            subset=[r for r in rows if r["method"]==method and r["evidence"] in QUAL and r.get(key) is not None]
            points={r["k"]:r[key] for r in subset}
            if points:
                kk=[7,15] if method=="dflash" else [3,5,7]
                legend=("DFlash" if method=="dflash" else "EAGLE3")+f" ({aspect(subset,'qps'):g} req/s)"
                ax.plot(kk,[points.get(k,np.nan) for k in kk],color=color,marker=symbol,
                        label=legend)
        if ax.get_lines():
            ax.set(xlabel="Speculation length K",ylabel=label,xticks=[3,5,7,15])
            ax.legend(frameon=False,fontsize=7)
        else:
            empty(ax)
    fig.suptitle("Speculation length, measured progress, and recurrent data")
    save(fig,out,"24_k_round_mechanics","Plot the registered algorithm panels on common units. "
         "Only changes within an algorithm are K comparisons. Payload bytes are not a DMA service measurement.")


def lower_load_length(out,estimates):
    inputs=[r|dict(input_k=r["input_tokens"]/1024) for r in estimates
            if r["run"].startswith("lowload_in_") and r["input_tokens"] is not None]
    outputs=[r for r in estimates if r["run"].startswith(("lowload_in_i16k","lowload_out_"))]
    fig,aa=plt.subplots(1,2,figsize=(8.9,3.8),layout="constrained")
    curve(aa[0],inputs,"input_k","Input tokens (Ki)",[8,16],"Fixed 512 output tokens")
    curve(aa[1],outputs,"output_tokens","Output tokens",[512,1024],
          "Fixed 16K input tokens",styles="None")
    fig.suptitle("Long-context comparison at a fixed 0.40 requests/s")
    save(fig,out,"25_lower_load_length","This comparison uses the same absolute load, not a normalized capacity. "
         "The 16K output measurements use different GPU pairs. "
         "These points do not fill the 0.85 requests/s curve.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("results","out","accounted"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--representative",default="")
    p.add_argument("--acceptance-run",default="sweep_out_o512")
    a=p.parse_args()
    a.out.mkdir(parents=True)
    plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,
                         "pdf.fonttype":42,"font.size":10})
    d,r=plots_for_run(a)
    rep=next((s for s in d["estimates"] if s["run"]==a.representative),None)
    comparison_plots(a,d,rep)
    fig,axes=plt.subplots(2,3,figsize=(13.7,8.),layout="constrained")
    x_grid=dict(input=[1,4,8,16,32],output=[64,128,256,512,1024],
                load=d.get("registered_physical_qps",[]),acceptance=[],k=[7,15])
    legend_key=next((k for k in r if any(v["evidence"] in QUAL for v in r[k])),None)
    for ax,key,x,label,title in zip(axes.flat,r,
            ("input_k","output_tokens","qps","acceptance_percent","k"),
            ("Input tokens (Ki)","Output tokens","Offered requests/s","Acceptance (%)","Speculation K"),
            ("(a) Input length","(b) Output length","(c) Serving load","(d) Acceptance","(e) Speculation length")):
        rows=r[key] if key!="k" else [v for v in r[key] if v["method"]=="dflash"]
        rate=aspect(rows,"qps")
        suffix=f" · {rate:g} req/s" if rate is not None else ""
        setting={"input":"DFlash K15 · 512 output tokens", "output":"DFlash K15 · 8K input",
                 "load":"DFlash K15 · 8K/512", "acceptance":"DFlash K15 · 8K/512",
                 "k":"DFlash · 8K/512"}[key]
        curve(ax,rows,x,label,expected=x_grid[key],note=title+"\n"+setting+suffix,
              legend=key==legend_key,styles="None" if key=="acceptance" else "-")
    two_bars(axes[1,2],rep)
    axes[1,2].set_title("(f) Representative measured comparison"+
                        ("\n"+case_label(rep) if rep else ""),fontsize=8,wrap=True)
    fig.suptitle("Initial KV dependency and recurrent remote D/V boundaries")
    save(fig,a.out,"19_motivation_composite","Blue and red show matched request means. "
         "Blank positions have no qualified data. The representative bar uses separately registered evidence.")


if __name__=="__main__":
    main()
