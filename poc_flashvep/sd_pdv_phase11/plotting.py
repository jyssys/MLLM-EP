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
import numpy as np

from ..sd_pdv_phase10.motivation import load_csv, valid
from .motivation import QPS


BLUE,RED="#2866a1","#bc4143"
STYLE={"HOM":("#305f8e","o","Tuned homogeneous"),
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


def write(fig, out, name):
    for ext in ("png","pdf"):
        fig.savefig(out/f"{name}.{ext}",dpi=185,bbox_inches="tight",facecolor="white")
    plt.close(fig)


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
        ax.set(title="Exposed overhead by offered load\n"+title+" • DFlash K15, budget 8192",
               xlabel="Offered QPS (requests/s)",ylabel="Mean latency per request (ms)",ylim=(0,None))
        if family=="NATURAL_3GPU":
            ax.set_xticks(QPS[family])
        format_ax(ax)
        handles,_=ax.get_legend_handles_labels()
        if family=="NATURAL_3GPU":
            handles += [Line2D([],[],c="#555",marker="o",ls="none",label="Phase XI"),
                        Line2D([],[],c="#555",marker="s",mfc="white",ls="none",label="Phase X reference")]
        ax.legend(handles=handles,loc="lower left",fontsize=8,frameon=False)
        write(fig,out,"kv_dv_qps_"+family.lower())

    qualified=[r for r in rows if r["axis"]=="NATURAL_3GPU" and valid(r)]
    if not qualified:
        return
    fig,frames=plt.subplots(2,2,figsize=(8,6),layout="constrained")
    for ax,key,label in zip(frames.flat,("dv_boundary_ms_per_observed_cycle","remote_rounds_mean",
                                  "ratio_mean_boundary_to_kv","remote_draft_kernel_active_percent"),
                           ("D/V boundary (ms per observed cycle)","Speculative rounds per request",
                            "Mean D/V boundary / mean KV handoff","Draft GPU kernel-active (%)"),strict=True):
        for r in qualified:
            if np.isfinite(f(r,key)):
                ax.scatter(f(r,"qps"),f(r,key),s=32,color=RED,
                           marker="o" if r["source_phase"]=="XI" else "s")
        ax.set(xlabel="Offered QPS (requests/s)",ylabel=label)
        format_ax(ax)
    fig.suptitle("Qualified LongBench physical captures • DFlash K15")
    write(fig,out,"physical_rounds_ratio_draft_activity")


def serving(rows,out):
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
        for ax,(metric,label,scale) in zip(axs.flat,(
                ("goodput","SLO-goodput (requests/s)",1.),
                ("ttft_ms_p95","TTFT p95 (ms)",1.),
                ("tpot_ms_p95","TPOT p95 (ms/token)",1.),
                ("e2e_ms_p95","E2E p95 (seconds)",.001)),strict=True):
            if metric=="goodput":
                ax.plot([0,max(qps)],[0,max(qps)],color="#777",ls=":",lw=1)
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
                        elif sustained and metric=="goodput" and (bounds:=ci(sustained[0],"goodput_ci95")):
                            ax.vlines(q,*bounds,color=col,linewidth=1.1)
                        if sustained and any(r["primary_feasible"]!="True" for r in sustained):
                            ax.scatter(q,y,marker="x",color="#333",s=23,zorder=5)
                ax.plot(qps,ys,c=col,alpha=.8,lw=1.45)
            ax.set(ylabel=label,ylim=(0,None))
            format_ax(ax)
        for ax in axs[1]:
            ax.set_xlabel("Offered QPS (requests/s)")
        handles=[Line2D([],[],c=STYLE[s][0],marker=STYLE[s][1],label=STYLE[s][2])
                 for s,v in groups.items() if v]
        handles += [Line2D([],[],c="#555",marker="o",mfc="white",ls="none",label="Short held-out"),
                    Line2D([],[],c="#333",marker="x",ls="none",label="Sustained SLO-infeasible")]
        fig.legend(handles=handles,loc="outside lower center",ncol=min(4,len(handles)),
                   fontsize=8,frameon=False)
        fig.suptitle(f"Fixed deployment across load • {WORK.get(w,w)} • {m.upper()}, {b} GPU")
        write(fig,out,f"serving_qps_{m}_{b}g_{w}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("motivation","serving","out"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir()
    physical(load_csv(a.motivation/"qps_overhead_sweep.csv"),a.out)
    serving(load_csv(a.serving/"main_qps_sweep.csv"),a.out)


if __name__=="__main__":
    main()
