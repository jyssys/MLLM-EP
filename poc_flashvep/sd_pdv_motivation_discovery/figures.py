"""Generate English figures from the frozen result tables. Leave missing cases empty."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"P": "#6489D0", "D": "#299C83", "V": "#D99A3B",
          "MIX": "#756CB3", "other": "#B5B8BD"}
METHOD = {"ar": "Target AR", "draft_model": "Independent Draft",
          "eagle3": "EAGLE3", "dflash": "DFlash"}


def save(fig, directory, name):
    for suffix, opts in (("png", {"dpi": 260}), ("pdf", {})):
        fig.savefig(directory/f"{name}.{suffix}", bbox_inches="tight", **opts)
    plt.close(fig)


def schematic(directory):
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.4), constrained_layout=True)
    stages = (("Target prefill", "AR target decode"), ("Target prefill + draft setup", "EAGLE3 AR draft → target verify"),
              ("Target prefill + draft setup", "DFlash block draft → target verify"))
    for i, (ax, (left, right)) in enumerate(zip(axes, stages)):
        ax.set_xlim(0, 1); ax.set_ylim(-.55, 1.55)
        ax.set_yticks([0, 1], ["GPU 1", "GPU 0"])
        ax.set_xticks([])
        ax.barh(1, .28, left=.04, height=.42, color=COLORS["P"])
        ax.text(.18, 1, left, ha="center", va="center", color="white", fontsize=10)
        ax.annotate("NIXL target KV\nand required state", (.43, .06), (.36, .90),
                    arrowprops=dict(arrowstyle="->", color="#606570"),
                    fontsize=9, va="center")
        if i:
            ax.barh(0, .16, left=.45, height=.42, color=COLORS["D"])
            ax.barh(0, .34, left=.61, height=.42, color=COLORS["V"])
        else:
            ax.barh(0, .50, left=.45, height=.42, color=COLORS["V"])
        ax.text(.70, 0, right, ha="center", va="center", fontsize=10)
        ax.spines[["right", "top", "bottom"]].set_visible(False)
    fig.suptitle("Speculative decoding changes the decode worker")
    axes[-1].set_xlabel("Logical order. Box lengths are illustrative, not execution times.")
    save(fig, directory, "fig1_execution")


def breakdown(result, directory):
    profiles = [r for r in result["profiles"] if r.get("demand", {}).get("kernel_union_ns")]
    fig, ax = plt.subplots(figsize=(9.6, max(3, .56*len(profiles)+1.5)), constrained_layout=True)
    if profiles:
        names = []
        labeled = False
        for i, row in enumerate(profiles):
            total = row["demand"]["kernel_union_ns"]
            shares = row["demand"]["core_shares"]
            mixed = row["demand"]["exclusive_ns"].get("MIX",0) / total
            values = {**shares, "MIX": mixed, "other": max(0., 1-sum(shares.values())-mixed)}
            offset = 0
            diag = row["evidence"] != "QUALIFIED_GPU_ACTIVITY"
            names.append(f"{METHOD[row['method']]} K{row['k']} {row['layout'].upper()} {row['workload'].upper()}"
                         f" · {row['qps']:g} req/s" + (" · diagnostic" if diag else " · qualified"))
            if row["unknown"] >= .999:
                ax.text(50,i,"No stage attribution",ha="center",va="center",color="#626973")
                continue
            names[-1] += "\n"+", ".join(f"{role} {100*value:.2f}%" for role,value in shares.items())
            for role,value in values.items():
                ax.barh(i, 100*value, left=offset, color=COLORS[role], edgecolor="#55585e" if diag else None,
                        linewidth=.25, hatch="//" if diag else None, label=role if not labeled else None)
                if value >= .037:
                    ax.text(offset+50*value, i, f"{100*value:.1f}", ha="center", va="center",
                            color="#202125", fontsize=8)
                offset += 100*value
            labeled = True
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        if labeled:
            ax.legend(loc="lower right", bbox_to_anchor=(1,1.0), ncol=5, frameon=False)
    else:
        ax.text(.5,.5,"No qualified device capture",transform=ax.transAxes,ha="center")
    ax.set(xlim=(0,100),xlabel="Share of measured GPU kernel-active time (%)")
    fig.suptitle("Physical demand across speculative methods")
    save(fig,directory,"fig2_device_demand")


def host_breakdown(root,result,directory):
    arms = [r for r in result["performance"] if r["workload"] in ("w1","w4")
            and r["arm"] in ("eagle3_native","eagle3_pd_matched","dflash_native","dflash_pd_matched")]
    fig, ax = plt.subplots(figsize=(9,4.6), constrained_layout=True)
    labels = []
    for i, arm in enumerate(arms):
        data = json.loads((root/arm["source"]).read_text())
        groups = [(0 if "p_ready" not in r else r["p_ready"]-r["scheduled"],
                   r["token_times"][0]-r.get("p_ready",r["scheduled"]),
                   r["done"]-r["token_times"][0]) for r in data["rows"] if r["status"]=="OK"]
        if not groups:
            continue
        vals = [statistics.mean(x) for x in zip(*groups)]
        labels.append(f"{METHOD[arm['method']]} · {arm['layout'].upper()} · {arm['workload'].upper()}")
        names = ("Until prefill RPC returns", "Until first committed emission", "After first committed emission")
        offset = 0.
        for value,name,color in zip(vals,names,[COLORS["P"],"#8C96A7",COLORS["V"]]):
            ax.barh(i,value,left=offset,color=color,label=name if i==0 else None)
            offset += value
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel="Mean host-observed time per completed request (s)")
    fig.suptitle("Host timing boundaries are not GPU demand")
    if labels:
        ax.legend(loc="lower right",bbox_to_anchor=(1,1.0),frameon=False,fontsize=8)
    ax.invert_yaxis()
    save(fig,directory,"fig2b_host_boundaries")


def interference(root,directory):
    path = root/"runs/pd_interference/result.json"
    observed = json.loads(path.read_text()) if path.exists() else None
    matrix = [["—", "—", "Not isolated"] for _ in range(4)]
    if observed:
        for i,key in enumerate(("P","D")):
            b,m,a = (observed[arm][key] for arm in ("before","concurrent","after"))
            if all(x["ok"]==x["offered"] and x["e2e_ms"]["p95"] is not None for x in (b,m,a)):
                matrix[0][i] = f'{m["e2e_ms"]["p95"]/statistics.mean([b["e2e_ms"]["p95"],a["e2e_ms"]["p95"]]):.2f}×'
        matrix[0][2] = "Not applicable"
    matrix[1][0] = matrix[2][1] = matrix[3][1] = "Not applicable"
    fig, ax = plt.subplots(figsize=(8.6,2.4), constrained_layout=True)
    ax.axis("off")
    table=ax.table(cellText=matrix,colLabels=["P p95 ratio","D p95 ratio","V p95 ratio"],
                   rowLabels=["P + D replay","D + V","P + V","P + V mixed batch"],loc="center",cellLoc="center")
    table.scale(1,1.7); table.auto_set_font_size(False); table.set_fontsize(10)
    ax.set_title("Cross-stage interference: controlled replay and missing isolates")
    save(fig,directory,"fig3_interference")


def six_cases(case_file,directory):
    cases=json.loads(case_file.read_text())
    for i in range(3):
        fig, axes=plt.subplots(1,2,figsize=(9.2,2.75),constrained_layout=True)
        for ax,c in zip(axes,cases[2*i:2*i+2]):
            ax.set_title(c["title"],fontsize=11)
            ax.text(.5,.58,c["state"],transform=ax.transAxes,fontsize=11,ha="center",
                    va="center",fontweight="semibold")
            ax.text(.5,.31,c["figure_note"],transform=ax.transAxes,fontsize=9,ha="center",
                    va="center",wrap=True)
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.suptitle(("P / DV","PV / D","PD / V")[i]+" placement: favorable and unfavorable hypotheses")
        save(fig,directory,f"fig{4+i}_cases")


def comparison(result,directory):
    selected=[x for x in result["performance"] if "eagle3_confirm_s" in x["arm"]]
    fig, axes=plt.subplots(1,3,figsize=(10,3.8),constrained_layout=True)
    for ax,(key,title,unit) in zip(axes,[("ttft_ms","TTFT p95","ms"),("tpot_ms","TPOT p95","ms/token"),
                                       ("goodput","SLO goodput","requests/s")]):
        for i,work in enumerate(("w1","w4")):
            for group,layout in enumerate(("agg","pd")):
                x=i*3+group
                values=[a[key] for a in selected if a["workload"]==work and a["layout"]==layout]
                if not values:
                    continue
                color=["#687485", "#547CC4"][group]
                median=statistics.median(values)
                if key == "ttft_ms":
                    ax.hlines(median,x-.34,x+.34,color=color,linewidth=3)
                else:
                    ax.bar(x,median,color=color,width=.68)
                ax.scatter(np.linspace(x-.13,x+.13,len(values)),values,color="#262727",s=16,zorder=3)
        ax.set_xticks([0,1,3,4],["Agg","P/DV","Agg","P/DV"])
        ax.set_ylabel(unit); ax.set_title(title)
        ax.set_xlabel("16K / 128              1K / 512")
        if key=="ttft_ms" and selected:
            ax.set_yscale("log")
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("Two-GPU EAGLE3 held-out comparison at matched arrivals")
    save(fig,directory,"fig7_placement")


def acceptance(result,directory):
    filtered=[x for x in result["performance"] if x["workload"] in ("w3","w4")
              and x["arm"] in ("eagle3_native","draft_model_native","dflash_native","eagle3_k7_screen","dflash_k7_screen")
              and x["layout"]=="agg" and x["qps"]==4]
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.2),constrained_layout=True,sharey=True)
    for i,x in enumerate(filtered):
        props=x["proposed"]/x["committed"]
        accept=x["accepted"]/x["committed"]
        axes[0].barh(i,props,color="#A5ADB9")
        axes[0].barh(i,accept,color=COLORS["D"])
        axes[1].barh(i,100*x["acceptance"],color=COLORS["V"])
    axes[0].set_yticks(range(len(filtered)),[f"{METHOD[x['method']]} K{x['k']} · {x['workload'].upper()}" for x in filtered])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Proposed (gray) and accepted (green) drafts per committed token")
    axes[1].set_xlabel("Accepted / proposed drafts (%)")
    fig.suptitle("Acceptance rate and speculative work are separate")
    save(fig,directory,"fig7b_acceptance")


def acceptance_bands(result,directory):
    bins=result.get("acceptance_groups",[])
    if not bins:
        return
    fig,axes=plt.subplots(1,2,figsize=(8.5,3.8),sharey=True,constrained_layout=True)
    for ax,work in zip(axes,("w4","w6")):
        for j,group in enumerate(("low","medium","high")):
            for i,layout in enumerate(("agg","pd")):
                x=next((r for r in bins if (r["workload"],r["layout"],r["group"])==(work,layout,group)),None)
                if not x:
                    continue
                value=x["drafts_per_commit"]
                pos=j*3+i
                ax.barh(pos,value,color=["#6B7787","#6489D0"][i],height=.75)
                ax.text(value+.13,pos,f"n={x['n']}",va="center",fontsize=9)
        ax.set_title("1K / 512" if work=="w4" else "Natural output length")
        ax.set_xlabel("Proposed drafts per committed token")
        ax.set_xlim(0, max(x["drafts_per_commit"] for x in bins)+1.6)
    axes[0].set_yticks([0,1,3,4,6,7],["Low · Agg","Low · P/DV","Medium · Agg","Medium · P/DV",
                                      "High · Agg","High · P/DV"])
    axes[0].invert_yaxis()
    fig.suptitle("DFlash K15: realized acceptance strata are descriptive")
    save(fig,directory,"fig7c_acceptance_bands")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"savefig.facecolor":"white"})
    r=json.loads(a.analysis.read_text())
    schematic(a.out)
    breakdown(r,a.out)
    host_breakdown(a.root,r,a.out)
    interference(a.root,a.out)
    six_cases(a.cases,a.out)
    comparison(r,a.out)
    acceptance(r,a.out)
    acceptance_bands(r,a.out)


if __name__=="__main__":
    main()
