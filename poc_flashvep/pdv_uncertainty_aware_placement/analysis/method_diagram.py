"""Render the evaluated policy contrast, not a claim of performance."""

import argparse
from pathlib import Path

from ..evidence_figures import PALETTE, artifact, plt


def render(out):
    fig, ax = plt.subplots(figsize=(12.2,4.1))
    ax.set(xlim=(-.05,1.05),ylim=(0,1.02))
    ax.set_axis_off()
    xs = (.12,.365,.625,.88)
    top = ("Phase demand and\ncalibrated capacity",
           "Rank a limited\nplacement shortlist",
           "Fixed short replay\nfor each candidate",
           "Choose the best\nqualified candidate")
    bottom = ("Joint workload forecast\nD output and V context",
              "Rank the same templates\nunder a GPU-s budget",
              "Observe one continuous run\nExtend or stop as needed",
              "Freeze the decision\nbefore independent test")
    rows = []
    for y, text, mode, color in ((.73,top,"TriInfer-style comparator",PALETTE[0]),
                                 (.40,bottom,"Evaluated adaptive policy",PALETTE[3])):
        ax.text(.005,y+.12,mode,color=color,fontweight="bold",fontsize=11)
        for i,(x, label) in enumerate(zip(xs,text,strict=True)):
            link = i+1
            if link<len(xs):
                ax.annotate("",xy=(xs[link]-.093,y),xytext=(x+.093,y),
                            arrowprops=dict(arrowstyle="->",color=color,lw=1.1))
            ax.text(x,y,label,ha="center",va="center",fontsize=9.1,
                    bbox=dict(boxstyle="round,pad=.53",fc="#f6f8fa",ec=color,lw=1.15))
            rows.append(dict(policy=mode,stage=i+1,label=label.replace("\n"," "),
                             evidence="CONCEPTUAL_EVALUATION_DESIGN"))
    ax.text(xs[2],.16,"Optional release-deficit check\nCompare expected with submitted D/V work",
            ha="center",va="center",fontsize=8.8,
            bbox=dict(boxstyle="round,pad=.5",fc="white",ec=PALETTE[1],linestyle="--"))
    ax.annotate("",xy=(xs[2],.31),xytext=(xs[2],.225),
                arrowprops=dict(arrowstyle="->",color=PALETTE[1],ls="--",lw=1.))
    ax.text(.5,.021,"Same model, search budget and physical GPUs within each comparison. Diagram only.",
            ha="center",fontsize=9,color="#555b62")
    rows.append(dict(policy="Hidden Demand ablation",stage=3,
        label="Optional release-deficit check",evidence="CONCEPTUAL_EVALUATION_DESIGN"))
    artifact(out,"14_method_design_contrast",fig,rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    render(a.out)


if __name__=="__main__":
    main()
