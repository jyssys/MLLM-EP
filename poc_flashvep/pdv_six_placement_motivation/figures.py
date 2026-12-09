"""Generate publication-size vector PDF and PNG from the same six-case CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .analyze import PLACEMENTS, REQUESTS


COLORS = ("#76818e","#bd6e28","#24867b","#386caf")


def panel(ax, case, target, rows, key, unit):
    lookup={r["placement"]:r for r in rows if int(r["case"])==case and r["comparison"]=="primary"}
    available=[r for r in lookup.values() if r[key]]
    maximum=max((float(r[key]) for r in available),default=1.)
    if maximum<=0:
        maximum=1.
    for i, (label,color) in enumerate(zip(PLACEMENTS.values(),COLORS,strict=True)):
        r=lookup.get(label)
        if not r or not r[key]:
            ax.text(i,maximum*.04,"Not measured",ha="center",va="bottom",fontsize=8,color="#586675")
            continue
        x=float(r[key])
        incomplete=int(r["offered"])!=int(r["verified"])
        invalid=r["warm_and_jit_qualified"]!="True"
        ax.bar(i,x,width=.64,color="#d5d8dc" if invalid else color,zorder=3,
               edgecolor="#293545" if incomplete else "none",linewidth=.7,hatch="//" if incomplete else None)
        value=f"{x:,.1f}" if x>=100 else f"{x:.2f}"
        badge = (f"\n{r['verified']}/{r['offered']} verified" if incomplete else "")+("\nWarm/JIT failed" if invalid else "")
        ax.text(i,x+maximum*.045,value+badge,ha="center",va="bottom",fontsize=8,linespacing=1.15)
    ax.set_title(f"{case}. {target}",loc="left",fontweight="medium",fontsize=12,pad=23)
    if available:
        r=available[0]
        search=("BoN" if r["algorithm"]=="bon" else "Beam")+r["beam_or_n"]
        if r["algorithm"]=="beam":
            search+=" / K"+r["verifier_interval"]
        source=("THINKPRM-1.5B" if r["verifier"]=="think" else
                ("MULTIHIERTT" if "long_" in r["dataset"] else "MATH"))
        ax.text(0,1.022,f"{source}  ·  {search}  ·  {float(r['requested_qps']):g} req/s  ·  N{r['offered']}",
                fontsize=8.5,color="#46576b",transform=ax.transAxes)
    ax.set_ylabel(unit)
    ax.set_xticks(range(4),list(PLACEMENTS.values()))
    ax.tick_params(axis="x",length=0,pad=5)
    ax.set_xlim(-.56,3.56)
    ax.set_ylim(0,maximum*1.36)
    ax.yaxis.grid(True,linewidth=.6,alpha=.23,zorder=0)
    ax.spines[["right","top"]].set_visible(False)
    for spine in ("bottom","left"):
        ax.spines[spine].set_color("#8894a0")


def make(csv_path,out):
    with csv_path.open() as f:
        rows=list(csv.DictReader(f))
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42})
    for stem, key, title, unit in (
        ("ttft_p95","ttft_p95_ms","TTFT p95 across six 2-GPU motivation cases","TTFT p95 (ms)"),
        ("tpot_p95","tpot_p95_ms","TPOT p95 across six 2-GPU motivation cases","TPOT p95 (ms/token)"),
    ):
        fig,axes=plt.subplots(3,2,figsize=(12.4,10.7))
        fig.subplots_adjust(top=.875,bottom=.111,left=.085,right=.977,hspace=.60,wspace=.31)
        fig.text(.085,.956,title,fontsize=19,weight="medium")
        fig.text(.085,.926,"Native online serving  ·  Matched offers within each panel  ·  Independent panel scales",
                 fontsize=11,color="#46576b")
        for ax,(case,target,*_) in zip(axes.flat,REQUESTS,strict=True):
            panel(ax,case,target+" target",rows,key,unit)
        fig.text(.085,.060,"Bars report internal candidate latency for completed requests, not user-visible streaming latency.",
                 fontsize=9,color="#46576b")
        fig.text(.085,.039,"Hatching marks incomplete verification; unqualified warm-up/JIT is labeled. Counts are verified/offered.",
                 fontsize=9,color="#46576b")
        fig.savefig(out/(stem+".png"),dpi=210)
        fig.savefig(out/(stem+".pdf"))
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    make(a.csv,a.out)
