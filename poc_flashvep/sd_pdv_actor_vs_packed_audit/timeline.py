"""Draw matched kernel intervals without treating a gap as DMA."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    data=json.loads(a.evidence.read_bytes())["timelines"]
    if "actor_peer_packed" in data:
        panels=list(data["actor_peer_packed"]["arms"].items())
    else:
        panels=[x for key in ("actor_packed","peer_packed") if key in data for x in data[key]["arms"].items()]
    if not panels:
        raise ValueError("No exact prompt, position and batch-signature matches")
    palette=dict(verify="#E68432",draft="#369160",gap="#D45552",peer="#791C27",common="#A5ADB6")
    titles=dict(actor="Naive Actor PV/D",peer="Actor PV/D + Peer Copy",packed="Optimized Packed Graph PV/D")
    labels=dict(verify="Verify kernels",draft="Draft kernels",gap="Raw boundary",peer="Resolved device copy",
                common="Other linked GPU work")
    lane=dict(verify=2,draft=1,gap=0,peer=0,common=0)
    fig,axes=plt.subplots(len(panels),1,figsize=(10,1.65*len(panels)+1.35),sharex=True,squeeze=False)
    for ax,(label,row) in zip(axes[:,0],panels,strict=True):
        _,_,ds,de,nv=row["points_ms"]
        ax.set_title(titles[label]+f"   ·   Raw gaps: {ds:.3f} + {nv-de:.3f} ms",loc="left",fontsize=10)
        for kind in ("verify","draft","gap","common","peer"):
            spans=row["spans"][kind]
            y=lane[kind]
            if spans:
                ax.broken_barh([(x,z-x) for x,z in spans],(y-.20,.4),facecolor=palette[kind])
        ax.set_ylim(-.48,2.54)
        ax.set_yticks([2,1,0],["PV GPU","Draft GPU","Boundary"])
        ax.axvline(0,color="#283748",lw=.65,ls="--")
        ax.grid(axis="x",color="#DDE3E9",lw=.5)
        ax.spines[["top","right"]].set_visible(False)
    axes[-1,0].set_xlabel("Time relative to Verify completion (ms)")
    fig.suptitle("Matched speculative rounds from GPU activity records",fontsize=14,weight="bold",y=.985)
    fig.legend(handles=[Patch(color=palette[k],label=labels[k]) for k in palette],
               ncol=5,frameon=False,loc="lower center",bbox_to_anchor=(.5,.035),fontsize=8)
    fig.text(.5,.02,"Red is the interval between stage kernels, not DMA time. Unresolved actor copies are not drawn.",
             ha="center",fontsize=8,color="#4F5B65")
    fig.subplots_adjust(left=.105,right=.98,top=.91,bottom=.20,hspace=.55)
    for suffix in ("pdf","png"):
        fig.savefig(a.out.with_suffix("."+suffix),dpi=200,bbox_inches="tight")


if __name__=="__main__":
    main()
