"""Plot Native as-of backlog from one specified, completed held-out start."""

import argparse
import gzip
import json
from pathlib import Path

from ...pdv_capacity_aware_placement.optimizer import save, sha
from ..evidence_figures import PALETTE, artifact, axis, plt, read


LAYOUTS={"agg2":"Agg DP2","agg3":"Agg DP3","agg4":"Agg DP4",
         "gen_v":"PD/V","p_dv":"P/DV","pv_d":"PV/D","h2v1":"2PD/1V",
         "h1v2":"1PD/2V","h3v1":"3PD/1V","h2v2":"2PD/2V","full":"Full PDV"}


def capture(root, cell):
    if cell["missing_layouts"]:
        raise ValueError("Use a complete registered comparison.")
    rows=[]
    for name,r in cell["metrics"].items():
        src=(root/r["source"]).resolve()
        if not src.is_relative_to(root.resolve()) or sha(src)!=r["sha256"]:
            raise ValueError("Native trace and locked evaluation do not match.")
        with gzip.open(src,"rt") as f:
            p=json.load(f).get("profile_receipt")
        if not p or p["config"]["mode"]!="record":
            raise ValueError("Use Native checkpoints collected during the original continuation.")
        for cut in p["checkpoints"]:
            count=cut["matured"]
            valid=cut["on_time_matured"]
            rows.append(dict(experiment=cell["experiment"],layout=name,
                runtime_qualified=r["qualified_warm"],qps=cell["qps"],raw_sha256=r["sha256"],
                offered=cut["offered"],elapsed_s=cut["cut_s"],matured=count,on_time_matured=valid,
                maturity_pass_fraction=valid/count if count else None,
                user_pending=cut["outstanding"], d_pending_rpc=cut["d_outstanding"],
                v_pending_rpc=cut["v_outstanding"],d_submitted=cut["d_submitted"],
                v_submitted=cut["v_submitted"]))
    return rows


def render(out, cell, rows):
    fig, axes=plt.subplots(1,3,figsize=(12.2,3.9))
    keys=("d_pending_rpc","v_pending_rpc","maturity_pass_fraction")
    titles=("Outstanding D RPCs","Outstanding V RPCs","Matured deadline completion")
    subtitles=("D RPCs","V RPCs","On-time fraction among elapsed deadlines")
    for i,(layout,r) in enumerate(cell["metrics"].items()):
        data=[a for a in rows if a["layout"]==layout]
        clean=r["qualified_warm"]
        for ax,k,title,y in zip(axes,keys,titles,subtitles,strict=True):
            known=[a for a in data if a[k] is not None]
            ax.plot([a["offered"] for a in known],[a[k] for a in known],
                color=PALETTE[i%len(PALETTE)],ls="-" if clean else "--",marker="o",
                label=LAYOUTS.get(layout,layout)+("" if clean else " (diagnostic)"))
            axis(ax,title,y,"User requests already offered")
    axes[0].legend(frameon=False,fontsize=8)
    axes[2].axhline(.9,color="#666666",ls=":",lw=1,label="90% target")
    axes[2].legend(handles=axes[2].lines[-1:],frameon=False,fontsize=8,loc="lower left")
    fig.suptitle(f"Native as-of observations · {cell['pair'].upper()} · "
                 f"{len(cell['gpus'])} GPUs · {cell['qps']:.2f} req/s",fontsize=11)
    artifact(out,"17_locked_sustained_"+cell["experiment"],fig,rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","heldout","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--experiment",required=True)
    a=parser.parse_args()
    receipt=read(a.heldout)
    if receipt["scope"]!="MEASURED_NATIVE_HELD_OUT":
        parser.error("Use a lock-validated Native result.")
    cases=[c for c in receipt["cells"] if c["experiment"]==a.experiment]
    if len(cases)!=1:
        parser.error("Exactly one registered, measured experiment must match.")
    cell=cases[0]
    rows=capture(a.root,cell)
    if not rows:
        parser.error("There are no recorded Native observations.")
    a.out.mkdir(parents=True,exist_ok=True)
    render(a.out,cell,rows)
    save(a.out/("17_"+cell["experiment"]+"_sources.json"),dict(
        scope="NATIVE_AS_OF_OBSERVED_CLIENT_BACKLOG",heldout_sha256=sha(a.heldout),
        trace_sha256={k:r["sha256"] for k,r in cell["metrics"].items()},
        generator_sha256=sha(Path(__file__)),
        caveat="RPCs are client work in progress, not GPU activity. Each deadline ratio "
               "uses only requests whose deadline elapsed at that cutoff. Runtime-diagnostic "
               "arms are shown as diagnostic, not causal placement comparisons."))


if __name__=="__main__":
    main()
