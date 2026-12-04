"""Reproduce static scientific figures from measured raw evidence."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def gz(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def load(path):
    return json.loads(path.read_text())


def save(fig,folder,name,rows=None):
    fig.tight_layout()
    for fmt in ("png","pdf"):
        fig.savefig(folder/f"{name}.{fmt}",dpi=170)
    plt.close(fig)
    if rows:
        with (folder/f"{name}.csv").open("w") as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def capacity(evidence,out):
    fig,axes=plt.subplots(1,2,figsize=(9.8,3.0))
    rows=[]
    for model,name in (("8B","dense"),("30B-A3B","moe")):
        stats=sorted((gz(x)["summary"] for x in (evidence/f"native_{name}16k_screen").glob("fixed*.json.gz")),
                     key=lambda s:s["offered_qps_realized"])
        x=[j["offered_qps_realized"] for j in stats]
        axes[0].plot(x,[j["ttft_ms"]["p95"]/1000 for j in stats],"-o",label=model)
        axes[1].plot(x,[j["tbt_ms"]["p99"] for j in stats],"-o",label=model)
        for q,j in zip(x,stats,strict=True):
            rows.append(dict(model=model,offered_qps=q,ttft_p95_ms=j["ttft_ms"]["p95"],
                             tbt_p99_ms=j["tbt_ms"]["p99"],decode_pass=j["decode_pass"],n=j["offered"]))
    for ax,label in zip(axes,("TTFT p95 (s)","TBT p99 (ms)"),strict=True):
        ax.set(xlabel="Offered requests/s",ylabel=label)
        ax.legend(loc="best")
    fig.suptitle("Native PD, 16,384 prompt / 16 output, screening")
    save(fig,out,"native_pd_capacity",rows)


def timeline(evidence,out):
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.4))
    models=(("8B 16K","diag_profile_dense16k"),
            ("30B-A3B 16K","profile_moe16k_graph_nodes32"),
            ("30B-A3B 32K","profile_moe32k_graph_nodes32"))
    for i,(model,folder) in enumerate(models):
        path=evidence/folder/"graph_inclusive_bounds.json"
        if not path.is_file():
            continue
        summary=load(path)
        label=f"{model} ({'eligible' if summary['observer_eligible'] else 'diagnostic'})"
        for j,role in enumerate(("p","d")):
            d=summary["device"][role]
            lo,hi=d["standalone_kernel_lower"],d["kernel_plus_graph_enclosure_upper"]
            axes[0].bar(i+(j-.5)*.25,100*lo,width=.23,label=role.upper() if i==0 else None)
            axes[0].vlines(i+(j-.5)*.25,100*lo,100*hi,colors="black",lw=2)
            rows.append(dict(model=model,role=role,kernel_lower=lo,kernel_graph_upper=hi,
                             eligible=summary["observer_eligible"]))
        raw=path.with_suffix(".csv")
        with (raw.open() if raw.is_file() else gzip.open(str(raw)+".gz","rt")) as stream:
            idle=sorted(float(z["end_ms"])-float(z["start_ms"]) for z in csv.DictReader(stream)
                        if z["state"]=="d_quiet")
        axes[1].plot(idle,[100*(k+1)/len(idle) for k in range(len(idle))],label=label)
    axes[0].set_xticks(range(len(models)),[k for k,_ in models])
    axes[0].set(ylabel="Activity (%)",title="Diagnostic kernel / graph bounds")
    axes[0].legend()
    axes[1].set(xlabel="Observed no-inflight window (ms)",ylabel="Windows (%)",title="Not a future admission bound")
    axes[1].legend()
    save(fig,out,"gpu_activity_and_d_quiet",rows)


def matrix(evidence,out):
    final=evidence/"online_matrix_final.json"
    for i,group in enumerate(load(final if final.is_file() else evidence/"online_matrix.json")):
        design=group["start_mean"]
        if not design:
            continue
        fig,axes=plt.subplots(1,3,figsize=(12.3,3.5))
        names=list(design)
        rows=[]
        for ax,key,label in zip(axes,("p95_ttft_ms","p99_tbt_ms","joint_req_s"),
                               ("TTFT p95 (ms)","TBT p99 (ms)","Joint goodput (req/s)"),strict=True):
            y=[design[n][key] for n in names]
            ax.bar(range(len(names)),y,color=["#426b8a","#76a5af","#ea9951","#568f6d"][:len(names)])
            ax.set_xticks(range(len(names)),[f"{n}\nN={design[n]['starts']}" for n in names],
                          rotation=22,ha="right",fontsize=7)
            ax.set(ylabel=label)
        for arm,s in design.items():
            rows.append(dict(arm=arm,**s))
        fig.suptitle(group["title"])
        save(fig,out,f"online_matrix_{i:02}",rows)


def quality(evidence,out):
    rows=[]
    for f in sorted((evidence/"quality_cal").glob("scale*.json.gz")):
        data=gz(f)["data"]
        ref={r["id"]:r["f1"] for r in data[0]["rows"]}
        for arm in data[1:]:
            c=arm["config"]
            measured=arm["rows"]
            rows.append(dict(arm=c["arm"],n=len(measured),method=c["method"],keep=c["keep"],
                             layers=round(36*c["skip"]),schedule=c["schedule"],
                             delta_pp=100*mean(r["f1"]-ref[r["id"]] for r in measured)))
    if not rows:
        return
    fig,ax=plt.subplots(figsize=(7.6,4.0))
    keeps=sorted(set(r["keep"] for r in rows))
    counts=sorted(set(r["layers"] for r in rows))
    grid=np.full((len(counts),len(keeps)),np.nan)
    for r in rows:
        if r["schedule"]=="late" and r["method"]=="bm25":
            grid[counts.index(r["layers"]),keeps.index(r["keep"])]=r["delta_pp"]
    im=ax.imshow(grid,aspect="auto",cmap="RdBu",vmin=-3,vmax=3)
    ax.set_xticks(range(len(keeps)),[round(k*100) for k in keeps])
    ax.set_yticks(range(len(counts)),counts)
    ax.set(xlabel="Nominal protected context rows (%)",ylabel="Late FFN layers",
           title="Offline calibration, unmeasured cells blank")
    for j,k in zip(*np.where(~np.isnan(grid)),strict=True):
        ax.text(k,j,f"{grid[j,k]:+.1f}",ha="center",va="center",fontsize=8)
    fig.colorbar(im,label="Paired F1 change (percentage points)")
    save(fig,out,"salience_ratio_and_layer_quality",rows)

    rows=[]
    for f in sorted((evidence/"quality_estimator").glob("held192*.json.gz")):
        for a in gz(f)["data"]:
            rs=a["rows"]
            if not rs:
                continue
            rows.append(dict(draft=f.stem,arm=a["config"]["arm"],n=len(rs),
                             score=100*mean(r["f1"] for r in rs),
                             estimator_ms=mean(r["draft_score_wall_ms"]+r["selection_ms"] for r in rs)))
    if rows:
        fig,ax=plt.subplots(figsize=(7,3.8))
        for r in rows:
            ax.scatter(r["estimator_ms"],r["score"])
            if r["estimator_ms"]>0:
                ax.annotate(r["arm"].replace("_k50_late9",""),(r["estimator_ms"],r["score"]),fontsize=7)
        ax.set(xlabel="Offline salience cost (ms/request)",ylabel="Held192 F1 (%)",
               title="BM25 versus 0.6B and 1.7B look-ahead")
        save(fig,out,"offline_estimator_cost_quality",rows)


def replay(evidence,out):
    f=evidence/"graph_fixed_natural192"/"combined_out0_scale0.7.json.gz"
    if not f.is_file():
        return
    exp=gz(f)
    rows=[]
    colors={"P enclosure":"#476b8d","D decode enclosure":"#75a398","D background RPC":"#e38c47"}
    fig,ax=plt.subplots(figsize=(10.8,4.4))
    for i,r in enumerate(exp["rows"][:14]):
        p=r.get("p_phase",{})
        d=r["lanes"][0] if r["lanes"] else {}
        segments=[]
        if "ready" in p:
            segments.append(("P enclosure",p["submit"],p["ready"]))
        if "d_submit" in d:
            segments.append(("D decode enclosure",d["d_submit"],r["done"]))
        segments.extend(("D background RPC",v["start"],v["end"]) for v in r["background"] if "end" in v)
        for kind,l,h in segments:
            x=l-exp["zero"]
            ax.broken_barh([(x,h-l)],(i-.34,.65),facecolors=colors[kind])
            rows.append(dict(request=r["id"],kind=kind,start_s=x,end_s=h-exp["zero"],
                             cached_prefix=r.get("reused_d_tokens",0)))
    for kind,c in colors.items():
        ax.plot([],[],color=c,lw=6,label=kind)
    ax.set(xlabel="Seconds from first offered arrival",ylabel="Request order (first 14)",title="Measured continuous native HTTP sequence")
    ax.legend(loc="lower right")
    save(fig,out,"continuous_resume_timeline",rows)

    rows=[]
    for k,f in ((4096,"ahead_q46_live"),(512,"ahead_q46_resident512"),(1024,"ahead_q46_resident1024")):
        x=gz(evidence/"bidi_quantum128"/f"{f}.json.gz")
        rows.append(dict(prefix_target=k,n=x["summary"]["offered"],
                         actual_reusers=sum(r.get("reused_d_tokens",0)>0 for r in x["rows"]),
                         total_reused_tokens=sum(r.get("reused_d_tokens",0) for r in x["rows"]),
                         completed_resumes=sum(e.get("resume_reused_tokens",0)>0 for e in x["background"]),
                         cancelled=sum(e.get("cancelled_on_p_claim",False) for e in x["background"])))
    fig,axes=plt.subplots(1,2,figsize=(8.7,3.0))
    labels=[str(r["prefix_target"]) for r in rows]
    axes[0].bar(labels,[r["total_reused_tokens"] for r in rows])
    axes[1].bar(labels,[r["cancelled"] for r in rows],label="Cancelled")
    axes[1].bar(labels,[r["completed_resumes"] for r in rows],
                bottom=[r["cancelled"] for r in rows],label="Completed")
    axes[0].set(xlabel="Target prefix (tokens)",ylabel="Actual confirmed reuse (tokens)")
    axes[1].set(xlabel="Target prefix (tokens)",ylabel="Second checkpoints")
    axes[1].legend()
    save(fig,out,"d_prefix_reuse_by_checkpoint",rows)


def workload_accounting(evidence,out):
    path=evidence/"graph_fixed_methods_s1"/"delivery_analysis.json"
    if not path.is_file():
        return
    rows=[]
    for arm in load(path):
        src=Path(arm["source"])
        title="stock" if "stock" in src.parent.name else src.name.split("_")[0]
        deltas=arm["nixl_prometheus_deltas"]
        suffix=":vllm:nixl_bytes_transferred_sum"
        rows.append(dict(arm=title,p_to_d_gib=deltas.get("d"+suffix,0)/2**30,
                         d_to_p_gib=deltas.get("p"+suffix,0)/2**30,
                         d_host_no_inflight_ms=arm["d_no_inflight_ms"],
                         d_background_enclosure_ms=arm["background_inside_d_host_quiet_ms"]))
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.5))
    x=[r["arm"] for r in rows]
    forward=[r["p_to_d_gib"] for r in rows]
    axes[0].bar(x,forward,label="P → D")
    axes[0].bar(x,[r["d_to_p_gib"] for r in rows],bottom=forward,label="D → P")
    axes[0].set(ylabel="NIXL bytes read (GiB)",title="Measured receiver counters")
    axes[0].legend()
    axes[1].bar(x,[r["d_host_no_inflight_ms"]/1000 for r in rows],label="No D RPC in flight")
    axes[1].bar(x,[r["d_background_enclosure_ms"]/1000 for r in rows],label="Background overlap")
    axes[1].set(ylabel="Seconds",title="Host envelopes, not GPU utilization")
    axes[1].legend()
    save(fig,out,"async_transfer_and_host_overlap",rows)


def natural_frontier(evidence,out):
    path=evidence/"graph_fixed_natural192"
    reference=path/"full_out0_scale0.7.json.gz"
    if not reference.is_file():
        return
    rows=[]
    common=gz(reference)["summary"]
    for arm in ("ml","combined"):
        q=path/f"quality_full_vs_{arm}.json"
        if not q.is_file():
            continue
        metrics=gz(path/f"{arm}_out0_scale0.7.json.gz")["summary"]
        qual=load(q)["total"]
        rows.append(dict(method=arm,n=qual["n"],ttft_ratio=metrics["ttft_ms"]["p95"]/common["ttft_ms"]["p95"],
                         tbt_ratio=metrics["tbt_ms"]["p99"]/common["tbt_ms"]["p99"],
                         quality_delta_pp=100*qual["f1_delta"],quality_ci_lo_pp=100*qual["delta_ci95"][0],
                         quality_ci_hi_pp=100*qual["delta_ci95"][1],
                         absolute_decode_num=metrics["decode_pass"]))
    if not rows:
        return
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.5))
    for r in rows:
        t=r["ttft_ratio"]
        axes[0].scatter(t,r["tbt_ratio"],label=r["method"])
        mid=r["quality_delta_pp"]
        axes[1].errorbar(t,mid,yerr=[[mid-r["quality_ci_lo_pp"]],[r["quality_ci_hi_pp"]-mid]],
                         fmt="o",label=r["method"])
    axes[0].axhline(1.05,ls="--",color="#888888")
    axes[1].axhline(-1,ls="--",color="#888888")
    axes[0].set(xlabel="TTFT p95 ratio",ylabel="TBT p99 ratio",title="Corrected patch, Natural EOS, start 1")
    axes[1].set(xlabel="TTFT p95 ratio",ylabel="Paired F1 change (pp)",title="Quality non-inferiority limit")
    axes[0].legend()
    save(fig,out,"natural_quality_and_decode_frontier",rows)


def executed_work(evidence,out):
    path=evidence/"graph_fixed_natural192_prefix512"
    names=("full","combined")
    if not all((path/f"work_{name}.json").is_file() for name in names):
        return
    rows=[]
    for name in names:
        counts=load(path/f"work_{name}.json")["totals"]
        rows.append(dict(arm=name,reference_flops=counts["full_reference_flops"],
                         p_structural_flops=counts["p_flops"],
                         d_extra_structural_flops=counts.get("d_background_flops",0),
                         omitted_p_ffn_rows_x_layers=counts["p_omitted_ffn_rows"],
                         omitted_d_ffn_rows_x_layers=counts.get("d_background_omitted_ffn_rows",0),
                         d_unretained_rows=counts.get("d_unretained_forward_rows",0)))
    fig,ax=plt.subplots(figsize=(7.3,3.4))
    p=[r["p_structural_flops"]/r["reference_flops"]*100 for r in rows]
    d=[r["d_extra_structural_flops"]/r["reference_flops"]*100 for r in rows]
    ax.bar(names,p,label="P")
    ax.bar(names,d,bottom=p,label="D optional")
    ax.set(ylabel="Structural FLOP (% of full prefill)",
           title="Corrected build, native worker rows (diagnostic)")
    ax.legend()
    save(fig,out,"observed_rows_structural_work",rows)


def decode_context(evidence,out):
    path=evidence/"graph_fixed_natural192"/"delivery_analysis.json"
    if not path.is_file():
        return
    raw=load(path)
    names=[Path(x["source"]).name.split("_")[0] for x in raw]
    phases=("background_rpc","other_d_submit","neither")
    rows=[dict(arm=name,**d) for name,x in zip(names,raw,strict=True)
          for d in x["positive_tbt_host_context"]]
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.4))
    bottom=np.zeros(len(raw))
    for phase in phases:
        n=[sum(d["at_or_above_arm_p99"] for d in x["positive_tbt_host_context"]
               if d["overlap"]==phase) for x in raw]
        axes[0].bar(names,n,bottom=bottom,label=phase)
        bottom+=n
    axes[0].set(ylabel="Gaps at or above own p99",title="Observed host overlap (not causal)")
    axes[0].legend(fontsize=7)
    pos=np.arange(len(raw))
    for i,(key,label) in enumerate((("first_to_second","First-to-second"),
                                     ("later_positive_gaps","Later positive"))):
        axes[1].bar(pos+(i-.5)*.34,[x[key]["p99"] for x in raw],width=.30,label=label)
    axes[1].set_xticks(pos,names)
    axes[1].set(ylabel="Client gap p99 (ms)",title="Corrected Natural Held192, start 1")
    axes[1].legend(fontsize=7)
    save(fig,out,"natural_decode_gap_context",rows)


def long_reuse(evidence,out):
    modes=("publish128","publish1024")
    paths=[evidence/f"graph_fixed_sustain256_{m}"/"combined_out16_scale1.json.gz" for m in modes]
    if not all(path.is_file() for path in paths):
        return
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.2))
    for mode,path in zip(modes,paths,strict=True):
        receipt=gz(path)
        values=receipt["rows"]
        groups=[values[i:i+32] for i in range(0,len(values),32)]
        band=[]
        for i,subset in enumerate(groups):
            band.append(dict(arm=mode,first_request=32*i+1,last_request=32*i+len(subset),
                             offered=len(subset),
                             reusers=sum(r.get("reused_d_tokens",0)>0 for r in subset),
                             reused_tokens=sum(r.get("reused_d_tokens",0) for r in subset),
                             last_run_orphan_tokens=receipt["orphan_tokens"]))
        rows.extend(band)
        for ax,key in zip(axes,("reusers","reused_tokens"),strict=True):
            ax.plot([r["last_request"] for r in band],[r[key] for r in band],"-o",label=mode)
    axes[0].set(xlabel="Offered order (32-request blocks)",ylabel="Requests reusing Native KV")
    axes[1].set(xlabel="Offered order (32-request blocks)",ylabel="Reused prefix tokens")
    axes[1].legend()
    fig.suptitle("Early checkpoint vs one resident final publication")
    save(fig,out,"finite_256_prefix_reuse",rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for group in (capacity,timeline,matrix,quality,replay,workload_accounting,natural_frontier,
                  executed_work,decode_context,long_reuse):
        group(a.evidence,a.out)


if __name__=="__main__":
    main()
