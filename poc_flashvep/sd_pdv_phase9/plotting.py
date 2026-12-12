"""Render English figures from recorded runs and stamped scheduler events."""

import argparse
from collections import defaultdict
import csv
from itertools import cycle
import json
from pathlib import Path
from shutil import copy2
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from ..sd_pdv_phase7.common import read
from ..sd_pdv_phase7.plotting import save


P = "#6489D0"
V = "#D99A3B"
D = "#299C83"
REMOTE = "#CE4B54"
GRAY = "#778091"
COLORS = (P, D, V, REMOTE, GRAY, "#7958A7")


def table(path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    return []


def number(row, key):
    try:
        v=float(row[key])
        return v if np.isfinite(v) else None
    except (KeyError,ValueError,TypeError):
        return None


def empty(ax, note="No qualified measurement for this comparison"):
    ax.set_axis_off()
    ax.text(.5,.5,note,va="center",ha="center",wrap=True,transform=ax.transAxes,color=GRAY)


def aggregate(rows, field):
    v=[x for r in rows if (x := number(r,field)) is not None]
    return median(v) if v else None


def by_run(table, run, qps=6.4, layout="2pv_1d"):
    return [r for r in table if r.get("run")==run and r.get("layout")==layout
            and number(r,"qps")==qps]


def interactive_budget(out, decisions):
    rows = []
    for r in decisions:
        if (r.get("run") not in {"dev_natural_sass", "dev_natural_aggregate",
                                "dev_pv_sass_p8192", "dev_pv_aggregate_p8192"}
                or number(r,"qps")!=6.4 or r.get("role")=="p"):
            continue
        rows.append([f"{r['layout']} / {r['policy']} / GPU {r['gpu']}",
                     number(r,"seconds_from_first_arrival"),number(r,"cap"),
                     number(r,"prompt_rows"),number(r,"scheduled_proposal_rows"),
                     number(r,"shadow_aggregate_prefill_cap")])
    data=json.dumps(rows,separators=(",",":")).replace("<","\\u003c")
    template = """<!doctype html>
<title>Sampled prefill admission</title>
<meta charset="utf-8">
<style>
body{font:16px system-ui;margin:2rem;max-width:1080px;color:#243347}
canvas{max-width:100%;height:auto;border:1px solid #dbdee5}
label,select{margin-bottom:1rem}output{font:15px monospace}
</style>
<h1>Sampled prefill admission</h1>
<p>DFlash K15, 3 GPUs, 6.4 requests/s. Development only. The dots represent
  host scheduler decisions and do not show GPU kernel execution.</p>
<label>Worker and policy <select id="series"></select></label>
<p><span style="color:#6489d0">● Chosen cap</span> ·
  <span style="color:#299c83">● Scheduled prompt positions</span> ·
  <span style="color:#d99a3b">● S5 cap on the same S6 state (not executed)</span></p>
<canvas id="chart" width="960" height="370"></canvas>
<p><output id="point">Hover to inspect the nearest sampled iteration.</output></p>
<script>
const rows = __DATA__;
const sel = document.getElementById("series"), chart = document.getElementById("chart"),
      msg = document.getElementById("point"), ctx = chart.getContext("2d");
const margin = 50, width = chart.width-2*margin, height = chart.height-2*margin;
let view = [], limit = 1, scale = 8192;
for (const key of [...new Set(rows.map(r=>r[0]))].sort()) sel.add(new Option(key,key));
function draw() {
  view=rows.filter(r=>r[0]===sel.value).sort((a,b)=>a[1]-b[1]);
  limit=Math.max(1,...view.map(r=>r[1]));
  scale=Math.max(8192,...view.map(r=>r[2]));
  ctx.clearRect(0,0,chart.width,chart.height);
  ctx.fillStyle="#243347"; ctx.font="13px system-ui";
  if(!view.length) { ctx.fillText("No sampled iterations",margin,margin); return; }
  const x=t=>margin+t*width/limit, y=v=>margin+height*(1-v/scale);
  ctx.strokeStyle="#d7dce6";
  for(let i=0;i<=4;i++){
    const a=y(scale*i/4), b=x(limit*i/4);
    ctx.fillStyle="#243347"; ctx.fillText((scale*i/4).toFixed(0),5,a+4);
    ctx.fillText((limit*i/4).toFixed(1),b-12,margin+height+20);
    ctx.beginPath(); ctx.moveTo(margin,a); ctx.lineTo(margin+width,a); ctx.stroke();
  }
  ctx.fillText("Seconds since the first scheduled arrival",margin,chart.height-10);
  ctx.fillText("Token positions",5,22);
  for(const r of view){
    for(const [i,c,j] of [[2,"#6489D0",0],[3,"#299C83",1],[5,"#D99A3B",3]]){
      if(r[i]===null) continue;
      ctx.fillStyle=c; ctx.beginPath(); ctx.arc(x(r[1])+j,y(r[i]),2.6,0,Math.PI*2); ctx.fill();
    }
  }
}
sel.addEventListener("change",draw);
chart.addEventListener("mousemove",e=>{
  if(!view.length) return;
  const b=chart.getBoundingClientRect(), t=((e.clientX-b.left)*chart.width/b.width-margin)*limit/width;
  const r=view.reduce((a,b)=>Math.abs(a[1]-t)<Math.abs(b[1]-t)?a:b);
  msg.textContent=r[1].toFixed(3)+" s | cap: "+r[2]+" | prompt: "+r[3]+
    " | proposals: "+r[4]+" | S5 shadow: "+(r[5]??"unmeasured");
});
draw();
</script>
"""
    (out/"08_adaptive_budget.html").write_text(template.replace("__DATA__",data),
                                               encoding="utf-8")


def prior_figures(out, previous):
    composite = previous/"figures"/"19_motivation_composite"
    for suffix in (".png",".pdf",".caption.txt"):
        copy2(str(composite)+suffix,out/("01_phase8_motivation_composite"+suffix))
    d=read(previous/"results.json")
    use=[r for r in d["estimates"] if r["run"] in (
          "confirm_bridge_1k1024_r2","dflash_k15_32k64_initial_only_bi")]
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for ax,r in zip(axes,use):
        vals=[r["kv_exposed_ms_mean"],r["dv_remote_noncompute_boundary_ms_mean"],
              r["remote_dv_identified_net_separation_overhead_ms_mean"]]
        ax.bar(range(len(vals)),vals,color=(P,REMOTE,V))
        ax.set_xticks(range(3),["Initial KV", "D/V boundary","Identified remote"],rotation=13)
        ax.set(ylabel="Mean per request (ms)",
               title=f"{r['input_tokens']//1024}K/{r['output_tokens']} · {r['qps']:g} requests/s")
    if not use:
        for ax in axes:
            empty(ax)
    fig.suptitle("Initial KV handoff and recurrent D/V transitions")
    save(fig,out,"05_local_remote_accounting","Reuse the qualified Phase VIII pairs. "
         "Identified remote work is a subset of the extended observation. "
         "The observed recurrent boundary is not pure communication or a causal gap estimate.")


def mixed_figures(out, cohorts, batches, predictions):
    reference="dev_pv_native_p8192"
    series=(("Default",reference),("Prefill cap 2,048","dev_pv_prefill_p2048"))
    fig,axes=plt.subplots(1,2,figsize=(10.,3.8),layout="constrained")
    for ax,(title,run) in zip(axes,series,strict=True):
        rows=by_run(batches,run)
        for kind,c in (("generation",V),("mixed",REMOTE),("prefill",P)):
            values=[(float(r["prompt_rows"]), g) for r in rows if r["kind"]==kind
                    and (g := number(r,"max_engine_commit_gap_ms")) is not None]
            if values:
                ax.scatter(*zip(*values),s=12,alpha=.45,color=c,label=kind)
        if ax.collections:
            ax.set(xlabel="Prompt positions in the batch",ylabel="Largest linked engine gap (ms)",title=title)
            ax.legend(frameon=False,fontsize=8)
        else:
            empty(ax)
    fig.suptitle("Mixed execution and streaming gaps in Graph PV/D")
    save(fig,out,"02_mixed_pv_streaming","Development trace, DFlash K15, 3 GPUs, 6.4 requests/s. "
         "An engine commit gap is not a client emission gap. The scatter does not isolate an effect.")

    compare=(("Global 8,192", "dev_pv_native_p8192"),
             ("Global 4,096", "dev_pv_follow_native_p4096_v0"),
             ("Global 8,192\nPrefill 4,096", "dev_pv_prefill_p4096"),
             ("Global 8,192\nPrefill 2,048", "dev_pv_prefill_p2048"))
    fig,aa=plt.subplots(1,2,figsize=(9.6,4.3),layout="constrained")
    for ax,key,title in (
        (aa[0],"slo_goodput","SLO goodput (requests/s)"),
        (aa[1],"request_burst_p95_ms_p95","Per-request positive burst-gap p95 (ms)"),
    ):
        positions=[(i,y) for i,(_,run) in enumerate(compare)
                   if (y:=aggregate(by_run(cohorts,run),key)) is not None]
        for i,y in positions:
            ax.bar(i,y,color=COLORS[i])
        if not positions:
            empty(ax)
        else:
            ax.set_xticks(range(len(compare)),[k for k,_ in compare],fontsize=8)
            ax.set_ylabel(title)
    fig.suptitle("Global and independent prompt budgets")
    save(fig,out,"03_global_vs_prefill_budget",
         "Actual development execution. DFlash K15, Graph 2PV/1D, 3 GPUs, 6.4 requests/s. "
         "The runs use the same host sampling stride. These short cohorts do not establish sustained capacity.")

    fig,aa=plt.subplots(1,2,figsize=(9.4,3.9),layout="constrained")
    for ax,field,label in ((aa[0],"dispatch_to_result_ms","Dispatch to result (host, ms)"),
                            (aa[1],"forward_cuda_span_ms","Target CUDA stream span (ms)")):
        rows=[r for r in batches if r["layout"]=="2pv_1d" and number(r,"qps")==6.4]
        if field=="dispatch_to_result_ms":
            rows=[r for r in rows if r["run"] in (reference,"dev_pv_prefill_p2048")]
        for kind,c in (("generation",V),("mixed",REMOTE),("prefill",P)):
            values=[(x,y) for r in rows if r["kind"]==kind
                    and (x:=number(r,field)) is not None and (y:=number(r,"max_engine_commit_gap_ms")) is not None]
            if values:
                ax.scatter(*zip(*values),s=11,alpha=.4,color=c,label=kind)
        if ax.collections:
            ax.set(xlabel=label,ylabel="Largest linked engine gap (ms)")
            ax.legend(frameon=False,fontsize=8)
        else:
            empty(ax,"No matched CUDA spans" if field.startswith("forward") else "No linked host samples")
    fig.suptitle("Execution intervals and engine commit gaps")
    save(fig,out,"04_batch_and_gap","Separate host-observed intervals and measured CUDA stream spans. "
         "A stream span can contain gaps and waits. It is not a sum of GPU kernels. "
         "Use the observer receipt to determine whether the CUDA sample is diagnostic.")


def method_figures(out, decisions, requests, predictions):
    interactive_budget(out,decisions)
    fig,ax=plt.subplots(figsize=(10.8,2.15),layout="constrained")
    ax.set_axis_off()
    nodes=[("Past commits\nReady requests",P),("Round cost\nProgress and slack",D),
           ("Order and cap\nAging guard",V),("Native scheduler\nGraph execution",GRAY)]
    for i,(label,c) in enumerate(nodes):
        x=.11+i*.26
        ax.text(x,.58,label,ha="center",va="center",transform=ax.transAxes,fontsize=11,
                bbox={"boxstyle":"round,pad=.65","facecolor":"white","edgecolor":c})
        if i<3:
            ax.annotate("",xy=(x+.178,.58),xytext=(x+.106,.58),xycoords=ax.transAxes,
                        arrowprops={"arrowstyle":"->","color":GRAY,"lw":1.5})
    ax.set_title("The scheduler uses past progress to control the next batch")
    save(fig,out,"06_scheduler_design","Design schematic. The native runtime still executes KV, sampling, and graph operations.")

    current=[r for r in requests if r.get("policy")=="sass" and r.get("run")=="dev_pv_sass_p8192"
             and number(r,"qps")==6.4 and number(r,"slack") is not None]
    ids=defaultdict(list)
    for r in current:
        ids[r["request_hash"]].append(r)
    samples=next((v for k,v in sorted(ids.items(),key=lambda x:(-len(x[1]),x[0])) if len(v)>=3),[])
    fig,aa=plt.subplots(2,1,figsize=(7.8,5.4),sharex=True,layout="constrained")
    if samples:
        t=min(float(r["seconds_from_first_arrival"]) for r in samples)
        x=[float(r["seconds_from_first_arrival"])-t for r in samples]
        for ax,key,unit,c in ((aa[0],"slack","Streaming slack (ms)",REMOTE),
                              (aa[1],"progress","Predicted committed tokens",D)):
            ax.scatter(x,[number(r,key) for r in samples],color=c,s=24)
            ax.set_ylabel(unit)
        aa[1].set_xlabel("Seconds from the first plotted selection")
    else:
        for ax in aa:
            empty(ax,"No repeated sampled request")
    fig.suptitle("Observed scheduler state for one selected request")
    save(fig,out,"07_request_slack_and_progress","Sampled DFlash K15 development execution. "
         "The request has the most sampled selections, irrespective of its slack. No points are imputed.")

    fig,aa=plt.subplots(2,1,figsize=(9.,5.5),sharex=True,layout="constrained")
    for ax,key,unit in ((aa[0],"cap","Chosen prompt cap (positions)"),
                       (aa[1],"prompt_rows","Realized prompt positions")):
        for run,c,label in (("dev_pv_aggregate_p8192",P,"S5 aggregate"),
                            ("dev_pv_sass_p8192",REMOTE,"S6 SASS")):
            records=[r for r in by_run(decisions,run) if r.get("role")=="agg"]
            if records:
                gpu=min(r["gpu"] for r in records)
                records=[r for r in records if r["gpu"]==gpu]
                ax.scatter([float(r["seconds_from_first_arrival"]) for r in records],
                           [number(r,key) for r in records],s=11,alpha=.6,color=c,label=label)
        if ax.collections:
            ax.set_ylabel(unit)
            ax.legend(frameon=False,fontsize=8)
        else:
            empty(ax,"No sampled policy decisions")
    aa[1].set_xlabel("Seconds from the first scheduled arrival")
    fig.suptitle("Adaptive prompt admission during serving")
    save(fig,out,"08_budget_timeline","Each dot is a sampled iteration on the first Target GPU. "
         "S5 and S6 are independent runs. A chosen cap need not be consumed.")

    options=(("Default","dev_pv_native_p8192"),("Prefill cap","dev_pv_prefill_p2048"),
             ("Aggregate","dev_pv_aggregate_p8192"),("SASS","dev_pv_sass_p8192"))
    fig,aa=plt.subplots(1,2,figsize=(9,3.9),layout="constrained")
    for i,(label,run) in enumerate(options):
        rows=by_run(decisions,run)
        if not rows:
            continue
        n=len(rows)
        fraction=sum(float(r["prompt_rows"])>0 and float(r["gen_reqs"])>0 for r in rows)/n
        aa[0].bar(i,100*fraction,color=COLORS[i])
        order=[r["priority_changed_order"] for r in rows
               if r.get("priority_changed_order") in {"True","False"}]
        if order:
            aa[1].bar(i,100*order.count("True")/len(order),color=COLORS[i])
    for ax,label in zip(aa,("Mixed iterations (%)","Changed observed running order (%)"),strict=True):
        if ax.patches:
            ax.set_xticks(range(len(options)),[s for s,_ in options],rotation=13)
            ax.set_ylabel(label)
        else:
            empty(ax,"The order counter was unavailable")
    fig.suptitle("Actual scheduler actions")
    save(fig,out,"09_scheduling_actions","Fractions use sampled nonempty iterations only. "
         "An order change does not necessarily change the selected set. "
         "Missing order counters do not mean zero changes.")

    fig,ax=plt.subplots(figsize=(6.5,4.2),layout="constrained")
    points=[(x,y) for r in by_run(predictions,"dev_pv_sass_p8192")
            if (x:=number(r,"predicted_ms")) is not None and (y:=number(r,"dispatch_to_result_ms")) is not None]
    if points:
        ax.scatter(*zip(*points),s=14,alpha=.44,color=D)
        bound=max(max(a,b) for a,b in points)
        ax.plot([0,bound],[0,bound],ls="--",color=GRAY,lw=1)
        ax.set(xlabel="Predicted dispatch-to-result time (ms)",ylabel="Observed host interval (ms)")
    else:
        empty(ax,"No paired prediction and result records")
    fig.suptitle("Before-dispatch forecast and observed execution")
    save(fig,out,"11_prediction_error","DFlash K15, Graph PV/D development trace. "
         "The predictor sees past completed observations. The target is not pure device time.")


def grouped(rows, key):
    out=defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return dict(out)


def physical_groups(rows):
    labeled=[r|dict(physical_tag=f"{r['tag']} · GPU {'/'.join(map(str,r['same_gpu_set']))}")
             for r in rows]
    return grouped(labeled,"physical_tag")


def bars(ax, values, field, label):
    for i,(name,rows) in enumerate(values.items()):
        y=aggregate(rows,field)
        if y is not None:
            ax.bar(i,y,color=COLORS[i%len(COLORS)])
    if not ax.patches:
        empty(ax,"No measured arm")
        return
    ax.set_xticks(range(len(values)),list(values),rotation=23,ha="right",fontsize=8)
    ax.set_ylabel(label)


def hbars(ax, values, field, label, *, ticks=True):
    keys=list(values)
    for i,name in enumerate(keys):
        value=aggregate(values[name],field)
        if value is not None:
            ax.barh(i,value,color=COLORS[i%len(COLORS)])
    if not ax.patches:
        empty(ax,"No measured arm")
        return
    ax.set(yticks=range(len(keys)),xlabel=label,ylim=(len(keys)-.5,-.5))
    ax.set_yticklabels(keys if ticks else [""]*len(keys),fontsize=8)


def serving_figures(out, raw, cohorts, locked):
    valid=[r for r in locked if r["evidence"]=="LOCKED_HELDOUT_ONLINE"]
    main=[r for r in valid if r["scenario"]=="longbench_g3_q64"]
    series=physical_groups(main)
    graph_set=[r for r in main if set(map(int,r["same_gpu_set"]))=={3,4,5}]
    streaming=grouped(graph_set,"tag") if graph_set else series
    default_compare={label:by_run(cohorts,run) for label,run in
                   (("S4 deadline","dev_pv_deadline_p8192"),
                    ("S5 aggregate","dev_pv_aggregate_p8192"),("S6 SASS","dev_pv_sass_p8192"))}
    fig,aa=plt.subplots(1,2,figsize=(8.5,3.9),layout="constrained")
    bars(aa[0],default_compare,"slo_goodput","SLO goodput (requests/s)")
    bars(aa[1],default_compare,"e2e_ms_p95","End-to-end p95 (ms)")
    fig.suptitle("Deadline policies at a fixed Graph PV/D deployment")
    save(fig,out,"10_fixed_architecture_policies","Short DFlash K15 development cohorts. "
         "The scheduling actuator is shared across these policies. These results are not a sustained claim.")

    bar_height=max(4.15, 1.45+.29*len(series))
    fig,aa=plt.subplots(1,2,figsize=(10.2,bar_height),layout="constrained")
    ratios={k:[t|dict(attainment_pct=100*t["attainment"]) for t in r] for k,r in series.items()}
    hbars(aa[0],series,"slo_goodput","SLO goodput (requests/s)")
    hbars(aa[1],ratios,"attainment_pct","All offered requests passing SLO (%)",ticks=False)
    if aa[1].patches:
        aa[1].axvline(90,color=GRAY,ls="--")
    fig.suptitle("SLO outcomes on the locked LongBench workload")
    save(fig,out,"12_heldout_goodput","Median across recorded starts for each arm. "
        "The figure keeps physical GPU sets separate. Failed and incomplete requests remain in the denominator.")

    fig,aa=plt.subplots(1,3,figsize=(12.5,bar_height),layout="constrained")
    for i,(ax,metric,unit) in enumerate(zip(aa,("ttft_ms_p95","tpot_ms_p95","e2e_ms_p95"),
                             ("TTFT p95 (ms)","TPOT p95 (ms/token)","End-to-end p95 (ms)"),strict=True)):
        hbars(ax,series,metric,unit,ticks=i==0)
    fig.suptitle("Timing on the matched held-out online workload")
    save(fig,out,"13_heldout_latency","DFlash K15, LongBench, 6.4 requests/s. "
         "Bars show medians of per-start p95 values, not p95 of a pooled request distribution.")

    from ..pd_prefill_acceleration_composability.benchmark import request_metrics
    fig,ax=plt.subplots(figsize=(7.5,4.2),layout="constrained")
    for (tag,arms),c in zip(streaming.items(),cycle(COLORS)):
        first=sorted(arms,key=lambda r:r["arm"])[0]
        rows=read(raw/first["source"])["rows"]
        all_gaps=[]
        for r in rows:
            if r["status"]=="OK":
                gaps=request_metrics(r)["positive_delivery_gaps_ms"]
                if gaps:
                    all_gaps.append(float(np.quantile(gaps,.95)))
        if all_gaps:
            ordered=np.sort(all_gaps)
            ax.step(ordered,np.arange(1,len(ordered)+1)/len(ordered),where="post",color=c,label=tag)
    if ax.lines:
        ax.axvline(150.,color=GRAY,ls="--")
        ax.set(xlabel="Positive gap p95 for one request (ms)",ylabel="Fraction of plotted requests")
        ax.legend(frameon=False,fontsize=7)
    else:
        empty(ax,"No held-out burst samples")
    fig.suptitle("Client streaming gaps, first independent start")
    save(fig,out,"14_heldout_burst_tail","Only completed requests with a positive delivery gap enter this CDF. "
         "Use the first recorded start on the displayed physical group. "
         "The SLO score uses all offered requests.")

    fig,ax=plt.subplots(figsize=(7.2,4.35),layout="constrained")
    for (tag,rows),c in zip(series.items(),cycle(COLORS)):
        x=aggregate(rows,"e2e_ms_p95")
        y=aggregate(rows,"slo_goodput")
        if x is not None and y is not None:
            ax.scatter(x,y,label=tag,color=c,s=35)
    if ax.collections:
        ax.set(xlabel="End-to-end p95 (ms)",ylabel="SLO goodput (requests/s)")
        ax.legend(frameon=False,fontsize=7)
    else:
        empty(ax,"No measured trade-off")
    fig.suptitle("Throughput and latency trade-off on three GPUs")
    save(fig,out,"15_goodput_latency_pareto","Points show measured pairs of objectives. "
         "Do not infer a continuous frontier between deployment configurations.")

    fig,ax=plt.subplots(figsize=(7.4,4.),layout="constrained")
    for (tag,arms),c in zip(streaming.items(),cycle(COLORS)):
        shorts=[r["ordered_arrival_quartiles"] for r in arms if r.get("ordered_arrival_quartiles")]
        if shorts:
            y=[100*median([row[i]["slo_pass"]/row[i]["offered"] for row in shorts]) for i in range(4)]
            ax.plot(range(1,5),y,marker="o",color=c,label=tag)
    if ax.lines:
        ax.set(xlabel="Chronological arrival quartile",ylabel="SLO attainment (%)",xticks=[1,2,3,4],ylim=(0,102))
        ax.legend(frameon=False,fontsize=7)
    else:
        empty(ax,"No sustained serving results")
    fig.suptitle("Sustained LongBench, early and late arrivals")
    save(fig,out,"16_sustained_longbench","Each quartile uses the same fraction of offered arrivals, "
         "not equal wall times. The primary run has about 206 seconds of arrivals.")

    fig,aa=plt.subplots(1,2,figsize=(8.9,3.9),layout="constrained")
    actual_algorithms=any(r["scenario"] in {"medium_dflash","medium_eagle3"} for r in valid)
    for m,ax in zip(("dflash","eagle3"),aa,strict=True):
        if actual_algorithms:
            options=grouped([r for r in valid if r["scenario"]=="medium_"+m],"tag")
        else:
            options={label:[r for r in cohorts if r["run"]==f"dev_medium_{m}_{mode}_{cap}"]
                     for label,mode,cap in (("Global 4,096","native",4096),("Deadline","deadline",8192),
                                           ("Aggregate","aggregate",8192),("SASS","sass",8192))}
        bars(ax,options,"slo_goodput","SLO goodput (requests/s)")
        ax.set_title("DFlash K15" if m=="dflash" else "EAGLE3 K5")
    fig.suptitle("Scheduler behavior across speculation algorithms")
    save(fig,out,"17_algorithm_generalization",
         ("Locked online evaluation." if actual_algorithms else "Development screening only.")
         +" Both algorithms run 8K/512 requests on two GPUs. These short cohorts are not sustained.")

    fig,ax=plt.subplots(figsize=(9,4.2),layout="constrained")
    ablations=[r for r in valid if r["scenario"]=="longbench_g3_ablation"]
    bars(ax,grouped(ablations,"tag"),"slo_goodput","SLO goodput (requests/s)")
    fig.suptitle("Ablation of scheduler information and control")
    save(fig,out,"18_scheduler_ablation","Use only matched held-out execution for the displayed arms. "
         "A reporting cell with no execution remains empty.")
    mixed=[r for r in valid if r["scenario"]=="mixed_g2_sustained"]
    if mixed:
        fig,aa=plt.subplots(2,2,figsize=(9.8,7.0),layout="constrained")
        for i,(ax,metric,unit) in enumerate(zip(aa.ravel(),
                ("slo_goodput","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95"),
                ("SLO goodput (requests/s)","TTFT p95 (ms)","TPOT p95 (ms/token)","End-to-end p95 (ms)"),
                strict=True)):
            hbars(ax,grouped(mixed,"tag"),metric,unit,ticks=i%2==0)
        fig.suptitle("Sustained serving with bursty short and long requests")
        save(fig,out,"22_sustained_mixed_workload",
             "DFlash K15 on two GPUs. A matched 640-request trace with about 199 seconds of arrivals. "
             "The test reuses held-out documents with a different arrival trace.")

    four=[r for r in valid if r["scenario"]=="longbench_g4_short"]
    if four:
        fig,aa=plt.subplots(2,2,figsize=(11.1,7.1),layout="constrained")
        options=grouped(four,"tag")
        for i,(ax,metric,unit) in enumerate(zip(aa.ravel(),
                ("slo_goodput","ttft_ms_p95","tpot_ms_p95","e2e_ms_p95"),
                ("SLO goodput (requests/s)","TTFT p95 (ms)","TPOT p95 (ms/token)","End-to-end p95 (ms)"),
                strict=True)):
            hbars(ax,options,metric,unit,ticks=i%2==0)
        fig.suptitle("Four-GPU scheduler and deployment comparison")
        save(fig,out,"23_four_gpu_screening",
             "DFlash K15, matched LongBench trace at 8 requests/s. Each bar uses one locked 128-request "
             "start on GPUs 4–7. This short comparison does not establish sustainable capacity.")

    confirmation=[r for r in valid if r["scenario"]=="longbench_g3_native_confirmation"]
    if confirmation:
        fig,aa=plt.subplots(1,2,figsize=(8.9,3.9),layout="constrained")
        groups=grouped(confirmation,"tag")
        for (tag,rows),color in zip(groups.items(),COLORS):
            for ax,metric in zip(aa,("slo_goodput","e2e_ms_p95"),strict=True):
                key=lambda r:int(r["arm"].split("_")[3])
                paired=[(key(r),r[metric]) for r in sorted(rows,key=key)]
                ax.plot(*zip(*paired,strict=True),marker="o",color=color,label=tag)
        for ax,unit in zip(aa,("SLO goodput (requests/s)","End-to-end p95 (ms)"),strict=True):
            ax.set(xlabel="Independent start group",ylabel=unit,xticks=[1,2,3])
        aa[0].legend(frameon=False,fontsize=8)
        fig.suptitle("Three-GPU Native Agg scheduler confirmation")
        save(fig,out,"24_three_gpu_independent_starts",
             "DFlash K15, 6.4 requests/s, 128 held-out requests per start. Within each group, all policies "
             "use the same trace. Each point uses a separate server start.")


def selection_figures(out, deployment, locked, oracle, choice_results):
    eligible=[r for r in locked if r["evidence"]=="LOCKED_HELDOUT_ONLINE" and r["scenario"]=="longbench_g3_q64"]
    candidates=physical_groups(eligible)
    fig,ax=plt.subplots(figsize=(9,max(4.1,1.3+.29*len(candidates))),layout="constrained")
    values={}
    for tag,r in candidates.items():
        layout=r[0]["layout"]
        values[f"{layout} · {tag}"]=r
    hbars(ax,values,"slo_goodput","SLO goodput (requests/s)")
    fig.suptitle("Measured architecture, worker allocation, and scheduler")
    save(fig,out,"19_architecture_allocation","Only executed configurations appear. "
         "This is not an exhaustive map of GPU or worker counts.")

    fig,ax=plt.subplots(figsize=(8.6,4.05),layout="constrained")
    if choice_results:
        designs=(("d4_m1","Previous M1"),("generic","Generic"),("joint","Joint"),
                 ("scheduler_only","M1 + SASS"),("d3_worker","P/DV only"))
        by_design={x["design"]:x for x in choice_results}
        for i,(key,_) in enumerate(designs):
            row=by_design.get(key,{})
            if (prediction:=number(row,"predicted_goodput")) is not None:
                ax.bar(i-.18,prediction,width=.34,facecolor="white",edgecolor=P,hatch="//")
            if (measured:=number(row,"actual_goodput")) is not None:
                ax.bar(i+.18,measured,width=.34,color=D)
        if ax.patches:
            from matplotlib.patches import Patch
            ax.set_xticks(range(len(designs)),[label for _,label in designs])
            ax.set_ylabel("SLO goodput (requests/s)")
            ax.legend(handles=[Patch(facecolor="white",edgecolor=P,hatch="//",label="Predicted"),
                               Patch(color=D,label="Measured")],frameon=False)
        else:
            empty(ax,"No frozen deployment decision with measured or predicted data")
    elif deployment:
        groups=(("generic","Generic policy choice"),("joint","Joint choice"),("sass_only","SASS constrained"))
        for i,(name,label) in enumerate(groups):
            row=(deployment.get(name) or {}).get("selected")
            if row:
                ax.bar(i,row["slo_goodput"],color=COLORS[i])
                ax.text(i,row["slo_goodput"],row["layout"],fontsize=8,ha="center",va="bottom")
        if ax.patches:
            ax.set_xticks(range(len(groups)),[label for _,label in groups],rotation=14,ha="right")
            ax.set_ylim(0,ax.get_ylim()[1]*1.1)
            ax.set_ylabel("Predicted feasible goodput (requests/s)")
        else:
            empty(ax,"No predicted configuration satisfies the threshold")
    else:
        empty(ax,"No frozen deployment decision")
    fig.suptitle("Frozen deployment choices and their online results")
    save(fig,out,"20_deployment_choice","Predictions use development observations and frozen M1. "
         "A missing predicted or measured value remains blank. Identical selections share an execution.")

    variants={f"{r['tag']} · GPU {r['gpus']}":[r|dict(percent=100*float(r["relative_goodput_regret"]))]
              for r in oracle if r.get("scenario")=="longbench_g3_q64"
              and number(r,"relative_goodput_regret") is not None}
    fig,ax=plt.subplots(figsize=(8.7,max(4.2,1.3+.29*len(variants))),layout="constrained")
    hbars(ax,variants,"percent","Relative goodput regret (%)")
    fig.suptitle("Regret against the measured candidate oracle")
    save(fig,out,"21_offline_oracle","Offline comparison after execution. "
         "The oracle covers the executed subset of same-budget configurations. "
         "It does not predict untested candidates.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","tables","previous","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--deployment",type=Path)
    p.add_argument("--deployment-review",type=Path)
    p.add_argument("--oracle",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    cohorts=read(a.tables/"evaluation.json")["serving"]
    prior_figures(a.out,a.previous)
    mixed_figures(a.out,cohorts,table(a.tables/"observed_iterations.csv"),
                  table(a.tables/"round_predictions.csv"))
    method_figures(a.out,table(a.tables/"scheduler_decisions.csv"),table(a.tables/"selected_requests.csv"),
                   table(a.tables/"round_predictions.csv"))
    locked=read(a.oracle/"locked_execution.json") if a.oracle else []
    serving_figures(a.out,a.raw,cohorts,locked)
    selection_figures(a.out,read(a.deployment) if a.deployment else None,locked,
                      table(a.oracle/"oracle_results.csv") if a.oracle else [],
                      table(a.deployment_review) if a.deployment_review else [])


if __name__=="__main__":
    main()
