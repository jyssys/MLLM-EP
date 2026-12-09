"""Render advisor figures from sealed measurements and a declared case map."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..sd_pdv_motivation_discovery.analyze import greedy,read
from .activity import intersection_intervals,merge


STAGE={"P":"#6489D0","D":"#299C83","V":"#D99A3B","AR":"#7866A8","MIX":"#8D737D",
       "OTHER":"#B3B5B9","QUEUE":"#B14240"}
PLACEMENT={"agg":"Agg SD","pd":"P/DV","pv_d":"PV/D","pd_v":"PD/V","pv_d2":"PV/D ×2"}
COLORS=["#5C6471","#6489D0","#299C83","#D99A3B","#9475A1"]


def save(root,figure,name,caption):
    figure.canvas.draw()
    renderer=figure.canvas.get_renderer()
    bottom=min(ax.get_tightbbox(renderer).y0 for ax in figure.axes)
    y=figure.transFigure.inverted().transform((0,bottom))[1]-.09/figure.get_figheight()
    figure.text(.5,y,caption,ha="center",va="top",fontsize=8,wrap=True)
    for ext in ("png","pdf"):
        figure.savefig(root/f"{name}.{ext}",dpi=240,bbox_inches="tight",pad_inches=.14)
    plt.close(figure)


def basic_sequence(root):
    fig,ax=plt.subplots(figsize=(8,3.0),layout="constrained")
    methods=[("Target AR",["P","AR","AR","AR"]),
             ("Independent Draft",["P","D","V","D","V"]),
             ("EAGLE3",["P","D","V","D","V"]),
             ("DFlash",["P","D","V","D","V"])]
    for i,(name,seq) in enumerate(methods):
        for j,stage in enumerate(seq):
            ax.broken_barh([(j,.82)],(i-.32,.64),facecolors=STAGE[stage])
            ax.text(j+.41,i,stage,ha="center",va="center",color="white",weight="bold")
        if name=="EAGLE3":
            ax.text(5.05,i,"Target features → autoregressive Draft",va="center",fontsize=8)
        if name=="DFlash":
            ax.text(5.05,i,"Target features → block Draft",va="center",fontsize=8)
    ax.set(yticks=list(range(4)),yticklabels=[x[0] for x in methods],
           xticks=[],xlim=(-.15,9.25),title="Speculative Decoding Reshapes Target Decode")
    ax.invert_yaxis()
    save(root,fig,"fig1_stage_sequence",
         "Conceptual sequence. Rectangle widths do not represent measured time.")


def demand(root,readout):
    selected=[x for x in readout if x["evidence"]=="QUALIFIED_PHYSICAL_PROFILE"]
    if not selected:
        return
    fig,ax=plt.subplots(figsize=(10,1.95+.44*len(selected)),layout="constrained")
    left=np.zeros(len(selected))
    y=np.arange(len(selected))
    for role in ("P","D","V","OTHER"):
        vals=([x["physical_shares"][role]*100 for x in selected] if role!="OTHER" else 100-left)
        ax.barh(y,vals,left=left,color=STAGE[role],label=role if role!="OTHER" else "Other or mixed")
        for center,row,value in zip(left+np.asarray(vals)/2,y,vals,strict=True):
            if value>=6:
                ax.text(center,row,f"{value:.1f}%",ha="center",va="center",fontsize=7)
        left+=vals
    names=[f"{x['method']} K{x['k']} / {x['workload']} / {x['layout']} / {x['qps']:g} req/s"
           for x in selected]
    ax.set(title="Qualified GPU Demand in Native and Split Speculative Serving",
           xlabel="Share of all kernel-active GPU-time (%)",yticks=y,yticklabels=names,xlim=(0,100))
    ax.invert_yaxis()
    ax.legend(loc="lower right",ncol=4)
    save(root,fig,"fig2_gpu_demand",
         "Exclusive intervals. Other includes initialization, mixed batches, sampling, and overlap. Qualifying windows only.")


def interference(root,raw):
    selected=[("P + D","replay_P_D_long","replay_P_D_settle"),
              ("D + V","replay_D_V","replay_D_V_settle"),
              ("P + V","replay_P_V","replay_P_V_settle")]
    fig,axes=plt.subplots(1,3,figsize=(9,3.5),layout="constrained",sharey=True)
    for (name,run,repeat),ax in zip(selected,axes,strict=True):
        revised=raw/"runs"/repeat/"result.json"
        path=revised if revised.exists() else raw/"runs"/run/"result.json"
        if path.exists():
            data=read(path)["summary"]
            roles=[k for k,v in data.items() if "p95_ratio" in v]
            vals=[data[k]["p95_ratio"] for k in roles]
            bars=ax.bar(roles,vals,color=[STAGE[x] for x in roles])
            for i,x in enumerate(vals):
                drift=data[roles[i]]["clean_drift"]
                if drift>.05:
                    bars[i].set_hatch("//")
                ax.text(i,x+.035,f"{x:.2f}×\n{drift:.0%} drift",ha="center",fontsize=8)
        else:
            ax.text(.5,.5,"Not measured",transform=ax.transAxes,ha="center")
        ax.axhline(1,color="#666666",ls="--",lw=1)
        ax.set(title=name)
    axes[0].set_ylabel("Colocated / standalone p95")
    fig.suptitle("Cross-stage Interference with Fixed Native Work")
    save(root,fig,"fig3_interference",
         "CUDA-event time in fixed-work replay. Hatched: standalone p95 drift >5%.\n"
         "The test does not separate device contention from context scheduling.")


def verify_draft_by_method(root,raw):
    sources=[("Independent K5","replay_D_V_settle"),
             ("EAGLE3 K5","replay_D_V_eagle"),("DFlash K15","replay_D_V_dflash")]
    if not all((raw/"runs"/name/"result.json").is_file() for _,name in sources):
        return
    fig,ax=plt.subplots(figsize=(7.8,3.6),layout="constrained")
    ticks=np.arange(len(sources))
    data=[read(raw/"runs"/name/"result.json")["summary"] for _,name in sources]
    for role,delta in (("D",-.17),("V",.17)):
        vals=[item.get(role,{}).get("p95_ratio",np.nan) for item in data]
        bars=ax.bar(ticks+delta,vals,width=.31,color=STAGE[role],label=role)
        for b,val,item in zip(bars,vals,data,strict=True):
            if np.isfinite(val):
                drift=item[role]["clean_drift"]
                if drift>.05:
                    b.set_hatch("//")
                ax.text(b.get_x()+b.get_width()/2,val+.035,f"{val:.2f}×",ha="center",fontsize=8)
    ax.axhline(1,ls="--",lw=1,color="#666666")
    ax.set(xticks=ticks,xticklabels=[title for title,_ in sources],
           ylabel="Colocated / standalone p95",ylim=(0,2.18),
           title="Draft–Verify Coexistence Across Native Methods")
    ax.legend()
    save(root,fig,"fig3b_draft_verify_by_method",
         "Fixed-work replay. Hatched: standalone p95 drift >5%. Methods keep different native K and shapes.")


def host_boundaries(root,raw):
    labels,vals=[],[]
    for name in ("00_w4_0.json","01_w6_0.json"):
        for placement in ("agg","pd","pv_d","pd_v"):
            path=raw/"runs"/"confirm_dflash_s1"/placement/name
            if not path.exists():
                continue
            arm=read(path)
            if not arm["summary"]["completed"]==arm["summary"]["offered"]:
                continue
            out=[]
            for r in arm["rows"]:
                emitter,first=r["emitter_send"],r["token_times"][0]
                p=r.get("p_ready",emitter)-r.get("p_send",emitter)
                out.append((emitter-r["scheduled"]-p,p,first-emitter,r["done"]-first))
            labels.append(f"{arm['workload']} / {PLACEMENT[placement]}")
            vals.append([mean(x) for x in zip(*out,strict=True)])
    if not vals:
        return
    fig,ax=plt.subplots(figsize=(9,4.3),layout="constrained")
    left=np.zeros(len(labels))
    for i,(label,color) in enumerate((("Client dispatch","#C7CBCF"),("Prefill RPC","#6489D0"),
                                     ("Emitter to first token","#827CB0"),
                                     ("First token to completion","#DAB167"))):
        values=np.array(vals)[:,i]
        ax.barh(labels,values,left=left,color=color,label=label)
        left+=values
    ax.invert_yaxis()
    ax.set(xlabel="Mean elapsed time (s/request)",title="Exposed Client and RPC Boundaries")
    ax.legend(ncol=2,loc="upper right")
    save(root,fig,"fig2b_host_boundaries",
         "DFlash K15, confirmation start 1. Prefill RPC includes host and queue work.\n"
         "The stream does not identify separate Draft or Verify GPU time.")


def matched_bars(root,cases,raw):
    for family,items in enumerate((cases[:2],cases[2:4],cases[4:6]),4):
        fig,grid=plt.subplots(2,2,figsize=(9.4,5.8),layout="constrained",sharex=False)
        for (case,row) in zip(items,grid,strict=True):
            rows={}
            refs=[read(raw/link) for link in case.get("arms",{}).get("agg",[])]
            for key,links in case.get("arms",{}).items():
                data=[read(raw/link) for link in links]
                if data and len(data)==len(refs) and all(
                        x["summary"]["completed"]==x["summary"]["offered"]
                        and greedy(x,ref)["exact"]==x["summary"]["offered"]
                        and all(x[k]==ref[k] for k in ("arrival_seed","qps","manifest_sha256","method","k"))
                        for x,ref in zip(data,refs,strict=True)):
                    rows[key]=[x["summary"] for x in data]
            for field,ax,axis_label in zip(("ttft_ms","tpot_ms"),row,
                                             ("TTFT p95 (ms)","TPOT p95 (ms/token)"),strict=True):
                labels=list(rows)
                if labels:
                    values=[median(x[field]["p95"] for x in rows[k]) for k in labels]
                    colors=[COLORS[list(PLACEMENT).index(k)] for k in labels]
                    ax.bar(range(len(labels)),values,color=colors)
                    ax.set_xticks(range(len(labels)),[PLACEMENT[k] for k in labels])
                else:
                    ax.text(.5,.53,"No qualifying matched measurement",
                            transform=ax.transAxes,ha="center",fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
                ax.set(title=case["id"]+": "+case["label"],ylabel=axis_label)
        fig.suptitle("Same-budget Placement Cases")
        save(root,fig,f"fig{family}_placement_cases",
             "Matched 2×H100 arms. Empty panels are not estimated. Per-case status is in the case table.")


def variation(root,path):
    rows=list(csv.DictReader(path.open()))
    selected=("_screen64/","ind_balanced_online32/","dflash_chat_math64/")
    main=[x for x in rows if any(tag in x["source"] for tag in selected)
          and x["layout"] in ("agg","pd","pv_d","pd_v")
          and int(x["completed"])==int(x["offered"])]
    if not main:
        return
    regimes=sorted({(x["method"],x["workload"],x["qps"]) for x in main})
    fig,axes=plt.subplots(3,1,figsize=(11,7),layout="constrained",sharex=True)
    for field,unit,ax in zip(("ttft_ms","tpot_ms","goodput"),("TTFT p95 (ms)","TPOT p95 (ms/token)","SLO goodput (req/s)"),axes):
        for color,layout in zip(COLORS,PLACEMENT):
            values=[]
            for group in regimes:
                pts=[float(row[field]) for row in main if row["layout"]==layout and
                     (row["method"],row["workload"],row["qps"])==group]
                values.append(pts[0] if len(pts)==1 else np.nan)
            ax.scatter(range(len(regimes)),values,s=34,color=color,label=PLACEMENT[layout])
        ax.set_ylabel(unit)
    axes[0].legend(ncol=4)
    axes[-1].set_xticks(range(len(regimes)),[f"{m}\n{w}\n{q} req/s" for m,w,q in regimes])
    fig.suptitle("Placement Rankings Depend on the Metric and Workload")
    save(root,fig,"fig7_workload_rankings",
         "One development start per cell. Metric trade-offs do not establish an overall placement crossover.")


def load_contrast(root,raw):
    measurements={}
    for run in ("dflash_high128_retry","dflash_low_same_prompts128","dflash_high_dual128"):
        for path in sorted((raw/"runs"/run).glob("*/0*_0.json")):
            data=read(path)
            if data.get("summary") and data["summary"]["completed"]==data["summary"]["offered"]:
                measurements[data["layout"],data["qps"]]=data
    qs=sorted({q for _,q in measurements})
    if len(qs)<2:
        return
    fig,axes=plt.subplots(2,2,figsize=(9.4,6),layout="constrained",sharex=True)
    for field,unit,ax in zip(("ttft_ms","tpot_ms","e2e_ms","slo_req_s"),
            ("TTFT p95 (ms)","TPOT p95 (ms/token)","E2E p95 (ms)","SLO goodput (req/s)"),
            axes.ravel(),strict=True):
        for color,layout in zip(COLORS,PLACEMENT):
            vals=[]
            for q in qs:
                data=measurements.get((layout,q))
                agg=measurements.get(("agg",q))
                if (data and agg and data["manifest_sha256"]==agg["manifest_sha256"]
                        and data["arrival_seed"]==agg["arrival_seed"]
                        and greedy(data,agg)["exact"]==data["summary"]["offered"]):
                    stat=data["summary"][field]
                    vals.append(stat["p95"] if isinstance(stat,dict) else stat)
                else:
                    vals.append(np.nan)
            if any(np.isfinite(vals)):
                ax.plot(qs,vals,marker="o",color=color,label=PLACEMENT[layout])
        ax.set_ylabel(unit)
        ax.set_xticks(qs)
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Configured offered load (req/s)")
    fig.suptitle("DFlash K15: Same Requests at Different Offered Loads")
    save(root,fig,"fig7b_matched_load",
         "Two H100 GPUs; 128 requests per point. These are finite development cohorts, not capacity estimates.\n"
         "Missing points were not qualified. Lines connect measured points only.")

def device_timeline(root,profiles):
    captures=[]
    for run in profiles:
        cross=run.get("cross_device") or {}
        raw=cross.get("short_actual_timeline") or []
        if not raw:
            continue
        uuids=sorted({x["gpu"] for x in raw})
        names={uuid:i for i,uuid in enumerate(uuids)}
        for row in raw:
            row["line"]=names[row["gpu"]]
        indices=physical_labels(run)
        captures.append(dict(name=f"{run['method']} K{run['k']} / {run['workload']} / "
                                  f"{run['layout']} / {run['qps']:g} req/s",
                             evidence=run["evidence"], uuids=uuids,indices=indices,
                             excerpt_ms=cross.get("excerpt_offset_ns",0)/1e6,trace=raw))
    if not captures:
        return
    doc=json.dumps(captures,separators=(",",":")).replace("</","<\\/")
    palette=json.dumps(STAGE)
    page="""<!doctype html><meta charset="utf-8"><title>SD-PDV device timeline</title>
<style>body{font:16px system-ui;max-width:960px;margin:2rem auto;padding:12px}
canvas{border:1px solid #ccc;width:100%;height:180px}p{line-height:1.5}</style>
<h1>SD-PDV: Measured Device Timeline</h1>
<label>Capture <select id="capture"></select></label>
<p id="evidence"></p><canvas width="960" height="180" id="timeline"></canvas>
<label>Start (ms) <input id="position" type="range" min="0" max="300" value="0"></label>
<label>Show (ms) <select id="window"><option>50</option><option>10</option><option>100</option></select></label>
<p id="tooltip">Select a kernel interval. The viewer does not infer queue wait or GPU idle from blank regions.</p>
<script>
const sources=__DATA__,palette=__COLORS__;
const capture=document.getElementById("capture"),can=document.getElementById("timeline"),ctx=can.getContext("2d");
const position=document.getElementById("position"),win=document.getElementById("window"),tooltip=document.getElementById("tooltip");
let entries=[];
sources.forEach((x,i)=>capture.add(new Option(x.name,i)));
function draw(){
  const x=sources[+capture.value],offset=+position.value,span=+win.value;
  document.getElementById("evidence").textContent=x.evidence+" | Excerpt starts "+x.excerpt_ms.toFixed(2)+" ms into the capture | P = blue, D = green, V = orange";
  ctx.clearRect(0,0,960,180);entries=[];ctx.font="13px system-ui";
  x.uuids.forEach((id,i)=>{ctx.fillStyle="#353944";ctx.fillText("GPU "+(x.indices[id]??id.slice(4,12)),3,43+i*45);});
  x.trace.forEach(t=>{
    const start=Math.max(offset,t.start_ns/1e6),end=Math.min(offset+span,t.end_ns/1e6);
    if(end<=start)return;
    const xx=100+(start-offset)*850/span,ww=Math.max(.6,(end-start)*850/span),yy=27+t.line*45;
    ctx.fillStyle=palette[t.stage]||palette.OTHER;ctx.fillRect(xx,yy,ww,22);entries.push([xx,yy,ww,t]);
  });
  for(let k=0;k<=5;k++){ctx.fillStyle="#353944";ctx.fillText((offset+span*k/5)+" ms",100+170*k,156);}
}
can.onclick=e=>{
  const r=can.getBoundingClientRect(),x=(e.clientX-r.left)*960/r.width,y=(e.clientY-r.top)*180/r.height;
  const found=entries.findLast(([xx,yy,ww,t])=>x>=xx&&x<=xx+ww&&y>=yy&&y<=yy+22);
  if(found){const t=found[3];tooltip.textContent=t.stage+" | Range "+t.range_id+" | "+(t.requests.join(", ")||"No request attribution");}
};
[capture,position,win].forEach(el=>el.oninput=draw);draw();
</script>""".replace("__DATA__",doc).replace("__COLORS__",palette)
    (root/"device_timeline.html").write_text(page)


def physical_labels(run):
    plan=read(Path(run["source"])/"plan.json")
    indices={}
    for worker in plan["servers"]:
        indices[worker["uuid"]]=worker.get("physical_gpu",worker["gpu"])
        if worker.get("draft_uuid"):
            indices[worker["draft_uuid"]]=worker["draft_physical_gpu"]
    return indices


def measured_excerpt(root,profiles):
    trace=next((x for x in profiles if x["layout"]=="pv_d2"
                and x["evidence"]=="QUALIFIED_PHYSICAL_PROFILE"
                and (x.get("cross_device") or {}).get("short_actual_timeline")),None)
    if trace is None:
        return
    names=physical_labels(trace)
    entries=trace["cross_device"]["short_actual_timeline"]
    sources=sorted({row["source"] for row in entries})
    ranges={}
    for source in sources:
        for role in ("D","V"):
            values=[(row["start_ns"],row["end_ns"]) for row in entries
                    if row["source"]==source and row["stage"]==role]
            ranges[source,role]=merge([np.array(values,dtype=np.int64)]) if values else np.empty((0,2),dtype=np.int64)
    shared=[(int(lo),int(hi)) for a in sources for b in sources if a!=b
            for lo,hi in intersection_intervals(ranges[a,"D"],ranges[b,"V"])]
    if not shared:
        return
    start=max(0,max(shared,key=lambda row:row[1]-row[0])[0]/1e6-10)
    end=min(start+60,350)
    fig,ax=plt.subplots(figsize=(9,2.3),layout="constrained")
    for y,(uuid,index) in enumerate(sorted(names.items(),key=lambda x:x[1])):
        intervals={}
        for row in entries:
            if row["gpu"]==uuid and row["start_ns"]<end*1e6:
                first=max(row["start_ns"]/1e6,start)
                last=min(row["end_ns"]/1e6,end)
                if last>first:
                    intervals.setdefault(row["stage"],[]).append((first,last-first))
        for stage,values in intervals.items():
            ax.broken_barh(values,(y-.32,.64),color=STAGE.get(stage,STAGE["OTHER"]),lw=0)
    ax.set(yticks=range(len(names)),yticklabels=[f"GPU {i}" for i in sorted(names.values())],
           xlim=(start,end),xlabel="Time in selected excerpt (ms)",
           title="Measured Cross-Request Draft–Verify Execution")
    ax.set_ylim(-.65,len(names)-.35)
    ax.invert_yaxis()
    save(root,fig,"fig1b_device_excerpt",
         f"Independent Draft K5, 4K/256, PV/D with two engines. Excerpt starts at "
         f"{trace['cross_device'].get('excerpt_offset_ns',0)/1e6:.2f} ms in the capture.\n"
         "Actual CUPTI intervals. Blue: P. Green: D. Orange: V. Purple: mixed. Blank does not assert idle.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    profiles=read(a.review/"profiles.json")["captures"]
    basic_sequence(a.out)
    measured_excerpt(a.out,profiles)
    demand(a.out,profiles)
    host_boundaries(a.out,a.raw)
    interference(a.out,a.raw)
    verify_draft_by_method(a.out,a.raw)
    matched_bars(a.out,read(a.cases)["cases"],a.raw)
    variation(a.out,a.review/"online.csv")
    load_contrast(a.out,a.raw)
    device_timeline(a.out,profiles)


if __name__=="__main__":
    main()
