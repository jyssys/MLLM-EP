"""Predict aggregate and separate service demand from qualified history."""

from collections import defaultdict
from math import log1p, log2
from pathlib import Path
import numpy as np

from .acceptance_predictor import HistoricalAcceptance
from .common import read
from .history_dataset import input_row, accepted_stats


def load_physical(paths):
    """No diagnostic profile contributes a physical service-time label."""
    result=[]
    for path in paths:
        for r in read(path):
            valid=r.get("evidence")=="QUALIFIED_PHYSICAL_PROFILE" and r.get("full_gate",{}).get("passed")
            if not valid or not Path(r["source"]).is_file():
                continue
            if r["layout"] not in ("pd","agg"):
                continue
            data=read(r["source"])
            rr=[s for s in data["rows"] if s["status"]=="OK"]
            if not rr:
                continue
            tokens=r["window_committed_tokens"]
            if tokens<=0:
                continue
            stages={key:sum(dev["stage_ns"].get(key,0) for dev in r["devices"].values())
                    for key in ("P","D","V")}
            if min(stages.values())<=0:
                continue
            verified=[dev["observed_batch_width"]["V"]["p50"] for dev in r["devices"].values()
                      if "V" in dev.get("observed_batch_width",{})]
            if not verified:
                continue
            actual=[]
            for req in rr:
                a=accepted_stats(req)
                if a:
                    actual.append((len(req["output_ids"])-1)/a[0])
            if not actual:
                continue
            in_tokens=float(np.mean([s["input_tokens"] for s in rr]))
            output=float(np.mean([len(s["output_ids"]) for s in rr]))
            result.append(dict(source=r["source"],method=r["method"],k=r["k"],
                               layout=r["layout"],workload=r["workload"],qps=r["qps"],
                               context=in_tokens,batch=float(np.median(verified)),
                               progress=float(np.median(actual)),input_mean=in_tokens,
                               output_mean=output,gpu_ms=[stages[key]/tokens/1e6 for key in ("P","D","V")],
                               completions=r["window_completed"],tokens=tokens,
                               window_s=r["window_ns"]/1e9))
    return result


def load_kv(paths):
    records=[]
    for path in paths:
        for pair in read(path):
            if (pair.get("observation")!="QUALIFIED_PAIRED_HOST" or
                    not Path(pair["pd_source"]).is_file() or not pair.get("kv_ms")):
                continue
            data=read(pair["pd_source"])
            lengths=[r["input_tokens"] for r in data["rows"] if r["status"]=="OK"]
            if lengths:
                records.append((float(np.median(lengths)),pair["qps"],pair["kv_ms"]["p50"]))
    return records


class DemandFit:
    """Use physical anchors for work, and online history for attainable capacity."""
    def __init__(self,runs,physical,kv=()):
        self.acceptance=HistoricalAcceptance(runs)
        self.physical=physical
        self.kv=kv
        self.capacity=defaultdict(list)
        for run in runs:
            cfg=(run["method"],run["k"])
            f=run["features"]
            s=run["summary"]
            tok_s=s["output_tok_s"]
            if not tok_s or s["completed"]/s["offered"] < .95:
                continue
            generation=[max(0.,x[7][2]-x[7][0])/(x[5]-1)/1000 for x in run["rows"]
                        if x[6] and x[5]>1 and x[7][0] is not None and x[7][2] is not None]
            dwell=float(np.median(generation)) if generation else .004
            # The history records admitted online throughput, not a saturation
            # benchmark. A high quantile is a capacity proxy, not a guarantee.
            self.capacity[cfg].append((f["input_mean"],f["cap_mean"],f["natural"],
                                       run["budget"],tok_s,run["layout"],f["qps"],dwell))

    def throughput(self,method,k,lay,features):
        cfg=self.capacity.get((method,k),()) if k is not None else [
            row for (m,_),rows in self.capacity.items() if m==method for row in rows]
        near=[]
        for ctx,out,natural,n,tps,name,qps,dwell in cfg:
            dist=abs(log2(ctx/features["input_mean"]))*0.6
            dist+=abs(log2(out/features["cap_mean"]))*0.35
            dist+=abs(natural-features["natural"])*0.65
            dist+=abs(n-lay.budget)*.20
            dist+=.18*(name!=lay.name)
            dist+=.25*abs(log2(qps/features["qps"]))
            near.append((dist,tps/n,dwell))
        selected=sorted(near)[:32]
        if not selected:
            return dict(recent_capacity_tok_s_per_gpu=160.,capacity_history_rows=0,
                        history_generation_s_per_token=.006)
        return dict(recent_capacity_tok_s_per_gpu=float(np.quantile([v for _,v,_ in selected],.85)),
                    history_generation_s_per_token=float(np.median([z for _,_,z in selected])),
                    capacity_history_rows=len(selected))

    def workload(self,method,k,lay,features,inputs,knob="M2",oracle=None):
        out=self.acceptance.output(inputs)
        cfgk=None if knob=="M2_no_k" else k
        ar=method=="ar"
        if knob=="M2_no_acceptance":
            act=None
        else:
            act=oracle if oracle is not None else self.acceptance.estimate(
                method,cfgk,inputs,"average" if knob=="M2_average" else "conditioned")
        cap=self.throughput(method,cfgk,lay,features)
        ctx=features["input_mean"]
        q=features["qps"]
        workers=lay.generation_workers
        # Approximate ready concurrency from historical generation residence.
        # This is a batch proxy, not a future engine gauge.
        per_gpu_capacity=cap["recent_capacity_tok_s_per_gpu"]
        nominal=min(32.,1+q*out["mean"]*cap["history_generation_s_per_token"]/max(1,workers))
        refs=[r for r in self.physical if r["method"]==method and
              (cfgk is None or r["k"]==cfgk)]
        if not refs and not ar:
            refs=[r for r in self.physical if r["method"]==method]
        if refs:
            distances=[.65*abs(log2(ctx/r["context"]))+.35*abs(log2(nominal/r["batch"])) for r in refs]
            weight=np.exp(-np.asarray(distances))
            weight/=weight.sum()
            service=np.asarray([r["gpu_ms"] for r in refs])
            # Per-token physical observations remain per-token labels. Scale
            # their round-equivalent work by the observed historical progress.
            equivalent=service[:,1:]*np.asarray([r["progress"] for r in refs])[:,None]
            prior_per_round=np.average(equivalent,axis=0,weights=weight)
            d_round,v_round=prior_per_round.tolist()
            dv_aggregated=float(np.average(service[:,1:].sum(axis=1),weights=weight))
            p_examples=[r["gpu_ms"][0]*r["output_mean"] for r in refs]
            p_gpu_ms=max(1.,float(np.average(p_examples,weights=weight)))*(ctx/max(1.,float(
                np.average([r["context"] for r in refs],weights=weight))))**1.11
        else:
            # These are conservative structural priors, not qualified profiles.
            d_round,v_round=(0.,.95) if ar else (.35,1.45)
            dv_aggregated=d_round+v_round
            p_gpu_ms=32.*(ctx/1024.)**1.1
        # The acceptance-free ablation exposes only aggregate service and
        # unnormalized round cost to the latency model.
        progress=max(1.,act["committed"]) if act is not None else None
        d_gpu_ms=d_round/progress if progress is not None else None
        v_gpu_ms=v_round/progress if progress is not None else None
        # A request's offered load is shared by TP ranks. Intra-stage TP is
        # represented in the latency model. No TP speedup is assumed here.
        p_pressure=q*p_gpu_ms/1000/max(1,lay.p*lay.p_tp or lay.budget)
        dv_pressure=q*out["mean"]*dv_aggregated/1000/max(1,lay.dv*lay.dv_tp or lay.budget)
        round_ms=d_round+v_round
        kv_ms=0.
        if lay.p:
            if self.kv:
                near=sorted((abs(log2(ctx/source_ctx))+.15*abs(log2(q/source_q)),ms)
                            for source_ctx,source_q,ms in self.kv)[:6]
                w=np.exp(-np.asarray([d for d,_ in near]))
                kv_ms=float(np.average([ms for _,ms in near],weights=w))
            else:
                kv_ms=12.+8.*(ctx/1024.)
        return dict(out=out,acceptance=act,capacity=cap,batch_est=nominal,physical_anchor_count=len(refs),
                    kv_handoff_ms_estimate=kv_ms,kv_anchor_count=len(self.kv),
                    p_gpu_ms=p_gpu_ms,dv_aggregate_gpu_ms_per_token=dv_aggregated,
                    p_pressure=p_pressure,dv_pressure=dv_pressure,round_gpu_ms=round_ms,
                    d_gpu_ms_per_token=d_gpu_ms,v_gpu_ms_per_token=v_gpu_ms,
                    d_gpu_ms_per_round=d_round,v_gpu_ms_per_round=v_round,
                    cfg_k=k if cfgk is not None else 0,
                    rounds_per_request=out["mean"]/progress if progress is not None else None,
                    offered_token_ratio=q*out["mean"]/(per_gpu_capacity*lay.budget),
                    round_overfill=(d_gpu_ms+v_gpu_ms)*q*out["mean"]/1000/max(1,lay.dv or lay.agg)
                        if progress is not None else None)
