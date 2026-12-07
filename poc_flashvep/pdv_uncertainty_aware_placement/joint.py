"""Reconstruct verifier context from search depth, and price a disjoint scout."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import gzip
import json
from math import log
from pathlib import Path
from statistics import mean

import numpy as np

from ..pdv_capacity_aware_placement import demand
from ..pdv_capacity_aware_placement.measure import WORK_KEYS
from ..pdv_capacity_aware_placement.optimizer import save, sha
from .trace_facts import COUNTS, DEADLINES


def read(path):
    with gzip.open(path,"rt") as f:
        for line in f:
            yield json.loads(line)


def descriptor(meta, initial=None):
    return replace(demand.from_run(meta,DEADLINES[meta["pair"]]),initial_tokens=initial)


def meta_id(m):
    return m["pair"],m["trace_key"]


def usable(r):
    m=r["meta"]
    return (r["requests"] and m["count"]<=128 and not (m["settings"].get("bon_fraction") or 0.)
            and all(m["warm"][k] for k in ("qualified","shape_jit_qualified"))
            and sum(x["valid"] for x in r["requests"])>=.9*len(r["requests"]))


def row_mean(rows):
    return {k:mean(x["work"][k] for x in rows) for k in WORK_KEYS}


def profile(rows, shape):
    """Aggregate complete requests without averaging ratios from sparse rounds."""
    rows=list(rows)
    work=row_mean(rows)
    rounds=defaultdict(lambda: defaultdict(float))
    # Each record has a realized branch lineage length and verifier-context
    # length. A missing link is excluded, not interpreted as zero context.
    linked=[]
    for x in rows:
        for r in x["rounds"]:
            pool=rounds[r["round"]]
            for k in ("d_tokens","branches","p_tokens","v_candidates","v_input",
                      "v_generator_lineage","v_lineage_candidates","v_critique","v_verdict_input"):
                pool[k]+=r.get(k,0)
            c=r.get("v_candidates",0)
            if c and r.get("v_lineage_candidates",0)==c and r.get("v_input",0)>0:
                linked.append((c,x["initial_tokens"],r["v_generator_lineage"]/c,r["v_input"]/c))
    return dict(shape=list(shape),work=work,initial=mean(x["initial_tokens"] for x in rows),
                count=len(rows),linked=linked,
                rounds=[dict(round=k,**{f:t/len(rows) for f,t in v.items()})
                        for k,v in sorted(rounds.items())])


def translation(events):
    """Candidate-weighted within-verifier tokenization conversion, not GPU demand."""
    if len(events)<12:
        return None
    a=np.array(events,dtype=float)
    w=np.sqrt(a[:,0])
    # Ridge towards a one-to-one token translation when the data have
    # little length range. Templates and model-specific tokenization can differ.
    xx=np.column_stack((np.ones(len(a)),a[:,1]/256,a[:,2]/256))
    y=a[:,3]/256
    k=np.diag([.5,3.,3.])
    par=np.linalg.solve((xx*w[:,None]).T@(xx*w[:,None])+k,
                        (xx*w[:,None]).T@(y*w)+k@np.array([.1,1.,1.]))
    return [float(par[0])*256,*map(float,np.clip(par[1:],.05,3.))]


def fit(sources, *, omit=()):
    samples=defaultdict(dict)
    omit=set(omit)
    for r in sources:
        if not usable(r):
            continue
        w=descriptor(r["meta"])
        key=(w.pair,*w.shape)
        bucket=samples[key]
        for x in r["requests"]:
            if x["valid"] and x["prompt_hash"] not in omit:
                bucket.setdefault(x["prompt_hash"],x)
    result=defaultdict(list)
    events=defaultdict(list)
    for (p,*shape), values in samples.items():
        if len(values)<8:
            continue
        q=profile(values.values(),shape)
        events[p].extend(q.pop("linked"))
        result[p].append(q)
    return dict(anchors=dict(result),translation={p:translation(xs) for p,xs in events.items()},
                training_counts={p:sum(x["count"] for x in q) for p,q in result.items()})


def estimate_components(model, book, w):
    if w.bon_share:
        left=estimate_components(model,book,replace(w,bon_share=0.))
        right=estimate_components(model,book,replace(w,algorithm="bon",interval=1,bon_share=0.))
        return {label:{k:(1-w.bon_share)*x[k]+w.bon_share*right[label][k] for k in WORK_KEYS}
                for label,x in left.items()}
    a0=demand.estimate(book,w,search_aware=False)["work"]
    a1=demand.estimate(book,w)["work"]
    templates=model["anchors"].get(w.pair,())
    if w.algorithm=="cot" or not templates:
        return dict(D0=a0,D1=a1,D2=a1,D3=a1,D4=a1)
    used=demand.neighbors([dict(q,shape=tuple(q["shape"])) for q in templates],w.shape)
    a2=dict(a1)
    for k in ("v_input","v_critique","v_verdict_input"):
        a2[k]=a1["v_candidates"]*sum(t["work"][k]/max(1.,t["work"]["v_candidates"])*wt for t,wt in used)
    a3=dict(a2)
    c=model["translation"].get(w.pair)
    if c is not None:
        pred_input=0.
        for t,weight in used:
            count=t["work"]["v_candidates"]
            linked=sum(r["v_lineage_candidates"] for r in t["rounds"])
            if count<=0 or linked/count<.85:
                pred_input+=weight*a2["v_input"]
                continue
            # Scale depth from the observed round positions, not total D
            # tokens (which count abandoned branches). With an interval
            # change, preserve semantic depth up to the declared round cap.
            scale=min(2.,max(.5,w.rounds/t["shape"][3]))
            length=sum(r["v_generator_lineage"]*scale for r in t["rounds"])/linked
            initial=w.initial_tokens or t["initial"]
            offset=c[0]+c[1]*initial+c[2]*length
            candidate_context=max(initial,offset)
            pred_input+=weight*a1["v_candidates"]*candidate_context
        a3["v_input"]=pred_input
    a4=dict(a3)
    # The joint estimate preserves an explicit candidate-weighted length
    # decomposition. A matched shape has a directly measured D baseline.
    # The shape fallback uses generation opportunities, like the prior A1.
    a4["d_tokens"]=sum(t["work"]["d_tokens"]*wt*demand.fitted_scale(t["shape"],w.shape,"d_tokens")
                       for t,wt in used)
    return dict(D0=a0,D1=a1,D2=a2,D3=a3,D4=a4)


def scout_update(historical, scouts, *, strength=8):
    """Shrink paired D-and-context updates towards the historical reference."""
    if not scouts:
        return dict(historical)
    actual=row_mean(scouts)
    gain=len(scouts)/(len(scouts)+strength)
    result={k:(1-gain)*historical[k]+gain*actual[k] for k in WORK_KEYS}
    return result


def early_forecast(rows, w, model, scouts, *, rounds=2, strength=8):
    """Use only the first K semantic rounds of separately profiled requests."""
    if w.algorithm!="beam" or not scouts or w.pair not in model["anchors"]:
        return rows
    used=demand.neighbors([dict(q,shape=tuple(q["shape"])) for q in model["anchors"][w.pair]],w.shape)
    out=dict(rows)
    shrink=len(scouts)/(len(scouts)+strength)
    for k in COUNTS:
        ref=sum(t["work"][k]*wt for t,wt in used)
        ref_first=sum(wt*sum(v.get(k,0) for v in t["rounds"] if 0<=v["round"]<rounds)
                      for t,wt in used)
        known=mean(sum(v.get(k,0) for v in x["rounds"] if 0<=v["round"]<rounds) for x in scouts)
        if ref_first>0 and ref>0 and rows[k]>0:
            mult=float(np.clip(known/ref_first,.25,4.))
            out[k]=rows[k]*(1-shrink+shrink*mult)
    return out


def unique_valid(rows):
    seen=set()
    valid=[]
    for x in rows:
        q=x["prompt_hash"]
        if x["valid"] and q not in seen:
            valid.append(x)
            seen.add(q)
    return valid


def forecast_metrics(points):
    summary={}
    for k in COUNTS:
        errors=[(x["pred"][k]-x["actual"][k])/x["actual"][k]
                for x in points if x["actual"][k]>0]
        if errors:
            summary[k]=dict(n_cells=len(errors),mape=mean(map(abs,errors)),
                            median=float(np.median(np.abs(errors))),p90=float(np.quantile(np.abs(errors),.90)),
                            signed_bias=mean(errors),underestimate=sum(x<0 for x in errors)/len(errors),
                            max_underestimation=max(0.,-min(errors)))
    return summary


def data_family(dataset):
    # Within a locked dataset, scout and target are disjoint manifest splits.
    if dataset.startswith("pdvu_"):
        return "_".join(dataset.split("_")[:2])
    return dataset


def evaluate(model, book, evaluation, scouts=()):
    seen=set()
    points=defaultdict(list)
    grouped=defaultdict(list)
    for r in scouts:
        if not usable(r):
            continue
        w=descriptor(r["meta"])
        grouped[w.pair,w.shape,data_family(r["meta"]["dataset"])].extend(r["requests"])
    for r in evaluation:
        m=r["meta"]
        if not r["requests"] or meta_id(m) in seen or m["pair"] not in book:
            continue
        if not m["warm"]["qualified"] or not m["warm"]["shape_jit_qualified"]:
            continue
        seen.add(meta_id(m))
        use=unique_valid(r["requests"])
        if len(use)<8:
            continue
        w=descriptor(m,mean(x["initial_tokens"] for x in r["requests"]))
        preds=estimate_components(model,book,w)
        candidates=unique_valid(grouped[w.pair,w.shape,data_family(m["dataset"])])
        overlap={x["prompt_hash"] for x in candidates}&{x["prompt_hash"] for x in r["requests"]}
        if overlap:
            raise ValueError("A scout prompt also appears in its target cohort.")
        for n in (4,8,16,32):
            if len(candidates)>=n:
                preds[f"D6_scout_{n}"]=scout_update(preds["D4"],candidates[:n])
                preds[f"D6_early_{n}"]=early_forecast(preds["D4"],w,model,candidates[:n])
        truth=row_mean(use)
        for label,pred in preds.items():
            points[label].append(dict(trace_key=m["trace_key"],pair=w.pair,workload=asdict(w),
                dataset=m["dataset"],n=len(use),offered=m["count"],unique_valid_fraction=len(use)/m["unique_problems"],
                source=m["path"],pred=pred,actual=truth))
    return {m:dict(cells=p,metrics=forecast_metrics(p)) for m,p in points.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("train","eval","scout"):
        p.add_argument("--"+k,type=Path,action="append",default=[])
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not a.train or not a.eval:
        p.error("Specify separate training and development/evaluation facts.")
    def rows(paths):
        return [r for path in paths for r in read(path) if r["requests"]]
    target=rows(a.eval)
    train=rows(a.train)
    # Historical reuse can share prompts across shapes. Exclude all such
    # target prompts, not just equal file names, before fitting this model.
    omit={x["prompt_hash"] for r in target for x in r["requests"]}
    fitted=fit(train,omit=omit)
    bundle=json.loads(a.bundle.read_text())
    report=evaluate(fitted,bundle["cost"]["demand"],target,rows(a.scout))
    save(a.out,dict(scope="DEVELOPMENT_OR_DECLARED_EVALUATION",model=fitted,report=report,
        input_sha256={str(x):sha(x) for x in [*a.train,*a.eval,*a.scout,a.bundle]},
        caveat="D0/D1 are the frozen historical baseline. Early-scout reconstruction consumes only early work "
               "from complete scouts. Charge full Native scout cost unless an actual early-stop run exists."))
    print(json.dumps({m:v["metrics"] for m,v in report.items()},sort_keys=True))


if __name__=="__main__":
    main()
