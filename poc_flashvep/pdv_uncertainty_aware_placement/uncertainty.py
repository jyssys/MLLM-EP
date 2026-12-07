"""Preserve joint forecast errors from distinct workload calibration blocks."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from math import exp, log
from pathlib import Path
from statistics import mean

import numpy as np

from ..pdv_capacity_aware_placement import demand
from ..pdv_capacity_aware_placement.optimizer import save, sha
from .joint import descriptor, estimate_components, fit, read, row_mean, unique_valid, usable
from .trace_facts import COUNTS


def cluster(entry):
    m=entry["meta"]
    # Merge different seeds, QPS and architectures from the same source.
    return m["pair"],m["dataset"]


def calibration(train, book):
    grouped=defaultdict(list)
    for r in train:
        if usable(r):
            grouped[cluster(r)].append(r)
    out=[]
    for key,held in sorted(grouped.items()):
        excluded={x["prompt_hash"] for r in held for x in r["requests"]}
        base=fit([r for k,rows in grouped.items() if k!=key for r in rows],omit=excluded)
        if key[0] not in base["anchors"]:
            continue
        by_shape=defaultdict(dict)
        meta={}
        for r in held:
            w=descriptor(r["meta"])
            for x in unique_valid(r["requests"]):
                by_shape[w.shape].setdefault(x["prompt_hash"],x)
            meta[w.shape]=r["meta"]
        for shape, items in by_shape.items():
            if len(items)<8:
                continue
            vals=list(items.values())
            w=descriptor(meta[shape],mean(x["initial_tokens"] for x in vals))
            a=row_mean(vals)
            p=estimate_components(base,book,w)["D4"]
            err={k:log(a[k]/p[k]) for k in COUNTS if min(a[k],p[k])>0}
            if not err.get("d_tokens") and "d_tokens" not in err:
                continue
            out.append(dict(pair=w.pair,group=list(key),shape=list(shape),size=len(vals),
                            initial_tokens=w.initial_tokens,residual=err))
    return out


def scenarios(residuals, w, point, *, method="paired", cap=48, seed=5):
    relevant=[r for r in residuals if r["pair"]==w.pair and r["shape"][0]==w.algorithm]
    # Below three workload blocks do not borrow unrelated verifier units.
    if len({tuple(r["group"]) for r in relevant})<3:
        return []
    base=[]
    group=defaultdict(list)
    for r in relevant:
        group[tuple(r["group"])].append(r)
    for entries in group.values():
        take=demand.neighbors([dict(e,shape=tuple(e["shape"])) for e in entries],w.shape)
        base.append({k:sum(t["residual"].get(k,0.)*weight for t,weight in take) for k in COUNTS})
    d=np.asarray([[item[k] for k in COUNTS] for item in base[:cap]])
    if method=="independent":
        rng=np.random.default_rng(seed)
        d=np.column_stack([rng.permutation(d[:,i]) for i in range(len(COUNTS))])
    elif method!="paired":
        raise ValueError("Compare paired vectors with independent matched marginals.")
    return [{**point,**{k:point[k]*exp(float(v)) for k,v in zip(COUNTS,e,strict=True)}} for e in d]


def bands(samples):
    return {k:[float(q) for q in np.quantile([x[k] for x in samples],[.10,.50,.90])] for k in COUNTS} if samples else {}


def evaluation(entries, fitted, book, residuals):
    rows=[]
    for r in entries:
        m=r["meta"]
        eligible=unique_valid(r["requests"])
        if len(eligible)<8 or not all(m["warm"][k] for k in ("qualified","shape_jit_qualified")):
            continue
        w=descriptor(m,mean(x["initial_tokens"] for x in r["requests"]))
        p=estimate_components(fitted,book,w)["D4"]
        b=bands(scenarios(residuals,w,p))
        rows.append(dict(source=m["path"],workload=asdict(w),actual=row_mean(eligible),
                         forecast=p,uncertainty=b,scope="EMPIRICAL_CALIBRATION_NOT_DISTRIBUTION_FREE"))
    return rows


def metrics(rows):
    out={}
    for k in COUNTS:
        n=below=cover=0
        widths=[]
        for r in rows:
            value=r["actual"][k]
            if k not in r["uncertainty"] or value<=0:
                continue
            l,_,h=r["uncertainty"][k]
            cover+=l<=value<=h
            below+=h<value
            n+=1
            widths.append((h-l)/value)
        if n:
            out[k]=dict(n=n,coverage=cover/n,upper_underestimation=below/n,mean_width_over_actual=mean(widths))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,action="append",required=True)
    p.add_argument("--eval",type=Path,action="append",default=[])
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    target=[r for f in a.eval for r in read(f) if r["requests"]]
    book=json.loads(a.bundle.read_text())["cost"]["demand"]
    hashes={x["prompt_hash"] for r in target for x in r["requests"]}
    train=[dict(r,requests=[x for x in r["requests"] if x["prompt_hash"] not in hashes])
           for f in a.train for r in read(f) if r["requests"] and
           r["meta"]["pair"] in book and cluster(r) not in {cluster(t) for t in target}]
    point=fit(train)
    residual=calibration(train,book)
    test=evaluation(target,point,book,residual)
    report=dict(scope="DEVELOPMENT_UNCERTAINTY",joint_model=point,residuals=residual,
        calibration_groups=len({tuple(x["group"]) for x in residual}),
        evaluation=test,interval_metrics=metrics(test),
        input_sha256={str(x):sha(x) for x in [*a.train,*a.eval,a.bundle]},
        caveat="Intervals use calibration workload blocks; their width and observed coverage are empirical. "
               "The method has no coverage guarantee under distribution shift.")
    save(a.out,report)
    print(report["calibration_groups"],report["interval_metrics"])


if __name__=="__main__":
    main()
