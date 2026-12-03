"""Analyze measured capped branch lengths and leak-free remaining work features."""
from bisect import bisect_right
import argparse
from collections import defaultdict
import itertools
import json
from math import log1p, sqrt
from pathlib import Path
import random
from statistics import mean, median, stdev

import numpy as np

from .quality import load_gzip
from ..pd_prefill_acceleration_composability.benchmark import percentile


def log_icc(groups):
    groups=[[log1p(len(b["token_ids"])) for b in r["branches"]] for r in groups if len(r["branches"])>1]
    m=len(groups)
    if m<2:
        return None
    total=sum(map(len,groups))
    mus=[mean(a) for a in groups]
    center=sum(sum(a) for a in groups)/total
    between=sum(len(a)*(m-center)**2 for a,m in zip(groups,mus,strict=True))/(len(groups)-1)
    within=sum(sum((x-m)**2 for x in a) for a,m in zip(groups,mus,strict=True))/(total-len(groups))
    k=(total-sum(len(a)**2 for a in groups)/total)/(len(groups)-1)
    random_intercept=max(0,(between-within)/k)
    return dict(prompts=len(groups),between_variance=random_intercept,within_variance=within,
                icc=random_intercept/(random_intercept+within) if random_intercept+within else None)


def describe(rows):
    complete=[r for r in rows if r["status"]=="OK"]
    uncensored=[r for r in complete if all(b["finish_reason"]!="length" for b in r["branches"])]
    grouped=[]
    for r in complete:
        y=[len(b["token_ids"]) for b in r["branches"]]
        grouped.append(dict(id=r["id"],task=r["task"],mean=mean(y),median=median(y),stdev=stdev(y) if len(y)>1 else 0,
                            cv=stdev(y)/mean(y) if len(y)>1 else 0,max_over_median=max(y)/median(y),
                            censored=sum(b["finish_reason"]=="length" for b in r["branches"]),
                            lengths=y,completion_ms=[b["completion_ms"] for b in r["branches"]]))
    values=[x for r in grouped for x in r["lengths"]]
    return dict(rows=grouped,mean=mean(values),p50=median(values),p90=percentile(values,.9),p95=percentile(values,.95),
                p99=percentile(values,.99),censored_branches=sum(r["censored"] for r in grouped),
                num_branches=len(values),median_within_cv=median(r["cv"] for r in grouped),
                median_max_over_median=median(r["max_over_median"] for r in grouped),
                icc_capped=log_icc(complete),icc_fully_uncensored_prompts=log_icc(uncensored))


def observation_rows(rows):
    result=[]
    for r in rows:
        if r["status"]!="OK":
            continue
        for me in r["branches"]:
            for step in (64,256,512,1024,2048,4096):
                if len(me["times"])<=step:
                    continue
                now=me["times"][step-1]
                peers=[b for b in r["branches"] if b is not me]
                seen=[b for b in peers if b["completion_ms"]<=now]
                completed_mean=mean(log1p(len(b["times"])) for b in seen) if seen else 0
                sibling_counts=[bisect_right(b["times"],now) for b in peers]
                f=me.get("features",{}).get(str(step),{})
                result.append(dict(id=r["id"],task=r["task"],branch=me["index"],step=step,
                                   remaining=len(me["times"])-step,
                                   prompt=log1p(r["input_tokens"]),progress=log1p(step),
                                   completed_siblings=len(seen),completed_mean=completed_mean,
                                   sibling_progress=log1p(mean(sibling_counts)) if sibling_counts else 0,
                                   feature_available=bool(f),eos_visible=f.get("visible_eos_p") is not None,
                                   eos=f.get("visible_eos_p") or 0, entropy=f.get("entropy_lower") or 0,
                                   confidence=f.get("top_p1") or 0))
    return result


def predict(train,test,columns):
    if not columns:
        return np.full(len(test),median(r["remaining"] for r in train))
    if columns in (["step_median"],["task_step_median"]):
        by_task=columns==["task_step_median"]
        key=lambda r:(r["task"],r["step"]) if by_task else r["step"]
        steps=defaultdict(list)
        for r in train:
            steps[key(r)].append(r["remaining"])
        baselines={k:median(v) for k,v in steps.items()}
        fallback=median(r["remaining"] for r in train)
        return np.asarray([baselines.get(key(r),fallback) for r in test])
    x=np.asarray([[r[k] for k in columns] for r in train],float)
    b=np.asarray([[r[k] for k in columns] for r in test],float)
    center,spread=x.mean(0),x.std(0)
    spread[spread==0]=1
    def intercept(z):
        return np.column_stack([np.ones(len(z)),(z-center)/spread])
    a=intercept(x)
    r=intercept(b)
    penalty=np.eye(a.shape[1])*4.0
    penalty[0,0]=0
    y=np.log1p([v["remaining"] for v in train])
    theta=np.linalg.solve(a.T@a+penalty,a.T@y)
    return np.maximum(0,np.expm1(r@theta))


def proposals():
    return {
        "GlobalMedian":[],
        "StepMedian":["step_median"],
        "TaskStepMedian":["task_step_median"],
        "Prompt":["prompt"],
        "Generated":["prompt","progress"],
        "ObservedSiblings":["prompt","progress","completed_siblings","completed_mean","sibling_progress"],
        "Confidence":["prompt","progress","confidence","entropy","feature_available","eos_visible","eos"],
        "Combined":["prompt","progress","completed_siblings","completed_mean","sibling_progress",
                    "confidence","entropy","feature_available","eos_visible","eos"]
    }
def assess(train,test):
    y=np.asarray([r["remaining"] for r in test])
    evidence=[]
    for name,cols in proposals().items():
        yhat=predict(train,test,cols)
        error=np.abs(y-yhat)
        evidence.append(dict(name=name,mae=float(error.mean()),rmse=float(np.sqrt(((y-yhat)**2).mean())),
                             p90_abs_error=float(np.quantile(error,.9)),n=len(test)))
    return evidence


def grouped_crossfit(rows):
    tasks=defaultdict(set)
    for r in rows:
        tasks[r["task"]].add(r["id"])
    fold=[set() for _ in range(5)]
    seed=random.Random(20788)
    for task in sorted(tasks):
        ids=sorted(tasks[task])
        seed.shuffle(ids)
        for i,prompt in enumerate(ids):
            fold[i%len(fold)].add(prompt)
    results=defaultdict(list)
    for group in fold:
        train=[r for r in rows if r["id"] not in group]
        test=[r for r in rows if r["id"] in group]
        y=np.asarray([r["remaining"] for r in test])
        for name,cols in proposals().items():
            results[name].extend(np.abs(y-predict(train,test,cols)).astype(float).tolist())
    return dict(scope="cross-fit by prompt; TaskStepMedian assumes benchmark task identity is available",
                folds=[sorted(group) for group in fold],
                metrics=[dict(name=name,n=len(error),mae=mean(error),p90_abs_error=percentile(error,.9))
                         for name,error in results.items()])


def make_oracle(rows):
    result=[]
    for r in rows:
        if r["status"]!="OK" or not 2<=len(r["branches"])<=8:
            continue
        values=[len(b["token_ids"]) for b in r["branches"]]
        for count in (2,3):
            by_index=[0]*count
            for n,value in enumerate(values):
                by_index[n%count]+=value
            # Exact minimum of maximum token mass, not a GPU latency model.
            best=max(by_index)
            for assignment in itertools.product(range(count),repeat=len(values)-1):
                loads=[0]*count
                loads[0]=values[0]
                for l,value in zip(assignment,values[1:],strict=True):
                    loads[l]+=value
                best=min(best,max(loads))
            result.append(dict(id=r["id"],devices=count,rr_max=max(by_index),best_max=best,
                               gain=1-best/max(by_index)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--heldout",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=load_gzip(a.raw)["rows"]
    data=describe(rows)
    data["by_task"]={task:describe([r for r in rows if r["task"]==task])
                     for task in sorted({r["task"] for r in rows if r["status"]=="OK"})}
    train,test=observation_rows(rows),[]
    data["grouped_crossfit"]=grouped_crossfit(train)
    if a.heldout:
        test=observation_rows(load_gzip(a.heldout)["rows"])
        assert not {r["id"] for r in train}&{r["id"] for r in test}
        split="separate source prompts"
    else:
        ids=sorted({r["id"] for r in train})
        random.Random(188821).shuffle(ids)
        excluded=set(ids[:max(1,len(ids)//3)])
        test=[r for r in train if r["id"] in excluded]
        train=[r for r in train if r["id"] not in excluded]
        split="prompt-level split"
    data.update(prediction=dict(target="observed remaining work up to EOS or cap, not uncensored survival length",
                                train_prompts=len({r["id"] for r in train}), test_prompts=len({r["id"] for r in test}),
                                split=split, features_test_fraction=mean(r["feature_available"] for r in test),
                                eos_in_topk_fraction=mean(r["eos_visible"] for r in test),metrics=assess(train,test)),
                oracle=dict(scope="OFFLINE_ORACLE: minimize maximum capped output-token mass. No latency claim.",
                            rows=make_oracle(rows)))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(data,indent=2)+"\n")
    print({k:v for k,v in data.items() if k not in ("rows","oracle")},flush=True)


if __name__=="__main__":
    main()
