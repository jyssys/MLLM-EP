"""Predict requested phase work using only historical search outcomes."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil, exp, isfinite, log
from statistics import mean, median

from .measure import DEADLINE_GRID, WORK_KEYS


@dataclass(frozen=True)
class Workload:
    pair: str
    algorithm: str
    width: int
    interval: int
    rounds: int
    fanout: int
    qps: float
    offered: int
    deadline: int
    budget: int
    arrival: str = "poisson"
    bon_share: float = 0.
    initial_tokens: float | None = None
    slo: str = "reasoning"
    configuration: str = "controlled"

    def __post_init__(self):
        if self.deadline not in DEADLINE_GRID or (self.slo=="interactive" and self.deadline!=60):
            raise ValueError(f"Use a measured reasoning deadline from {DEADLINE_GRID}, or 60 s for Interactive.")
        if (min(self.width,self.interval,self.rounds,self.fanout,self.qps,self.offered)<=0
                or not isfinite(self.qps)
                or self.budget not in (2,3,4,6,8) or not 0<=self.bon_share<1
                or self.slo not in ("reasoning","interactive")
                or self.configuration not in ("controlled","best_tuned")):
            raise ValueError("Invalid deployment workload.")

    @property
    def horizon(self):
        return (self.offered-1)/self.qps

    @property
    def shape(self):
        return self.algorithm,self.width,self.interval,self.rounds,self.fanout


def from_run(r, deadline=30, *, slo="reasoning"):
    """Construct only the public test descriptor. Do not copy an outcome."""
    s=r["settings"]
    return Workload(r["pair"],s["algorithm"],s["width"],s["verify_every"] or 1,
                    s["rounds"],s["fanout"],r["qps"],r["count"],deadline,r["budget"],
                    arrival=r.get("arrival_kind","poisson"),bon_share=s.get("bon_fraction") or 0.,slo=slo)


def qualified(r):
    warm=r["warm"]
    return (warm["qualified"] and warm["shape_jit_qualified"] and
            r["scope"]!="FIXED_REPLAY" and r.get("run_purpose")!="SHAPE_PREPARATION")


def work_shape(shape):
    """Count declared opportunities, not completed candidates or GPU work."""
    name,width,interval,rounds,fanout=shape
    if name=="cot":
        return dict(p=1.,d=1.,groups=0.,candidates=0.)
    if name=="bon":
        return dict(p=1.,d=float(width),groups=1.,candidates=float(width))
    check=ceil(rounds/interval)
    branch=fanout*(1+width*max(0,check-1))
    # A branch after the first paragraph in a verification group expands
    # with fanout one. This is a scale feature, not an exact upper bound.
    gen=branch+(interval-1)*branch
    return dict(p=gen+1.,d=gen+1.,groups=check+1.,candidates=branch+1.)


def fitted_scale(source, target, key):
    k = ("p" if key.startswith("p_") else "d" if key=="d_tokens" else
         "groups" if key in ("blocking_v","v_calls") else "candidates")
    a,b=work_shape(source)[k],work_shape(target)[k]
    return min(8.,max(.125,b/a)) if a else 0.


def neighbors(anchors, want):
    def distance(x):
        got=x["shape"]
        # Separate BoN, semantic Beam, and branching. Cross-family fallback
        # occurs only when the target family has no calibration.
        return 4.*(got[0]!=want[0])+sum(abs(log(a/b)) for a,b in zip(got[1:],want[1:],strict=True))
    ranked=sorted(anchors,key=lambda x:(distance(x),x["shape"]))
    if distance(ranked[0])==0:
        return [(ranked[0],1.)]
    close=[x for x in ranked if x["shape"][0]==want[0]][:3] or ranked[:2]
    weights=[exp(-2*distance(x)) for x in close]
    return [(x,w/sum(weights)) for x,w in zip(close,weights,strict=True)]


def fit(rows):
    stores=defaultdict(list)
    for r in rows:
        if (not qualified(r) or r["count"]>128 or r["qps"]<=0
                or r.get("counter_period") or (r["settings"].get("bon_fraction") or 0.)>0):
            continue
        valid=(r["complete"] if r["algorithm"]=="cot" else r["verified"])/r["count"]
        if valid<.9:
            # Saturation may defer, drop or censor expensive work.
            continue
        if not all(r["per_verified_work"].get(k,{}).get("mean") is not None for k in WORK_KEYS):
            continue
        shape=from_run(r).shape
        stores[r["pair"],shape].append(r)
    data=defaultdict(list)
    for (pair,shape), samples in stores.items():
        low=min(x["qps"] for x in samples)
        c=[x for x in samples if x["qps"]<=low*1.15]
        # Hold the weighting to a cohort, not the number of deployment arms.
        unique=defaultdict(list)
        for r in c:
            unique[r["trace_key"]].append(r)
        work={k:mean(mean(x["per_verified_work"][k]["mean"] for x in jobs)
                     for jobs in unique.values()) for k in WORK_KEYS}
        variation={k:median((r["per_verified_work"][k]["p95"] or 0.)/
                            max(1.,r["per_verified_work"][k]["mean"])
                            for r in c) for k in WORK_KEYS}
        inp=mean(r["distributions"]["initial_prompt_tokens_offered"]["mean"] for r in c)
        data[pair].append(dict(shape=list(shape),work=work,p95_over_mean=variation,
                               initial_tokens=inp,source_qps=low,paths=sorted(x["path"] for x in c),
                               cohorts=len(unique)))
    return dict(data)


def estimate(book,w,*,search_aware=True):
    if w.pair not in book:
        raise ValueError(f"{w.pair} needs native demand calibration. No zero-shot claim is made.")
    if w.bon_share:
        a=estimate(book,replace(w,bon_share=0.),search_aware=search_aware)
        b=estimate(book,replace(w,algorithm="bon",interval=1,bon_share=0.),search_aware=search_aware)
        return dict(work={k:(1-w.bon_share)*a["work"][k]+w.bon_share*b["work"][k] for k in WORK_KEYS},
                    uncertainty={k:max(a["uncertainty"][k],b["uncertainty"][k]) for k in WORK_KEYS},
                    matches=[*a["matches"],*b["matches"]], extrapolated=a["extrapolated"] or b["extrapolated"],
                    notes="Mixture of predicted Semantic Beam and terminal Best-of-N.")
    anchors=[dict(x,shape=tuple(x["shape"])) for x in book[w.pair]]
    if search_aware:
        used=neighbors(anchors,w.shape)
    else:
        candidates=[x for x in anchors if x["shape"][0]!="cot"] if w.algorithm!="cot" else [
            x for x in anchors if x["shape"][0]=="cot"]
        candidates=candidates or anchors
        used=[(x,1/len(candidates)) for x in candidates]
    values={}
    for key in WORK_KEYS:
        values[key]=sum(x["work"][key]*weight*(fitted_scale(x["shape"],w.shape,key)
                        if search_aware else 1.) for x,weight in used)
    extrapolated=not any(x["shape"]==w.shape for x,_ in used)
    if w.initial_tokens is not None and w.initial_tokens>0:
        ref=sum(x["initial_tokens"]*weight for x,weight in used)
        ratio=max(.5,min(2.,w.initial_tokens/max(1,ref)))
        before=values["p_initial"]
        values["p_initial"]*=ratio
        values["p_input"]+=values["p_initial"]-before
    if w.algorithm=="cot":
        for key in WORK_KEYS:
            if key.startswith("v_") or key=="blocking_v":
                values[key]=0.
    return dict(work=values,
                uncertainty={k:max(1.,sum(x["p95_over_mean"][k]*weight for x,weight in used))
                             for k in WORK_KEYS},
                matches=[dict(shape=x["shape"],weight=weight,paths=x["paths"]) for x,weight in used],
                extrapolated=extrapolated,
                notes="Logical context tokens and completed search work, not GPU seconds.")
