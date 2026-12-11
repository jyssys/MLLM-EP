"""Estimate accepted prefixes and committed progress from past requests."""

from collections import defaultdict
from math import log2
import numpy as np


def size_bin(n):
    return int(log2(max(1,n)))//2


def normal(value):
    count=float(sum(value))
    if count<=0:
        return np.zeros(len(value))
    return np.asarray(value,dtype=float)/count


def training_labels(runs):
    previous=set()
    for run in sorted(runs,key=lambda r:r["epoch"]):
        for row in run["rows"]:
            length,cap,natural,domain,_,out,ok,_,spec,h=row
            k=run["k"]
            key=(run["method"],k,h,cap,natural)
            if not ok or key in previous:
                continue
            previous.add(key)
            yield run["method"],k,length,cap,natural,domain,out,spec


class HistoricalAcceptance:
    def __init__(self,runs):
        out,raw=defaultdict(list),defaultdict(list)
        self.excluded_stats=0
        for m,k,length,cap,natural,domain,committed,observed in training_labels(runs):
            if natural:
                out[domain,size_bin(length)].append(committed/max(cap,1))
            if observed is None or not k:
                continue
            steps,proposals,accepted,hist=observed
            if steps<1 or proposals<1 or committed<1 or len(hist)>k+1:
                self.excluded_stats+=1
                continue
            # Keep committed progress separate from accepted Draft tokens.
            # The first committed token is not attributed to a Verify round.
            progress=max(1.,(committed-1)/steps)
            hist=(list(hist)+[0]*16)[:16]
            raw[m,k,domain,size_bin(length),bool(natural)].append(
                np.r_[accepted/proposals,progress,proposals/steps,normal(hist)])
        self.out={key:(len(v),float(np.mean(v)),float(np.quantile(v,.95)))
                  for key,v in out.items()}
        self.raw={key:(len(v),np.mean(v,axis=0)) for key,v in raw.items()}

    def output(self,inputs):
        def estimate(r):
            if not r["natural"]:
                return r["cap"],r["cap"]
            key=(r["domain"],size_bin(r["input_tokens"]))
            selected=[(n,m,h) for (d,b),(n,m,h) in self.out.items() if d==key[0]]
            share=sum(n*m for n,m,_ in selected)/max(1,sum(n for n,_,_ in selected)) if selected else .55
            tail=sum(n*h for n,_,h in selected)/max(1,sum(n for n,_,_ in selected)) if selected else .9
            if key in self.out:
                n,m,h=self.out[key]
                share=(n*m+12*share)/(n+12)
                tail=(n*h+12*tail)/(n+12)
            return max(1.,share*r["cap"]), min(r["cap"],max(1.,tail*r["cap"]))
        vals=np.asarray([estimate(r) for r in inputs])
        return dict(mean=float(np.mean(vals[:,0])),p50=float(np.quantile(vals[:,0],.50)),
                    p95=float(max(np.quantile(vals[:,0],.95),np.mean(vals[:,1]))))

    def estimate(self,method,k,inputs,mode="conditioned"):
        if method=="ar":
            return dict(ratio=0.,committed=1.,rounds_per_token=1.,proposed=0.,
                        prefix=[1.]+[0.]*15,tail_zero=1.,support=0)
        compatible=[(key,n,vec) for key,(n,vec) in self.raw.items()
                    if key[0]==method and (k is None or key[1]==k)]
        if not compatible:
            # This state is visible to the optimizer. It is not a measurement.
            return dict(ratio=.22,committed=1.8,rounds_per_token=1/1.8,proposed=k or 5,
                        prefix=[.5,.25,.25]+[0.]*13,tail_zero=.5,support=0)
        n=sum(n for _,n,_ in compatible)
        base=sum(n0*vec for _,n0,vec in compatible)/n
        if mode=="average":
            value=base
        else:
            pred=[]
            weights=[]
            for item in inputs:
                loc=size_bin(item["input_tokens"])
                match=[(n0/(1+abs(key[3]-loc))**2,vec)
                       for key,n0,vec in compatible if
                       key[2]==item["domain"] and key[4]==item["natural"]]
                exact=sum(w for w,_ in match)
                pred.append((sum(w*v for w,v in match)+25*base)/(exact+25))
                weights.append(max(1,item["cap"]))
            value=np.average(pred,axis=0,weights=weights)
        return dict(ratio=float(value[0]),committed=float(value[1]),
                    rounds_per_token=float(1/value[1]),proposed=float(value[2]),
                    prefix=value[3:].tolist(),tail_zero=float(value[3]),support=n)
