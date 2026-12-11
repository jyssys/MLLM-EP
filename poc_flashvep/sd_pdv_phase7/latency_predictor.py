"""Predict correlated serving latency and goodput from historical deployments."""

from dataclasses import asdict, dataclass
from math import log1p
from time import perf_counter

import numpy as np

from .candidate_registry import native_layout
from .history_dataset import summarize_inputs
from .service_demand_model import DemandFit


METRICS=("ttft_ms","tpot_ms","e2e_ms","request_burst_p95_ms")
DEFAULT_MISSING=(5e3,33.,1e4,150.)
FEATURE_KNOBS=("M0","M1","M2","M2_no_k","M2_no_acceptance","M2_average")


@dataclass(frozen=True)
class SLO:
    ttft_ms: float=5000.
    tpot_ms: float=33.
    burst_ms: float=150.
    e2e_slack_ms: float=5000.
    e2e_per_cap_ms: float=33.
    minimum: float=.90
    consider_burst: bool=True

    def pass_vector(self, values, caps, complete):
        limits=np.column_stack((np.full(len(values),self.ttft_ms),
                                np.full(len(values),self.tpot_ms),
                                self.e2e_slack_ms+np.asarray(caps)*self.e2e_per_cap_ms,
                                np.full(len(values),self.burst_ms)))
        if not self.consider_burst:
            return complete & np.all(values[:,:3]<=limits[:,:3],axis=1)
        return complete & np.all(values<=limits,axis=1)


def known_inputs(row):
    return [dict(input_tokens=r[0],cap=r[1],natural=bool(r[2]),domain=r[3]) for r in row["rows"]]


def feature_vector(method,k,layout,x,inputs,demand,knob):
    pg=layout.p*layout.p_tp or layout.budget
    vg=layout.dv*layout.dv_tp or layout.budget
    p_v_colocation=float(layout.family=="Agg")
    out=demand["out"]
    q=x["qps"]
    q_p=q/pg
    q_v=q/vg
    lp=log1p(q_p*x["input_mean"]/2000)
    lv=log1p(q_v*out["mean"]/120)
    f=[p_v_colocation,log1p(layout.budget),log1p(layout.agg),log1p(layout.p),log1p(layout.dv),
       log1p(layout.p_tp if layout.p else layout.agg_tp),log1p(layout.target_tp),
       log1p(x["input_mean"]/1024),log1p(x["input_p95"]/1024),log1p(out["mean"]/128),
       log1p(out["p95"]/128),log1p(x["n"]/64),log1p(x["arrival_window_s"]/20),
       log1p(q),log1p(q_p),log1p(q_v),lp,lv,p_v_colocation*lp,p_v_colocation*lv,
       lp*lv,lp**2,lv**2,x["natural"],float(x["arrival"]=="constant"),
       float(x["arrival"]=="bursty"),*x["domain"][:-1],
       log1p(x.get("interarrival_cv",1.)),log1p(x.get("interarrival_p95_ratio",3.)),
       log1p(x.get("burst8",1.5)),
       log1p(x["input_mean"]/1024)*float(layout.family=="P/DV")]
    if knob!="M0":
        a_load=demand["p_pressure"]+demand["dv_pressure"]
        f.extend([log1p(demand["dv_aggregate_gpu_ms_per_token"]),
                  log1p(demand["capacity"]["recent_capacity_tok_s_per_gpu"]/100),
                  log1p(demand["p_pressure"]),log1p(demand["dv_pressure"]),
                  log1p(demand["offered_token_ratio"]),
                  log1p(a_load)*p_v_colocation,max(0.,a_load-.85)**.5,
                  log1p(demand["kv_handoff_ms_estimate"]/50)])
    if knob not in {"M0","M1"}:
        f.extend([float(method=="dflash"),log1p(demand["cfg_k"]),
                  log1p(demand["batch_est"]),log1p(demand["round_gpu_ms"])])
        if knob!="M2_no_acceptance":
            a=demand["acceptance"]
            f.extend([log1p(demand["d_gpu_ms_per_token"]),log1p(demand["v_gpu_ms_per_token"]),
                      log1p(demand["rounds_per_request"]/40),
                      log1p(demand["round_overfill"]),log1p(a["rounds_per_token"])])
            f.extend([a["ratio"],a["tail_zero"],sum(a["prefix"][3:]),
                      log1p(a["committed"]),log1p(a["proposed"]),a["tail_zero"]*lv])
    return f


def cases_output(rows):
    return np.asarray([[np.nan if a is None else max(.02,a) for a in r[7]] for r in rows])


def pack_target(run):
    vector=cases_output(run["rows"])
    med=[]
    tail=[]
    for i in range(4):
        use=vector[np.isfinite(vector[:,i]),i]
        med.append(np.median(use) if use.size else DEFAULT_MISSING[i])
        tail.append(np.quantile(use,.95) if use.size else DEFAULT_MISSING[i])
    remain=max(.01,run["summary"]["first_arrival_to_drain_s"]-run["features"]["arrival_window_s"])
    y=np.r_[np.log(med),np.log(tail),np.log(remain)]
    # Retain joint ranks from real individual requests. Missing TPOT or gaps
    # are not converted to passing samples. Caps stay paired with latency.
    z=(np.log(vector)-y[:4])/np.maximum(.08,y[4:8]-y[:4])
    idx=np.floor(np.linspace(0,len(run["rows"])-1,min(len(run["rows"]),80))).astype(int)
    limits=np.asarray([r[1] for r in run["rows"]])[idx]
    ok=np.asarray([r[6] for r in run["rows"]],dtype=bool)[idx]
    return y,z[idx],limits,ok


class Learner:
    def __init__(self,runs,physical,knob="M2",blend=.50,ridge=4.0,kv=()):
        start=perf_counter()
        if knob not in FEATURE_KNOBS:
            raise ValueError("M3 uses the frozen M2 fit and oracle data only at evaluation.")
        if len(runs)<8:
            raise ValueError("Too few independent history cohorts for a latency fit.")
        self.knob,self.blend,self.ridge=knob,blend,ridge
        self.demand=DemandFit(runs,physical,kv)
        vec=[]
        self.samples=[]
        self.run_meta=[]
        for run in runs:
            layout=native_layout(run["layout"],run["budget"])
            x=run["features"]
            relevant=known_inputs(run)
            self.run_meta.append((run["method"],run["k"],layout.family,
                                  layout.name,layout.budget,x["natural"]))
            vec.append(self._vec(run["method"],run["k"],layout,x,relevant)[0])
            self.samples.append(pack_target(run))
        x=np.asarray(vec)
        self.center=x.mean(axis=0)
        self.scale=np.maximum(.15,x.std(axis=0))
        self.z=(x-self.center)/self.scale
        self.y=np.asarray([row[0] for row in self.samples])
        self.ybar=self.y.mean(axis=0)
        gram=self.z.T@self.z + np.eye(x.shape[1])*ridge
        self.beta=np.linalg.solve(gram,self.z.T@(self.y-self.ybar))
        self.duration_s=perf_counter()-start

    def _vec(self,method,k,lay,x,inputs,oracle=None):
        demand=self.demand.workload(method,k,lay,x,inputs,self.knob,oracle)
        return feature_vector(method,k,lay,x,inputs,demand,self.knob),demand

    def neighbors(self,dz,method,k,lay,natural):
        distance=np.sqrt(np.mean((self.z-dz)**2,axis=1))
        for i,(m,j,f,name,n,nat) in enumerate(self.run_meta):
            distance[i]+=.38*(f!=lay.family)+.18*(name!=lay.name)+.07*abs(n-lay.budget)
            distance[i]+=.12*abs(nat-natural)
            if self.knob!="M0":
                distance[i]+=.20*(m!=method)
                if self.knob!="M2_no_k":
                    distance[i]+=.10*(j!=k)
        idx=np.argsort(distance,kind="stable")[:min(12,len(distance))]
        joint=np.exp(-2.5*(distance[idx]-distance[idx[0]]))
        return idx,joint/joint.sum(),float(distance[idx[0]])

    def predict(self,method,k,lay,x,inputs,slo=SLO(),oracle=None,error_band=.05):
        v,d=self._vec(method,k,lay,x,inputs,oracle)
        dz=np.clip((np.asarray(v)-self.center)/self.scale,-5.,5.)
        idx,w,dist=self.neighbors(dz,method,k,lay,x["natural"])
        regression=self.ybar + dz@self.beta
        best=np.average(self.y[idx],axis=0,weights=w)
        alpha=self.blend if dist<1 else max(self.blend,.65)
        y=np.clip((1-alpha)*regression+alpha*best,-4,15)
        y[4:8]=np.maximum(y[:4]+.02,y[4:8])
        point=[]
        lo,hi=np.log(.02),np.log(600_000)
        target_caps=np.asarray([r["cap"] for r in inputs])
        for j in idx:
            _,r,c,ok=self.samples[j]
            estimate=np.exp(np.clip(y[:4]+np.clip(r,-8,8)*(y[4:8]-y[:4]),lo,hi))
            estimate[:,2]=np.maximum(estimate[:,0],estimate[:,2])
            # Map the historical budget quantiles to the declared target cap
            # distribution. Joint request residual vectors remain paired.
            sc=np.sort(c)
            ranks=(np.searchsorted(sc,c,"left")+np.searchsorted(sc,c,"right"))/(2*len(c))
            caps=np.quantile(target_caps,ranks)
            g=slo.pass_vector(estimate,caps,ok)
            point.append(float(g.mean()))
        p=float(np.dot(w,point))
        neighbor_spread=float(np.sqrt(np.average((np.asarray(point)-p)**2,weights=w)))
        band=max(error_band, .45*neighbor_spread, min(.20,.07*dist))
        drain=float(np.exp(y[8]))
        span=x["arrival_window_s"]+drain
        stat={m:dict(p50=float(np.exp(y[i])),p95=float(np.exp(y[4+i])))
              for i,m in enumerate(METRICS)}
        return dict(prediction=stat,slo_attainment=p,slo_goodput=x["n"]*p/span,
                    attainment_low=max(0.,p-band),attainment_high=min(1.,p+band),
                    effective_error_band=band,estimated_drain_s=drain,
                    history_distance=dist, modeled_demand=d,
                    uncertainty_scope="Empirical tolerance. Not a confidence interval.")

    def parameters(self):
        # The raw fitted corpus and frozen source hashes reproduce the joint
        # residual distribution. No request or label from the test set exists here.
        return dict(knob=self.knob, blend=self.blend,ridge=self.ridge,
                    coefficients=self.beta.tolist(),center=self.center.tolist(),
                    scale=self.scale.tolist(),mean_target=self.ybar.tolist(),
                    training_cohorts=len(self.samples),fitting_wall_s=self.duration_s,
                    qualified_physical_anchors=len(self.demand.physical),
                    acceptance_strata=len(self.demand.acceptance.raw))


def measured(run,slo=SLO()):
    rows=run["rows"]
    values=cases_output(rows)
    mask=slo.pass_vector(values,np.asarray([r[1] for r in rows]),
                         np.asarray([r[6] for r in rows],dtype=bool))
    n=int(mask.sum())
    total=len(rows)
    if slo==SLO() and n!=run["summary"]["slo_count"]:
        raise ValueError(f"SLO recomputation differs from the Native receipt: {run['path']}")
    return dict(attainment=n/total,goodput=n/run["summary"]["first_arrival_to_drain_s"],
                slo_count=n,offered=total,summary=run["summary"])
