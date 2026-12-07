"""Fixed, phase-proportional, and calibration-replay placement controls."""

from collections import defaultdict
from math import exp, log
from statistics import mean

from .demand import from_run, qualified
from .placement import TEMPLATES, from_measurement, partitions


def truth(row, work, base_accuracy=None):
    """Return metrics and the fixed service qualification for one measured arm."""
    if work.slo=="reasoning":
        d=next(x for x in row["service_deadlines"] if x["deadline_s"]==work.deadline)
        pass_rate=d["verified_or_cot_complete"]/row["count"]
        goodput=d["completion_goodput"]
        correct_goodput=d["correct_goodput"]
        slo_ok=pass_rate>=.9
    else:
        counted=row["interactive"]
        pass_rate=counted["verified_joint"]/row["count"]
        decode_pass_rate=counted["decode_pass"]/row["count"]
        goodput=counted["verified_joint"]/row["duration_s"]
        correct_goodput=counted["correct_goodput"]
        # Retain the old Decode guard, and require joint completion coverage too.
        slo_ok=decode_pass_rate>=.95 and pass_rate>=.9
    accuracy=row["accuracy"]
    quality_ok=base_accuracy is None or accuracy>=base_accuracy-.05-1e-9
    ok=slo_ok and quality_ok and qualified(row)
    stability=row.get("sustained",{}).get("label","CAPACITY_UNCERTAIN")
    return dict(goodput=goodput,correct_goodput=correct_goodput,p95_ms=row["final_ms"]["p95"],
                pass_rate=pass_rate,accuracy=accuracy,qualified_warm=qualified(row),
                slo_ok=slo_ok,quality_floor_ok=quality_ok,eligible=ok,stability=stability,
                sustained_eligible=ok and stability=="STABLE_OBSERVED",
                decode_pass_rate=row["interactive"]["decode_pass"]/row["count"])


def distance(a,b, *, replay=False):
    """Distance from public descriptors, not a test response or answer."""
    alg=3.*(a.algorithm!=b.algorithm)
    geom=sum(abs(log(x/y)) for x,y in zip(a.shape[1:],b.shape[1:],strict=True))
    load=abs(log(a.qps/b.qps))
    burst=.7*(a.arrival!=b.arrival) + 2.*abs(a.bon_share-b.bon_share)
    length=0. if replay else .55*abs(log(max(1,a.horizon)/max(1,b.horizon)))
    return alg+geom+1.5*load+burst+length


def empirical(rows, work, candidates, *, short_replay=False, exact_stage=False):
    """Interpolate measured calibration. The replay variant uses short cohorts."""
    eligible_ids={p.key for p in candidates}
    matching=defaultdict(list)
    for r in rows:
        if not qualified(r) or r["pair"]!=work.pair or r["budget"]!=work.budget:
            continue
        if short_replay and r["count"]>128:
            continue
        if exact_stage and r.get("dataset")!="cap_replay":
            continue
        placement=from_measurement(r)
        if placement.key not in eligible_ids or r.get("counter_period"):
            continue
        desc=from_run(r,work.deadline,slo=work.slo)
        score=distance(desc,work,replay=short_replay)
        if exact_stage and score>1e-9:
            continue
        t=truth(r,work)
        if t["p95_ms"] is None:
            continue
        matching[placement.key].append((score,r,t))
    result={}
    for key,rows in matching.items():
        ranked=sorted(rows,key=lambda x:(x[0],x[1]["path"]))
        closest=ranked[0][0]
        exact=[r for r in ranked if r[0]<1e-9]
        chosen=exact[:6] if exact else ranked[:4]
        weights=[exp(-2*(d-closest)) for d,_,_ in chosen]
        vals={k:sum(t[k]*w for (_,_,t),w in zip(chosen,weights,strict=True))/sum(weights)
              for k in ("goodput","correct_goodput","p95_ms","pass_rate","decode_pass_rate")}
        result[key]=dict(vals, distance=closest,paths=[x["path"] for _,x,_ in chosen],
                         source="MATCHED_DISJOINT_SHORT_ONLINE_REPLAY" if exact_stage else
                         "CALIBRATION_TRACE_INTERPOLATION")
    return result


def proportional(work, placements, service):
    """Best per-template rounding of the measured isolated service times."""
    if not placements or not any(service.values()):
        return {}
    output={}
    for c in placements:
        if c.template=="CONTROL":
            continue
        roles=next(rs for label,rs in TEMPLATES if label==c.template)
        if any(x is None or x<0 for x in service.values()):
            continue
        # Algorithm 2 first partitions on E/P/D service time, then merges E
        # with P or D. At budget two there cannot be three positive pools.
        rounded=partition_phase_counts(work.budget,service)
        ideal=[sum(rounded[x] for x in r) for r in roles] if rounded else [
            work.budget*sum(service[x] for x in r)/sum(service.values()) for r in roles]
        physical=[c.slots.count(r) for r in roles]
        error=sum((a-b)**2 for a,b in zip(ideal,physical,strict=True))
        v=dict(placement=c,rounding_error=error,ideal=ideal,phase_worker_counts=rounded or None)
        best=output.get(c.template)
        if best is None or (v["rounding_error"],c.key)<(best["rounding_error"],best["placement"].key):
            output[c.template]=v
    return output


def partition_phase_counts(budget,times):
    roles=("p","d","v")
    if budget<3 or sum(times.values())<=0:
        return {}
    total=sum(times.values())
    goal=tuple(budget*times[r]/total for r in roles)
    candidate=min(partitions(budget,3),
                  key=lambda xs:(sum((x-y)**2 for x,y in zip(xs,goal,strict=True)),xs))
    return dict(zip(roles,candidate,strict=True))


def fixed_layouts(rows, work, candidates):
    by_template=defaultdict(set)
    for p in candidates:
        by_template[p.template].add(p.key)
    same=[r for r in rows if qualified(r) and r["pair"]==work.pair and r["budget"]==work.budget
          and r.get("counter_period",0.)==0.]
    cells=defaultdict(list)
    for r in same:
        cells[r["trace_key"]].append((from_measurement(r).key,truth(r,work)))
    result={}
    for family,templates in (("B0_Agg",("T0",)),("B1_FixedHybrid",("T1",)),
                             ("B2_FixedFull",("T4",)),("B3_FixedPartial",("T2","T3"))):
        keys=set().union(*(by_template[t] for t in templates))
        scores=defaultdict(list)
        for vals in cells.values():
            if not keys or not keys<=set(k for k,_ in vals):
                continue
            ceiling=max(t["goodput"] for _,t in vals)
            if not ceiling:
                continue
            for k,t in vals:
                if k in keys:
                    scores[k].append(t["goodput"]/ceiling if t["eligible"] else 0.)
        if not scores:
            # Choose a default based on calibration coverage, not a test outcome.
            observed={k:[t for group in cells.values() for tag,t in group if k==tag] for k in keys}
            scores={k:[t["goodput"] if t["eligible"] else 0. for t in v] for k,v in observed.items() if v}
        if scores:
            k=min(scores,key=lambda k:(-mean(scores[k]),-len(scores[k]),k))
            result[family]=dict(key=k,calibration_cells=len(scores[k]),score=mean(scores[k]))
    return result


def rank_key(value):
    """Same target priority for estimated methods, with a 2% goodput tie considered later."""
    return (not value["feasible"],-value["goodput"],value["p95_ms"],value["key"])
