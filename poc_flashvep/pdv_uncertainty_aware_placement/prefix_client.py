"""Continue or stop native open-loop arrivals without restarting the serving workers."""

import asyncio
from copy import copy
import json
from math import isfinite, sqrt
from pathlib import Path
from time import monotonic

from ..pdv_capacity_aware_placement import online as old
from ..pdv_capacity_aware_placement.optimizer import sha
from ..pdv_dense_motivation import run as dense
from ..pdv_feedback_aware_placement import run as native
from .signals import LADDER, rates, snapshot


MODES = ("clean","record", "uniform", "generic", "queue", "verifier", "burst")


def parser():
    p = old.parser()
    p.add_argument("--prefix-config", type=Path)
    p.add_argument("--mix-frame-count",type=int)
    p.add_argument("--scout-rounds",type=int,
                   help="Stop only the disjoint profiling cohort before a later verification round.")
    return p


def validate(spec):
    if spec["mode"] not in MODES:
        raise ValueError("Unknown profile policy.")
    if (not isfinite(spec["deadline_s"]) or spec["deadline_s"] <= 0 or
            spec["min_rung"] not in LADDER or spec["max_rung"] not in LADDER or
            spec["min_rung"] > spec["max_rung"]):
        raise ValueError("Use a positive deadline and ordered measurement rungs.")
    return spec


def pass_interval(on_time, matured):
    # This interval is a bounded decision heuristic. The completed
    # requests are correlated. It is not a coverage claim.
    if not matured:
        return 0.,1.
    z=1.645
    p=on_time/matured
    center=(p+z*z/(2*matured))/(1+z*z/matured)
    reach=z*sqrt(p*(1-p)/matured+z*z/(4*matured*matured))/(1+z*z/matured)
    return max(0.,center-reach), min(1.,center+reach)


def stop_rule(spec, snapshots):
    now=snapshots[-1]
    rung=now["rung"]
    lower,upper=pass_interval(now["on_time_matured"],now["matured"])
    info=dict(matured_pass_bounds=[lower,upper],semantics="Decision heuristic, not an independent-sample CI.")
    if rung >= spec["max_rung"]:
        return dict(info, stop=True, reason="REGISTERED_FIDELITY_CAP")
    if spec["mode"] in ("record","uniform") or rung < spec["min_rung"]:
        return dict(info, stop=False, reason="FIXED_CONTINUATION")
    threshold=spec.get("pass_target",.90)
    if now["matured"] >= 16 and upper < threshold:
        return dict(info, stop=True, reason="MATURED_DEADLINE_FAILURE")
    recent=[rates(a,b) for a,b in zip(snapshots[-3:],snapshots[-2:])] if len(snapshots)>=3 else []
    if recent:
        # For each interval, compare growth with the actual offered rate
        # of that interval. A single burst does not prove instability.
        f=[r["outstanding_per_s"]/max(.001,r["offered_per_s"]) for r in recent]
        v=[r["v_outstanding_per_s"]/max(.001,r["offered_per_s"]) for r in recent]
        v_pressure=[r["v_outstanding_per_s"]/max(.001,r["v_submitted_per_s"]) for r in recent]
        info.update(outstanding_growth_fraction=f,v_outstanding_growth_per_arrival=v,
                    v_growth_per_v_submission=v_pressure)
        if spec["mode"] in ("queue","verifier","burst"):
            risk=all(x>spec.get("growth_floor",.10) for x in f)
            latent=spec["mode"] in ("verifier","burst") and (
                all(x>spec.get("stage_floor",.25) for x in v)
                and all(x>spec.get("v_fraction",.08) for x in v_pressure))
            clustered=(spec["mode"]=="burst" and
                now.get("recent_v_peak_to_mean",0.)>spec.get("burst_floor",4.) and max(v)>.25)
            if risk or latent or clustered:
                return dict(info, stop=False, reason="EXTEND_UNRESOLVED_BACKLOG_RISK")
    if now["matured"] >= spec.get("min_matured",24) and lower >= threshold:
        return dict(info, stop=True, reason="MATURED_DEADLINE_SUCCESS")
    return dict(info, stop=False, reason="INSUFFICIENT_OBSERVATION")


class Observable(dense.DenseSearch):
    def __init__(self, args, lanes, http, verifier, states):
        super().__init__(args,lanes,http,verifier)
        self.states=states

    async def search(self, row, out, ordinal):
        self.states[ordinal]=out
        return await super().search(row,out,ordinal)


class ScoutBoundary(Exception):
    pass


class EarlyScout(dense.DenseSearch):
    async def generation(self,row,node,**kw):
        if kw["round_id"]>=self.a.scout_rounds:
            kw["out"]["scout_boundary_reached"]=True
            raise ScoutBoundary("Registered scouting boundary.")
        return await super().generation(row,node,**kw)


async def early_scout(a,ready,rows,verifier,warm_rows):
    lanes=ready["lanes"]
    urls=[(k["role"],k["url"]) for k in lanes]
    tag=native.uuid4().hex[:12]
    when=old.offsets(a,len(rows))
    async with native.aiohttp.ClientSession(timeout=native.aiohttp.ClientTimeout(total=a.request_timeout),
                                           connector=native.aiohttp.TCPConnector(limit=0)) as http:
        cold=await native.metric_snapshot(http,urls)
        # Qualify the running Native generator and verifier with the same
        # full Search as a full-scout control. Charge loading and warm-up.
        warm=[]
        engine=dense.DenseSearch(a,lanes,http,verifier)
        groups=old.warm_schedule(a,len(warm_rows))
        for start,deltas in groups:
            t=monotonic()
            warm.extend(await asyncio.gather(*(engine.request(warm_rows[j],t+off,j,tag+"-warm")
                                               for j,off in enumerate(deltas,start))))
        before=await native.metric_snapshot(http,urls)
        zero=monotonic()+.35
        engine=EarlyScout(a,lanes,http,verifier)
        seen=await asyncio.gather(*(engine.request(r,zero+at,i,tag)
                                    for i,(r,at) in enumerate(zip(rows,when,strict=True))))
        after=await native.metric_snapshot(http,urls)
    for r in seen:
        if r.get("scout_boundary_reached") and r.get("error","").startswith("ScoutBoundary:"):
            r.update(status="SCOUT_CENSORED",error=None)
    summary=dict(offered=len(rows),scout_censored=sum(r["status"]=="SCOUT_CENSORED" for r in seen),
                 naturally_complete=sum(r["status"]=="OK" for r in seen),
                 errors=sum(r["status"]=="FAILED" for r in seen))
    return dict(zero=zero,offsets_s=when,rows=seen,summary=summary,metrics_cold=cold,metrics_before=before,
        metrics_after=after,dense_client_sha256=native.sha(dense.__file__),scout_receipt=dict(
            scope="NATIVE_PARTIAL_SCOUT_NOT_ONLINE_EVALUATION",verification_rounds=a.scout_rounds,
            manifest_sha256=sha(a.manifest),warm_complete=sum(r["status"]=="OK" and r["verified"] for r in warm),
            **summary),
        warm=[dict(id=r["id"],status=r["status"],verified=r["verified"]) for r in warm])


async def serve(a, ready, rows, verifier, warm_rows):
    if a.scout_rounds:
        return await early_scout(a,ready,rows,verifier,warm_rows)
    if not a.prefix_config:
        return await old.serve(a,ready,rows,verifier,warm_rows)
    spec=validate(json.loads(a.prefix_config.read_text()))
    if len(rows)!=spec["max_rung"] or a.active_gen_gpu is not None:
        raise ValueError("Provide a complete maximum cohort and no experimental generator routing.")
    when=old.offsets(a,len(rows))
    lanes=ready["lanes"]
    urls=[(k["role"],k["url"]) for k in lanes]
    measured_mix=old.mix_indices(a.mix_frame_count or len(rows),a.bon_fraction,a.arrival_seed+911)
    warm_mix=old.mix_indices(len(warm_rows),a.bon_fraction,a.arrival_seed+912)
    tag=native.uuid4().hex[:12]
    states={}
    tasks=[]
    decisions=[]
    counters=[]
    async with native.aiohttp.ClientSession(
        timeout=native.aiohttp.ClientTimeout(total=a.request_timeout),
        connector=native.aiohttp.TCPConnector(limit=0),
    ) as http:
        warm_main=dense.DenseSearch(a,lanes,http,verifier)
        main=Observable(a,lanes,http,verifier,states)
        warm_aux,aux=warm_main,main
        if a.bon_fraction:
            bon=copy(a)
            bon.algorithm,bon.terminal_every="bon",0
            warm_aux=dense.DenseSearch(bon,lanes,http,verifier)
            aux=Observable(bon,lanes,http,verifier,states)
            warm_aux.active=warm_main.active
            aux.active=main.active
        cold=await native.metric_snapshot(http,urls)
        warm=[]
        warm_groups=old.warm_schedule(a,len(warm_rows))
        for first,group in warm_groups:
            t=monotonic()
            warm.extend(await asyncio.gather(*(
                (warm_aux if j in warm_mix else warm_main).request(warm_rows[j],t+dt,j,tag+"-warm")
                for j,dt in enumerate(group,first))))
        before=await native.metric_snapshot(http,urls)
        zero=monotonic()+.35
        stop=asyncio.Event()
        observer=asyncio.create_task(old.sample(http,lanes,a.counter_period,stop,counters)) if a.counter_period else None
        async def dispatch(r,at,i):
            output=await (aux if i in measured_mix else main).request(r,at,i,tag)
            output["observed_complete"]=monotonic()
            states[i]=output
            return output
        def observe(rung):
            start=monotonic()
            now=dict(rung=rung,**snapshot(states.values(),zero=zero,cut=start,deadline=spec["deadline_s"],
                                         add_burst=spec["mode"]=="burst"))
            decisions.append(now)
            action=stop_rule(spec,decisions)
            now.update(action=action,decision_overhead_s=monotonic()-start)
            print(json.dumps({"prefix_checkpoint":now},separators=(",",":")),flush=True)
            return action["stop"]
        try:
            for i,(row,delay) in enumerate(zip(rows,when,strict=True)):
                at=zero+delay
                await asyncio.sleep(max(0.,at-monotonic()))
                if spec["mode"]!="clean" and i in LADDER and observe(i):
                    break
                states[i]={"scheduled":at}
                tasks.append(asyncio.create_task(dispatch(row,at,i)))
            if spec["mode"]!="clean" and len(tasks)==spec["max_rung"]:
                observe(len(tasks))
            answers=await asyncio.gather(*tasks)
        finally:
            stop.set()
            if observer:
                await observer
        after=await native.metric_snapshot(http,urls)
    n=len(answers)
    return dict(zero=zero,offsets_s=when[:n],rows=answers,
        summary=native.remeasure(answers,zero,len(ready["requested_gpus"])),
        metrics_cold=cold,metrics_before=before,metrics_after=after,
        dense_client_sha256=native.sha(dense.__file__),capacity_counters=counters,
        profile_receipt=dict(evidence="ACTUAL_NATIVE_PREFIX_OBSERVATION",planned=len(rows),
            submitted=n,config=spec,config_sha256=sha(a.prefix_config),checkpoints=decisions),
        capacity_client=dict(counter_period=a.counter_period,client_source_sha256=native.sha(__file__),
            warm_open_loop=a.warm_open_loop,warm_groups=warm_groups,
            search_by_arrival=["bon" if i in measured_mix else a.algorithm for i in range(n)],
            arrival_file_sha256=native.sha(a.arrival_file) if a.arrival_file else None),
        warm=[dict(id=x["id"],status=x["status"],error=x.get("error"),verified=x["verified"],
            generator_worker_pairs=[[g.get("p_worker"),g.get("d_worker")] for g in x["generations"] if g.get("ended")],
            verification_workers=[g.get("verifier_index") for g in x["verifications"] if g.get("ended")]) for x in warm])


def main():
    p=parser()
    a=p.parse_args()
    if (a.counter_period!=0 and a.counter_period<2) or not 0<=a.bon_fraction<1:
        p.error("Use a counter period of at least two seconds and a mixed share below one.")
    if a.bon_fraction and (a.algorithm!="beam" or a.terminal_every):
        p.error("Mix Beam and terminal Best-of-N with the declared search budgets.")
    if a.scout_rounds is not None and (a.prefix_config or a.algorithm!="beam" or a.bon_fraction or
            not 0<a.scout_rounds<(a.rounds+a.verify_every-1)//a.verify_every
            or not a.manifest.stem.endswith("_scout")):
        p.error("Early stopping is allowed only on a disjoint Beam scouting cohort.")
    if a.prefix_config:
        spec=validate(json.loads(a.prefix_config.read_text()))
        if a.count!=spec["max_rung"] or (a.mix_frame_count is not None and a.mix_frame_count<a.count):
            p.error("Use the declared maximum and a spanning mixture frame.")
    native.parser, native.serve=parser,serve
    native.main()


if __name__=="__main__":
    main()
