"""CPU-only common-scope replay of the published PV/D captures."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import numpy as np

from ..sd_pdv_phase4.physical import unpack_native
from ..sd_pdv_phase6.account import Trace, qualified_cohort, to_ns
from ..sd_pdv_phase6.device import clocks
from ..sd_pdv_phase7 import communication_accounting as phys
from ..sd_pdv_phase7.common import read, write
from ..sd_pdv_phase8.accounting import edge_ranges, ranges, scheduled_candidate_steps
from ..sd_pdv_phase8.intervals import duration, intersect, subtract, union
from ..sd_pdv_unified_motivation.analysis import NORMAL, DRAFT, activities, match_device_edges, packets


def ms(ns):
    return ns / 1e6


def owner_filtered(path, tags, workers, lo, hi):
    x=unpack_native(path,tags,workers,lo,hi)
    worker=workers[path.stem]
    roles=((worker["uuid"],{"TARGET","SAMPLE","ACCEPT","ROLLBACK","POSTPROCESS","SCHED_INPUT"}),
           (worker["draft_uuid"],DRAFT|{"D_FEATURE"}))
    for uid,kinds in roles:
        ids=[d for d,name in x["mapping"].items() if name==uid]
        markers=[m for m,v in x["ranges"].items() if v["label"] in kinds]
        x["markers"][~np.isin(x["records"]["device"],ids)&np.isin(x["markers"],markers)]=0
    return x


def replay(task):
    name,folder,ordinals=task
    part,=folder.glob("0*_1.json")
    cohort,gate=qualified_cohort(folder,part)
    if "window" not in cohort:
        cohort["window"]=[min(r["scheduled"] for r in cohort["rows"]),max(r["done"] for r in cohort["rows"])]
    workers={f"gpu{s['gpu']}":s for s in read(folder/"plan.json")["servers"]}
    draft={s["draft_uuid"] for s in workers.values() if s.get("draft_uuid")}
    trace=Trace.read(folder)
    paths=sorted(folder.glob("gpu*.csv"))
    packed=name.startswith("packed")
    with patch.object(phys,"unpack_native",owner_filtered if packed else unpack_native):
        lo,hi,marks=phys.kernel_marks(folder,cohort,draft,trace)
    assert not trace.errors and gate["passed"]
    tag,_,faults,_=activities(paths,workers,lo,hi) if packed else ({},{},[],{})
    assert not faults
    framed,_=packets(folder) if packed else ({},{})
    rows=[]
    observed=[]
    timeline={}
    for i in ordinals:
        r=cohort["rows"][i]
        before,after=to_ns(r["scheduled"]),to_ns(r["done"])
        assert r["status"]=="OK" and lo<=before<after<=hi
        req=trace.alias(r["emitter_id"])
        marks_r=marks[req]
        cyc=phys.position_cycles(marks_r,[],cohort["k"])
        common=ranges(marks_r,phys.COMMON)
        one=duration(subtract(edge_ranges(cyc.values()),common))
        v=sum(c["v_to_d"]["noncommon_gap_ceiling_ns"] for c in cyc.values())
        d=sum(c["d_to_v"]["noncommon_gap_ceiling_ns"] for c in cyc.values())
        assert one==v+d, (name,i,one,v,d)
        init_gaps,links=match_device_edges(marks_r)
        init=subtract(intersect(init_gaps.get("initial_p_to_d",[]),[(before,after)]),ranges(marks_r,NORMAL))
        expanded=duration(union(subtract(edge_ranges(cyc.values()),common)+init))
        eligible=max(0,scheduled_candidate_steps(trace,req)-1)
        assert len(cyc)<=eligible
        out=sha256(','.join(map(str,r["output_ids"])).encode()).hexdigest()
        identity=(r["prompt_sha256"],out,r["input_tokens"],len(r["output_ids"]),cohort["k"])
        rows.append(dict(ordinal=i,prompt_hash=identity[0],eligible=eligible,cycles=len(cyc),
            v_ns=v,d_ns=d,recurrent_ns=one,expanded_ns=expanded,initial_only_ns=expanded-one,
            initial_observed=bool(init_gaps.get("initial_p_to_d")),
            linked=len(links),proposal_frames=len(framed.get(req,())),
            raw_ns=sum(c[s]["gap_ns"] for c in cyc.values() for s in ("v_to_d","d_to_v"))))
        for pos,c in cyc.items():
            sig=tuple((n,tuple(toks)) for n,toks in c["shape"])
            observed.append((identity+pos+sig,(i,c)))
        timeline[i]={"verify":ranges(marks_r,{"V"}),"draft":ranges(marks_r,{"D"}),
                     "common":common,"peer":union(x for m in tag.get(req,()) for x in m["peer"])}
    counts=Counter(m["kind"] for values in marks.values() for m in values)
    anchor={p.name:{"ratio":clocks(p)[3],"status":clocks(p)[0].get("status"),
                    "error_ns":clocks(p)[0].get("clock_error_ns")} for p in paths}
    return rows, observed, {"scope":str(folder),"gate":gate,"clock":anchor,
        "marks":dict(counts),"configuration":{k:cohort.get(k) for k in
            ("method","k","workload","qps","arrival","arrival_seed","manifest_sha256")},
        "offered":len(cohort["rows"]),"window_ns":[lo,hi]}, timeline


def timing(c):
    return [c[k]["gap_ns"] for k in ("v_to_d","d_to_v")]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("phase8","unified","selection","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    primary=read(a.selection)["selected"]["primary"]
    tasks=[]
    historic={}
    for label,scope in (("actor","confirm_bridge_1k1024_r2"),("peer","runtime_peer")):
        ref=read(a.phase8/"accounted_final"/(scope+".json"))
        assert ref["qualified"]
        historic[label]=ref
        tasks.append((label,a.phase8/"runs"/scope/"pv_shared_ref",[r["ordinal"] for r in ref["pairs"]]))
    tasks.append(("packed",a.unified/"runs"/primary["scopes"]["b"]/"pv_d",list(map(int,primary["ordinals"]))))
    with ProcessPoolExecutor(max_workers=3) as pool:
        outputs=list(pool.map(replay,tasks))
    summary={}
    indexed={}
    context={}
    for (label,_,_),(rows,events,receipt,sources) in zip(tasks,outputs,strict=True):
        rounds=sum(x["cycles"] for x in rows)
        if label in historic:
            assert all(isclose_float(ms(x["recurrent_ns"]),y["remote"]["dv_noncompute_boundary_ms"])
                       for x,y in zip(rows,historic[label]["pairs"],strict=True))
        original=(mean(r["remote"]["dv_extended_remote_boundary_ms"] for r in historic[label]["pairs"])
                  if label in historic else read(a.selection)["primary"]["b"]["expanded"]["expanded_ms"])
        if label=="packed":
            official=read(a.selection)["primary"]["b"]["expanded"]["previous_pure_recurrent_ns"]
            assert isclose_float(ms(mean(x["recurrent_ns"] for x in rows)),ms(official))
        summary[label]=dict(receipt,original_ms=original,n=len(rows),rounds=rounds,
            denominator=sum(x["eligible"] for x in rows),coverage=rounds/sum(x["eligible"] for x in rows),
            initial_count=sum(x["initial_observed"] for x in rows),linked=sum(x["linked"] for x in rows),
            request_rows=rows,per_round_ms=ms(sum(x["recurrent_ns"] for x in rows)/rounds),
            **{k.removesuffix("_ns")+"_ms":ms(mean(r[k] for r in rows)) for k in
                ("v_ns","d_ns","recurrent_ns","expanded_ns","raw_ns","initial_only_ns")})
        by_key=defaultdict(list)
        for key,event in events:
            by_key[key].append(event)
        indexed[label]=by_key
        context[label]=sources
    matched={}
    timelines={}
    for labels in (("actor","packed"),("peer","packed"),("actor","peer","packed")):
        maps=[indexed[x] for x in labels]
        keys=sorted(set.intersection(*(set(x) for x in maps)))
        groups=[(key,z) for key in keys for z in zip(*(x[key] for x in maps))]
        id_="_".join(labels)
        matched[id_]=dict(n=len(groups),documents=len({x[0][0] for x in groups}),arms={})
        if not groups:
            continue
        for j,label in enumerate(labels):
            xs=[z[j][1] for _,z in groups]
            matched[id_]["arms"][label]={k:ms(fn(x)) for k,x,fn in (
                ("raw_median_ms",[sum(timing(c)) for c in xs],median),
                ("raw_mean_ms",[sum(timing(c)) for c in xs],mean),
                ("v_gap_mean_ms",[timing(c)[0] for c in xs],mean),
                ("d_gap_mean_ms",[timing(c)[1] for c in xs],mean),
                ("common_rule_mean_ms",[sum(c[s]["noncommon_gap_ceiling_ns"] for s in ("v_to_d","d_to_v")) for c in xs],mean))}
        # Use the central deterministic identity, never rank on performance.
        key,rows=groups[len(groups)//2]
        excerpt={}
        for label,(ordinal,c) in zip(labels,rows,strict=True):
            start,zero,b,d,e=c["points_ns"]
            z=e+500000
            bands=context[label][ordinal]|{"gap":[(zero,b),(d,e)]}
            excerpt[label]=dict(ordinal=ordinal,points_ms=[ms(x-zero) for x in c["points_ns"]],
                spans={k:[[ms(l-zero),ms(r-zero)] for l,r in intersect(v,[(start,z)])] for k,v in bands.items()})
        timelines[id_]=dict(position=key[5:9],shape=key[9:],arms=excerpt)
    write(a.out,dict(results=summary,matched=matched,timelines=timelines))
    for k,v in summary.items():
        print(k,v["n"],v["rounds"],v["denominator"],round(v["recurrent_ms"],3),round(v["expanded_ms"],3))
    for k,v in matched.items():
        print(k,v)


def isclose_float(x,y):
    return abs(x-y)<1e-6


if __name__=="__main__":
    main()
