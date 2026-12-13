"""Qualify KV and recurrent-boundary components without a paired causal claim."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ..sd_pdv_phase6.account import examine
from ..sd_pdv_phase7.common import digest, origin, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.accounting import read_arm
from ..sd_pdv_phase8.correctness import comparison, references
from ..sd_pdv_phase8.summary import document_ci


def exact_ar(data, refs):
    modes=defaultdict(int)
    src=set()
    for row in data["rows"]:
        mode, paths=comparison(row,refs)
        modes[mode]+=1
        src.update(paths)
    return dict(exact=sum(modes[k] for k in ("EXACT_CONTRACT","EXACT_FIXED_CAP_PREFIX")),
                offered=len(data["rows"]),outcomes=dict(modes),sources=sorted(src))


def estimate(rows):
    if not rows:
        return dict(mean_ms=None,ci95_ms=None,requests=0,unique_documents=0)
    return dict(mean_ms=mean(r["ms"] for r in rows),
                ci95_ms=document_ci(rows,lambda r:r["ms"]),
                requests=len(rows),unique_documents=len({r["document"] for r in rows}))


def host_kv(raw,refs):
    for root in sorted((raw/"runs").glob("physical_kv_*")):
        if not root.is_dir():
            continue
        folder=root/"2p_1dv"
        if not all((folder/f"00_w6_{part}.json").is_file() for part in (0,1,2)):
            yield dict(run=root.name,component="KV",evidence="HOLD_MEASUREMENT"),[]
            continue
        try:
            groups,_,errors=examine(folder)
            for record in groups:
                source=Path(record["source"])
                active=read(source)
                check=exact_ar(active,refs)
                rows=[dict(ordinal=i,document=origin(x),ms=y["kv_exposed_ns"]/1e6)
                      for i,(x,y) in enumerate(zip(active["rows"],record["rows"],strict=True))
                      if y.get("matched") and y.get("kv_exposed_ns") is not None]
                gate=record["gate"]
                ok=(gate["valid_request_accounting"] and not errors and
                    check["exact"]==check["offered"]==len(rows)>0)
                yield dict(run=root.name,component="KV",qps=record["qps"],source=str(source),
                    source_sha256=digest(source),evidence="QUALIFIED_HOST_COMPONENT" if ok else "DIAGNOSTIC",
                    metric="kv_need to kv_scheduler_ready",observer="host_only",
                    observer_gate=gate,target_ar=check,trace_errors=errors)|estimate(rows),rows
        except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
            yield dict(run=root.name,component="KV",evidence="HOLD_MEASUREMENT",error=str(exc)),[]


def remote_component(name,source,refs):
    try:
        cohort,items,qualification=read_arm(source.parent)
        check=exact_ar(cohort,refs)
        rows=[dict(ordinal=i,document=origin(cohort["rows"][i]),ms=row["dv_noncompute_boundary_ms"])
              for i,(row,_) in sorted(items.items()) if row["dv_noncompute_boundary_ms"] is not None]
        ok=qualification["phase8_gate"] and check["exact"]==check["offered"]>0
        devices=qualification.get("devices",{})
        activity={}
        for role in ("draft","target"):
            group=[devices[g]["active_fraction"] for g in qualification.get(role+"_device_ids",{})
                   if g in devices]
            activity[role+"_kernel_active_percent"]=100*mean(group) if group else None
        return dict(run=name,component="DV",qps=cohort["qps"],source=str(source),
            source_sha256=digest(source),evidence="QUALIFIED_REMOTE_COMPONENT" if ok else "DIAGNOSTIC",
            metric="Non-compute D/V transition boundary",observer="physical",
            observer_gate=qualification,target_ar=check,
            physical_window_s=qualification.get("window_ns",0)/1e9)|estimate(rows)|activity,rows
    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        return dict(run=name,component="DV",evidence="HOLD_MEASUREMENT",error=str(exc)),[]


def remote_boundary(raw,refs):
    for path in sorted((raw/"accounted").glob("physical_lb_*.json")):
        meta=read(path)
        if not meta["qualified"] and meta["remote"].get("phase8_gate"):
            yield remote_component(path.stem,Path(meta["remote"]["source"]),refs)
    for run in sorted((raw/"runs").glob("physical_dv_*")):
        if run.is_dir():
            yield remote_component(run.name,run/"2pv_1d"/"00_w6_1.json",refs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("raw","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--reference",action="append",type=Path,required=True)
    a=p.parse_args()
    refs=defaultdict(list)
    for base in a.reference:
        for k,z in references(base).items():
            refs[k].extend((cap,tok,str(base/path)) for cap,tok,path in z)
    items=list(host_kv(a.raw,refs))+list(remote_boundary(a.raw,refs))
    a.out.mkdir()
    summary=[r for r,_ in items]
    csv_write(a.out/"independent_components.csv",summary or [{"evidence":"UNMEASURED"}])
    csv_write(a.out/"independent_component_requests.csv",
        [dict(run=note["run"],evidence=note["evidence"],component=note["component"])|r
         for note,rows in items for r in rows] or [{"evidence":"UNMEASURED"}])
    write(a.out/"independent_component_qualification.json",dict(items=summary,
        scope="Component-specific evidence. Do not pair with another cohort or treat as a causal decomposition."))


if __name__=="__main__":
    main()
