"""Separate external reproduction, correctness, and common-platform serving."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.evaluation import csv_write
from ..sd_pdv_phase8.serving import summarize


PINS = {
    "MineDraft": ("MineDraft","272c8556797495fe9c9f6a3008337bcd5cc2d031"),
    "StarSD": ("StarSD","3a661436ca123c273d983e2963e70b9c3dabc837"),
    "SwiftSpec": ("SwiftSpec","d1697270050fb184d0b270f83592d30523ae64a0"),
    "SPECTRE": ("SPECTRE","1a8520879c53462b7ac1861d3aad7de4bf5860d4"),
}


def replay_records(raw):
    for path in sorted((raw/"plans").glob("*.results.jsonl")):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            yield r|{"scope":path.name.removesuffix(".results.jsonl")}


def discover_failure(d):
    pattern=r"OutOfMemoryError|ModuleNotFoundError|ImportError|RuntimeError|AssertionError|TypeError|ValueError"
    found=[]
    for p in sorted(d.glob("*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if re.search(pattern,line):
                found.append(line.strip()[:300])
    return found[-4:]


def full_pair(a,b,index,output="output_ids"):
    left={index(x):x for x in a}
    right={index(x):x for x in b}
    if len(left)!=len(a) or len(right)!=len(b) or left.keys()!=right.keys():
        return dict(matched_requests=len(left.keys()&right.keys()),exact=0,status="HOLD_TRACE_MATCH")
    n=sum(bool(left[k].get(output)) and left[k].get(output)==right[k].get(output)
          and left[k].get("status","OK")=="OK" and right[k].get("status","OK")=="OK"
          for k in left)
    return dict(matched_requests=len(left),exact=n,
                status="OFFICIAL_CORRECTNESS_QUALIFIED" if len(left) and n==len(left) else "HOLD_CORRECTNESS")


def span_union(intervals):
    lo=hi=None
    busy=0
    for x,y in sorted(intervals):
        if hi is None or x>hi:
            if hi is not None:
                busy+=hi-lo
            lo,hi=x,y
        elif y>hi:
            hi=y
    return busy+((hi-lo) if hi is not None else 0)


def nsys_activity(path):
    # Restrict the denominator to the annotated steady window.
    with sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        try:
            marks=list(db.execute(
                "SELECT n.start, n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id "
                "WHERE COALESCE(n.text,s.value)='phase10-window' AND n.end>n.start"))
            if len(marks)!=1:
                return None
            lo,hi=marks[0]
            cur=db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end>? AND start<?",
                           (lo,hi))
            kernels=[(max(lo,x),min(hi,y)) for x,y in cur if x is not None and y is not None]
        except sqlite3.Error:
            return None
    return dict(window_s=(hi-lo)/1e9, kernel_records=len(kernels), kernel_active=span_union(kernels)/(hi-lo))


def star_profile(raw):
    names=("official_star_vicuna_same_ar_clean_a","official_star_vicuna_same_ar_profile",
           "official_star_vicuna_same_ar_clean_b")
    locations=[raw/"runs"/x for x in names]
    if not all((p/"reference_result.json").is_file() for p in locations):
        return []
    clean,probe,repeat=[read(p/"reference_result.json") for p in locations]
    dt=lambda a,b:abs(a/b-1)
    drift=dt(repeat["e2e_p95_ms"],clean["e2e_p95_ms"])
    overhead=max(dt(probe["e2e_p95_ms"],x["e2e_p95_ms"]) for x in (clean,repeat))
    output=True
    for target in ("target0","target1"):
        u,v,w=[read(p/f"{target}.serving.json") for p in locations]
        output &= all(full_pair(u,t,lambda row:row["index"])["status"]=="OFFICIAL_CORRECTNESS_QUALIFIED"
                      for t in (v,w))
    data=[]
    for path in sorted(locations[1].glob("*.sqlite")):
        stat=nsys_activity(path)
        if stat:
            data.append(stat|dict(process=path.stem,clean_drift=drift,profile_change=overhead,
                repeats_exact=output,source=str(path),evidence="QUALIFIED_PHYSICAL_REFERENCE"
                if drift<=.05 and overhead<=.05 and output and
                   probe["ar_exact"]==probe["ar_checked"]>0 else "DIAGNOSTIC"))
    return data


def external(raw):
    summaries,online=[],[]
    records={r["name"]:r for r in replay_records(raw)}
    mine_ar=[r for r in (raw/"runs").glob("*mine*ar*")]
    spectre_ar=[r for r in (raw/"runs").glob("*spectre*ar*")]
    for name, record in records.items():
        if not name.startswith("official_"):
            continue
        d=raw/"runs"/name
        family=next((x for mode,x in (("mine","MineDraft"),("star","StarSD"),("swift","SwiftSpec"),
                    ("spectre","SPECTRE")) if name.startswith("official_"+mode)),None)
        if not family:
            continue
        status="NOT_RUN" if "exit_status" not in record else "HOLD_ENVIRONMENT"
        common=dict(run=name,system=family,scope=record["scope"],raw=str(d),
                    seq_mode="OFFICIAL_RUNTIME_REFERENCE",same_platform=False)
        if (d/"reference_result.json").is_file():
            file=d/"reference_result.json"
            y=read(file)
            common["artifact_sha256"]=digest(file)
            status=y.get("status","REFERENCE_ONLY")
            if family=="StarSD":
                gate=(y.get("ar_exact")==y.get("ar_checked",0)>0 and y.get("ar_contract")=="same-target")
                common.update({k:y.get(k) for k in ("ar_exact","ar_checked","ar_contract","profile_window",
                                                     "offered","completed","actual_gpus")})
                status="OFFICIAL_CORRECTNESS_QUALIFIED" if gate else "REFERENCE_ONLY"
                online.append(common|y|dict(evidence=status))
            elif family=="SPECTRE":
                status="REFERENCE_ONLY"
                ref=max((read(x/"reference_result.json") for x in spectre_ar
                          if (x/"reference_result.json").is_file()),default=None,
                        key=lambda r:len(r.get("rows",[])))
                if y["role"]=="spectre" and ref:
                    common.update(full_pair(ref["rows"],y["rows"],lambda r:(r["id"],r["source"])))
                    status=common["status"]
                online.extend(common|r|dict(evidence=status,service=service,role=y["role"],budget=len(y["gpus"]))
                              for service,r in y["services"].items())
            elif family=="SwiftSpec":
                common.update(y)
        elif (d/"engine"/"result.json").is_file():
            file=d/"engine"/"result.json"
            y=read(file)
            data=read(d/"engine"/"plan.json")
            role=data["requests"]["role"]
            status="REFERENCE_ONLY"
            common.update(artifact_sha256=digest(file),role=role,actual_gpus=data["active_gpu_count"],
                          tetris_requested=data["requests"]["tetris"])
            ref=next((read(x/"engine"/"result.json") for x in mine_ar if
                      x.is_dir() and (x/"engine"/"result.json").is_file()),None)
            if ref and role!="ar" and ref["rows"] and y["rows"]:
                common.update(full_pair(ref["rows"],y["rows"],lambda r:r["id"]))
                status=common["status"]
            online.append(common|(y.get("summary") or {})|dict(evidence=status))
        summaries.append(common|dict(evidence=status,exit_status=record.get("exit_status"),
                                     failure=discover_failure(d) if status=="HOLD_ENVIRONMENT" else []))
    return summaries,online


def common_tp(raw,gates):
    names=("agg_tp2","agg_tp4","agg_tp8","pv_tp2_d","pv_tp4_d")
    for source in sorted((raw/"runs").glob("tp_online_*/*/0*_0.json")):
        r=summarize(source,raw)
        data=read(source)
        l=r["layout"]
        key=(data["method"],data["k"],r["budget"],l)
        if l not in names:
            continue
        yield r|dict(system="Agg+TP" if l.startswith("agg") else "PV/D+TP",
                     evidence="COMMON_PLATFORM_QUALIFIED" if gates.get(key) else "HOLD_CORRECTNESS",
                     source=str(source))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--correctness",type=Path,action="append",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows,online=external(a.raw)
    receipts=[r for path in a.correctness for r in read(path)]
    joined=defaultdict(list)
    for r in receipts:
        if r.get("method") in ("dflash","eagle3"):
            joined[r["method"],r["k"],r["budget"],r["layout"]].append(r["qualified"])
    qualified={k:all(r) for k,r in joined.items()}
    physical=star_profile(a.raw)
    a.out.mkdir()
    columns={"external_baseline_reproduction":rows,"external_baseline_online_results":online+
         list(common_tp(a.raw,qualified)),"external_physical_activity":physical}
    for name,values in columns.items():
        csv_write(a.out/(name+".csv"),values or [{"evidence":"NOT_RUN"}])
    write(a.out/"external_baseline_registry.json",dict(pinned=PINS,attempts=rows,
        common_tp=[dict(method=m,k=k,budget=n,layout=l,status="QUALIFIED_SAME_TP_GREEDY"
                    if ok else "HOLD_CORRECTNESS") for (m,k,n,l),ok in sorted(qualified.items())],
        note="A native TP4 recheck does not remove inherited instability. It needs an independent resolution."))
    write(a.out/"tp_correctness_receipts.json",receipts)
    print("External attempts:",len(rows),"physical observations:",len(physical),flush=True)


if __name__=="__main__":
    main()
