"""Recompute paired serving and quality comparisons from native traces."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.serve import write
from .aggregate import read, serial_ci


METRIC = {"final_p95":("time_to_vote_ms","p95"), "ttft_p95":("ttft_ms","p95"),
          "tpot_p95":("tpot_ms","p95"),"tbt_p99":("tbt_ms","p99"),
          "verified_goodput":("verified_goodput",)}


def cell(summary,key):
    for j in key:
        summary=summary.get(j,{})
    return summary


def paired_quality(starts,field):
    differences=defaultdict(list)
    for cand,ref in starts:
        baseline={r["id"]:bool(r.get(field,False)) for r in ref["rows"]}
        for row in cand["rows"]:
            if field=="schema_pass" and row["dataset"]=="freeform":
                continue
            differences[row["id"]].append(int(bool(row.get(field,False)))-int(baseline[row["id"]]))
    scores=[mean(each) for each in differences.values()]
    rng=Random(418503)
    resamples=[mean(rng.choices(scores,k=len(scores))) for _ in range(4000)]
    return dict(unique_requests=len(scores),delta_pp=100*mean(scores),
                ci95_pp=[100*percentile(resamples,t) for t in (.025,.975)])


def compare(pairs, field, metrics=METRIC):
    for cand,base in pairs:
        if (cand["manifest_sha256"]!=base["manifest_sha256"] or
            [r["id"] for r in cand["rows"]]!=[r["id"] for r in base["rows"]] or
            cand["settings"]["arrival_seed"]!=base["settings"]["arrival_seed"] or
            cand["settings"]["qps"]!=base["settings"]["qps"]):
            raise ValueError("Unpaired manifests or arrival settings.")
        # Host start time differs. Normalize arrivals to the first request.
        for l,r in zip(cand["rows"],base["rows"],strict=True):
            if abs((l["scheduled"]-cand["zero"])-(r["scheduled"]-base["zero"]))>1e-5:
                raise ValueError("The actual offered arrival traces differ.")
    out={}
    for name,key in metrics.items():
        values=[(cell(c["summary"],key),cell(r["summary"],key)) for c,r in pairs]
        ratios=[a/b for a,b in values if isinstance(a,(float,int)) and isinstance(b,(float,int)) and b>0]
        out[name]=dict(ratios=ratios,paired_values=values,ci95=serial_ci(ratios)
                       if len(ratios)==len(pairs) else None)
    exact=total=0
    for a,b in pairs:
        for l,r in zip(a["rows"],b["rows"],strict=True):
            if "selected_text" in l and "selected_text" in r:
                total+=1
                exact+=l["selected_text"]==r["selected_text"]
    return dict(n_independent_server_pairs=len(pairs),performance=out,quality=paired_quality(pairs,field),
                exact_selected_text=[exact,total],
                decode_pass=[[c["summary"]["decode_pass"],b["summary"]["decode_pass"],
                             c["summary"]["offered"]] for c,b in pairs])


def as_pairs(cand,base,ref_c,ref_b):
    return [(read(x),read(y)) for i in range(3)
            if (x:=cand(i,ref_c)).is_file() and (y:=base(i,ref_b)).is_file()]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    out={}
    for sub,refs in (("confirm3",("dedicated_v","pd_pd_v","replicated")),
                     ("confirm2",("pv_d","pd_v","replicated"))):
        def point(i,k):
            first=a.root/f"pdv/{sub}/r{i}_{k}/bon4_matched.json.gz"
            retry=a.root/f"pdv/{sub}_retry/r{i}_{k}/bon4_matched.json.gz"
            return first if first.is_file() else retry
        for j,k in enumerate(refs):
            for baseline in refs[j+1:]:
                values=as_pairs(point,point,k,baseline)
                if values:
                    out[f"A:{sub}:{k}/{baseline}"]=compare(values,"correct")
    lazy_dirs=[a.root/"pdv/specscale_batch_proxy/dedicated_v",
               a.root/"pdv/specscale_batch_repeat/start_1",
               a.root/"pdv/specscale_batch_repeat/start_2"]
    lazy=[(read(d/"on.json.gz"),read(d/"off.json.gz")) for d in lazy_dirs
          if (d/"on.json.gz").is_file() and (d/"off.json.gz").is_file()]
    if lazy:
        out["A:lazy_verify:on/off"]=compare(lazy,"correct")
    c_metrics={k:v for k,v in METRIC.items() if k!="verified_goodput"}
    c_metrics["free_tbt_p99"]=("by_dataset","freeform","tbt_ms","p99")
    c_metrics["free_tpot_p95"]=("by_dataset","freeform","tpot_ms","p95")
    for part in ("p_d","pd_pd"):
        point=lambda i,k:a.root/f"grammar/native_repeat_mixed/s{i}-{part}/{k}.json.gz"
        values=as_pairs(point,point,"structured","plain")
        if values:
            out[f"C:native:{part}:structured/plain"]=compare(values,"schema_pass",c_metrics)
    native_a=out.get("C:native:pd_pd:structured/plain")
    native_p=out.get("C:native:p_d:structured/plain")
    if native_a and native_p:
        aa=native_a["performance"]["free_tbt_p99"]["ratios"]
        pp=native_p["performance"]["free_tbt_p99"]["ratios"]
        if len(aa)==len(pp)==3:
            interaction=[p/a for p,a in zip(pp,aa,strict=True)]
            out["C:native:PD_over_Agg_interaction"]=dict(ratio_of_ratios=interaction,ci95=serial_ci(interaction))
    point=lambda i,k:a.root/f"grammar/sglang_jump_clean128/s{i}-{k}/result.json.gz"
    for base in ("off","overlap"):
        values=as_pairs(point,point,"on",base)
        if values:
            out[f"C:legacy:on/{base}"]=compare(values,"schema_pass",c_metrics)
    write(a.out,out)


if __name__=="__main__":
    main()
