"""Build start-level tables from campaign receipts without pooling requests."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .analyze_native import bootstrap_start_ratio,flatten,serve_stats
from ..pd_tts_salience_workload_reduction.quality import load_gzip
from ..pd_tts_salience_workload_reduction.serve import sha,write


PRIMARY=(
    ("ttft_ms","p95"),("tpot_ms","p95"),("tbt_ms","p99"),
    ("joint_req_s",None),("joint_output_tok_s",None),
)


def metric(record,key,quantile):
    value=record[key]
    return value[quantile] if quantile else value


def compare(rows,start,label,baseline):
    pairs={}
    result={}
    for name in label:
        if name==baseline:
            continue
        for rep in start:
            a=rows.get((name,rep))
            b=rows.get((baseline,rep))
            if a is None or b is None:
                continue
            for k in ("manifest_sha256","model_revision","gpu_uuids","offered"):
                if a[k]!=b[k]:
                    raise ValueError(f"Unmatched comparison: {name} {rep} {k}")
            if abs(a["offered_qps_realized"]-b["offered_qps_realized"])>1e-8:
                raise ValueError("Offered traces differ.")
            for key,q in PRIMARY:
                ma=metric(a,key,q)
                mb=metric(b,key,q)
                if ma is not None and mb:
                    pairs.setdefault((name,key,q),[]).append((ma,mb))
    for (name,key,q),sample in pairs.items():
        result.setdefault(name,{})[key+(f"_{q}" if q else "")]=bootstrap_start_ratio(sample)
    return result


def group(spec,base):
    records={}
    arms={k:([v.format(start=s) for s in range(1,spec.get("starts",1)+1)]
             if isinstance(v,str) else v) for k,v in spec["arms"].items()}
    for label,paths in arms.items():
        for i,path in enumerate(paths,1):
            p=base/path
            if not p.is_file():
                continue
            raw=load_gzip(p)
            stats=serve_stats(raw)
            row=dict(**stats,arm=label,start=i,path=str(p),raw_sha=sha(p),
                     model_revision=raw["model_revision"],manifest_sha256=raw["manifest_sha256"],
                     gpu_uuids=raw["gpu_uuids"])
            records[label,i]=row
    title=spec["title"]
    average={}
    for label in spec["arms"]:
        rs=[r for (arm,_),r in records.items() if arm==label]
        if not rs:
            continue
        out={"starts":len(rs)}
        for k in flatten(rs[0]):
            vals=[flatten(x)[k] for x in rs]
            out[k]=mean(vals) if all(v is not None for v in vals) else None
        out.update(decode_num=sum(r["decode_pass"] for r in rs),
                   decode_den=sum(r["offered"] for r in rs),
                   prefix_reusers=sum(r["actual_prefix_reusers"] for r in rs),
                   reused_prefix_tokens=sum(r["d_prefix_tokens_reused"] for r in rs),
                   tagged_resumes=sum(r["tagged_resumes"] for r in rs))
        average[label]=out
    compare_count=max((len(x) for x in arms.values()),default=0)
    starts=range(1,compare_count+1)
    return dict(title=title,baseline=spec["baseline"],start_mean=average,
                records=list(records.values()),
                paired=compare(records,starts,arms,spec["baseline"]),
                other_reference={name:compare(records,starts,arms,name)
                                 for name in spec.get("relative_to",[])})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=[group(spec,a.spec.parent/"evidence") for spec in json.loads(a.spec.read_text())]
    write(a.out,result)
    rows=[dict(group=g["title"],arm=k,**v) for g in result for k,v in g["start_mean"].items()]
    if rows:
        with a.out.with_suffix(".csv").open("w") as f:
            table=csv.DictWriter(f,fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)


if __name__=="__main__":
    main()
