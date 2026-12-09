"""Compare paired performance over independent starts without pooling percentiles."""

import argparse
from pathlib import Path
from statistics import median

from ..sd_pdv_motivation_discovery.analyze import counters,greedy,perf,read
from .review import write_csv,write_json


ARM=("agg","pd","pv_d","pd_v")


def analyze(vertices):
    rows=[]
    for index,root in enumerate(vertices,1):
        for base_path in sorted((root/"agg").glob("0*_0.json")):
            native=read(base_path)
            if not native.get("summary"):
                continue
            for arm in ARM:
                f=root/arm/base_path.name
                if not f.is_file():
                    continue
                live=read(f)
                if not live.get("summary"):
                    continue
                if not all(live[key]==native[key] for key in (
                        "qps","workload","arrival_seed","manifest_sha256","method","k","split")):
                    raise ValueError(f"Unmatched confirmation inputs in {f}")
                pairs=greedy(live,native)
                work=counters(live)
                data=perf(live)
                rows.append(dict(start=index,name=root.name,layout=arm,workload=live["workload"],
                                 qps=live["qps"],tokens_exact=pairs["exact"],tokens_paired=pairs["paired"],
                                 proposal=work["proposed"],accepted=work["accepted"],rounds=work["rounds"],
                                 file=str(f),**data))

    workloads=sorted({r["workload"] for r in rows})
    results=[]
    for name in workloads:
        set1=[row for row in rows if row["workload"]==name]
        for candidate in ARM[1:]:
            for comparator in ("agg","pd"):
                if candidate==comparator:
                    continue
                paired=[]
                for idx in range(1,len(vertices)+1):
                    index={r["layout"]:r for r in set1 if r["start"]==idx}
                    if candidate in index and comparator in index:
                        v,b=index[candidate],index[comparator]
                        if v["completed"]!=v["offered"] or b["completed"]!=b["offered"]:
                            continue
                        paired.append(dict(start=idx,ttft_ms=v["ttft_ms"]-b["ttft_ms"],
                                           ttft_ratio=v["ttft_ms"]/b["ttft_ms"],
                                           tpot_ratio=v["tpot_ms"]/b["tpot_ms"],
                                           e2e_ratio=v["e2e_ms"]/b["e2e_ms"],
                                           goodput_ratio=(v["goodput"]/b["goodput"] if b["goodput"] else None),
                                           exact=v["tokens_exact"]==v["offered"]))
                if paired:
                    med={key:(median(x[key] for x in paired if x[key] is not None)
                              if any(x[key] is not None for x in paired) else None)
                         for key in ("ttft_ms","ttft_ratio","tpot_ratio","e2e_ratio","goodput_ratio")}
                    gain=(med["tpot_ratio"]<=.85 or (med["goodput_ratio"] or 0)>=1.15)
                    severe=(med["ttft_ratio"]>1.25 and med["ttft_ms"]>250) or med["e2e_ratio"]>1.1
                    results.append(dict(workload=name,candidate=candidate,comparator=comparator,
                                        paired_starts=len(paired),median=med,detail=paired,
                                        passes_effect_gate=len(paired)>=3 and gain and not severe
                                        and all(r["exact"] for r in paired)))
    return rows,results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("roots",nargs="+",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows,effects=analyze(a.roots)
    write_csv(a.out/"heldout_by_start.csv",rows)
    write_json(a.out/"heldout_paired_effects.json",effects)


if __name__=="__main__":
    main()
