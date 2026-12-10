"""Select the preregistered W2 load solely from the development baselines."""

import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    screens={}
    for group in ("k8_high_load_calibration","w2_ar_high_load_calibration"):
        for layout in ("agg","pd"):
            for path in sorted((a.runs/group/layout).glob("0*_w4_0.json")):
                row=json.loads(path.read_text())
                if not row.get("summary") or row["summary"]["offered"]!=64:
                    continue
                screens.setdefault(row["qps"],{})[f"{group}/{layout}"]=dict(
                    source=str(path),attainment=row["summary"]["slo_attainment"],
                    completed=row["summary"]["completed"],qps=row["qps"])
    eligible=[q for q,rows in screens.items() if len(rows)==4 and any(
        r["attainment"]>=.9 and r["completed"]==64 for r in rows.values())]
    if not eligible:
        raise RuntimeError("No complete registered reference load meets the 90% screening rule")
    for load in (3.75,4.75,5.50):
        if len(screens.get(load,{}))!=4:
            raise RuntimeError(f"The strongest-reference capacity screen is incomplete at {load}")
    qps=max(eligible)
    sd_opts=["--k","8","--transport","ring","--cpu-async"]
    plan=dict(id="w2_k8_confirm",gpus="6,7",workload="w4",qps=qps,split="confirm",
              warm=16,seqs=48,timeout=420,basis=screens,starts=[])
    for i,(n,seed,sd,ar) in enumerate([
        (128,741133,"dynamic,pd,agg","agg,pd"),
        (128,741137,"agg,dynamic,pd","pd,agg"),
        (128,741139,"pd,agg,dynamic","agg,pd"),
        (512,741143,"dynamic,agg,pd","agg"),
    ]):
        groups=[dict(id="sd",method="draft_model",layouts=sd,options=sd_opts),
                dict(id="ar",method="ar",layouts=ar)]
        plan["starts"].append(dict(id=f"s{i+1}" if n==128 else "long",n=n,
                                   seed=seed,groups=groups if i!=1 else groups[::-1]))
    with a.out.open("x") as lock:
        json.dump(plan,lock,indent=2)
    print(f"W2 HOLDOUT LOCK: {qps} req/s")


if __name__=="__main__":
    main()
