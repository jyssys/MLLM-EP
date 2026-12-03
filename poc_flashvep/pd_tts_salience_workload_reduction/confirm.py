"""Evaluate the predeclared three-server-start short/long control."""
import argparse
import json
from math import exp, isclose, log, sqrt
from pathlib import Path
from statistics import mean, stdev

from .analyze import csv_rows, extract


def interval(values):
    if len(values)!=3:
        raise ValueError("A confirmation interval requires exactly three starts.")
    center=mean(values)
    radius=4.302652729911275*stdev(values)/sqrt(3)
    return [center-radius,center+radius]


def ratio(values):
    logs=[log(x) for x in values]
    return dict(per_start=values,geometric_mean=exp(mean(logs)),ci95=[exp(v) for v in interval(logs)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[]
    pairs=[]
    for size in ("1k","16k"):
        files={arm:[] for arm in ("agg_dp4","agg_tp2x2","pd_1p3d_concentrated","pd_1p3d_spread3")}
        for arm,series in files.items():
            for start in range(1,4):
                root=a.evidence/"a"/f"a_confirm_{start}"
                if not (root/"series_receipt.json").exists():
                    raise ValueError(f"Missing independent start receipt: {root}")
                path=root/f"{arm}_{size}.json.gz"
                result=extract(path,arm)[0]
                if result.get("completed")!=12 or result.get("n")!=8 or result.get("fixed")!=128:
                    raise ValueError(f"Incomplete or mismatched confirmation: {path}")
                series.append(result)
                rows.append(dict(size=size,start=start,**result))
        candidate=files.pop("pd_1p3d_spread3")
        for comparator, baseline in files.items():
            if any(x["manifest_sha256"]!=y["manifest_sha256"] or not isclose(x["qps"],y["qps"],rel_tol=1e-9)
                   for x,y in zip(candidate,baseline,strict=True)):
                raise ValueError("Candidate/control manifest or arrival mismatch")
            scores={key:ratio([x[key]/y[key] for x,y in zip(candidate,baseline,strict=True)])
                    for key in ("final95_ms","ttft95_ms","tbt99_ms","tpot95_ms")}
            diffs=[x["joint_req_s"]-y["joint_req_s"] for x,y in zip(candidate,baseline,strict=True)]
            pairs.append(dict(size=size,comparator=comparator,candidate="pd_1p3d_spread3",starts=3,
                              ratios=scores,decode_pass=[x["decode_pass"] for x in candidate],
                              baseline_decode_pass=[v["decode_pass"] for v in baseline],
                              joint_req_s_difference=dict(per_start=diffs,average=mean(diffs),ci95=interval(diffs)),
                              relative_decode_gate=all(scores[key]["ci95"][1]<=1.05
                                                       for key in ("tbt99_ms","tpot95_ms")),
                              absolute_decode_gate=all(x["decode_pass"]/x["offered"]>=.95 for x in candidate)))
    a.out.mkdir(parents=True,exist_ok=True)
    csv_rows(a.out/"control_starts.csv",rows)
    (a.out/"control_ratios.json").write_text(json.dumps(dict(
        scope="MEASURED_ONLINE mechanism control; fixed outputs, not natural TTS quality",
        inference="Student-t on paired log ratios (df=2). Request and token counts are not independent starts.",
        pairs=pairs),indent=2)+"\n")


if __name__=="__main__":
    main()
