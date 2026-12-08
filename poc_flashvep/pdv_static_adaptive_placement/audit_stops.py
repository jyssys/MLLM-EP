"""Check stop rules on earlier as-of traces. This does not execute Native work."""

import argparse
import gzip
import json
from pathlib import Path

from ..pdv_capacity_aware_placement.optimizer import save, sha
from .client import snapshot, stop_rule
from .collect import serving


def projected(path, deadline, cap):
    with gzip.open(path,"rt") as f:
        raw=json.load(f)
    rows=raw["rows"]
    if len(rows)<=cap:
        raise ValueError("The historical trace must extend beyond the tested cap.")
    spec=dict(mode="queue",max_rung=cap)
    results=[]
    for n in (32,64,128,256):
        if n>cap:
            break
        x=snapshot(rows[:n],zero=raw["zero"],cut=rows[n]["scheduled"],deadline=deadline)
        x["rung"]=n
        results.append(x)
        x["action"]=stop_rule(spec,results)
        if x["action"]["stop"]:
            break
    observed=serving(rows,raw["zero"],deadline)
    return dict(file=str(path),sha256=sha(path),boundary=results,observed_long={
        k:observed[k] for k in ("n","on_time","i_joint","p95_ms")},
        evidence="HISTORICAL_AS_OF_PROJECTION_NOT_NATIVE_METHOD_III")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",nargs=2,action="append",required=True,metavar=("PATH","DEADLINE"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[projected(Path(path),int(deadline),256) for path,deadline in a.trace]
    save(a.out,dict(scope="OFFLINE_AS_OF_PROTOCOL_AUDIT",rows=rows))
    for r in rows:
        x=r["boundary"][-1]
        print(Path(r["file"]).parent.name,x["rung"],x["action"]["reason"],r["observed_long"])


if __name__=="__main__":
    main()
