"""Export a small actual CUPTI timeline. No host interval is drawn as a kernel."""

import argparse
import csv
import json
from pathlib import Path

from .analyze import capture, device, read


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ms",type=float,default=2800)
    a=p.parse_args()
    raw=read(next(a.capture.glob("0*_1.json")))
    profile=capture(a.capture)
    labels=[
        dict(id=r["requested_id"], idx=i, name=r["id"], at=round((r["scheduled"]-raw["zero"])*1000,3),
             first=round((r["token_times"][0]-raw["zero"])*1000,3) if r["token_times"] else None)
        for i,r in enumerate(raw["rows"]) if (r["scheduled"]-raw["zero"])*1000 < a.ms
    ]
    a.out.mkdir(parents=True,exist_ok=True)
    packed=[]
    for path in sorted(a.capture.glob("gpu*.csv")):
        trace=device(path,raw,True,int(a.ms*1e6))
        inv={r["id"]:r for r in trace["ranges"]}
        original=sorted(trace["segments"], key=lambda item:item[:3])
        intervals=[]
        for start,stop,stage,ident in original:
            reqs=(inv.get(ident,{}).get("shape") or {}).get("req",[])
            ids=tuple(x["idx"] for x in labels if any(x["id"] in req for req in reqs))
            stop=min(stop,int(a.ms*1e6))
            if stop<=start:
                continue
            if intervals and intervals[-1][2:]==[stage,ids] and start<=intervals[-1][1]:
                intervals[-1][1]=max(intervals[-1][1],stop)
            else:
                intervals.append([start,stop,stage,ids])
        packed.append(dict(gpu=path.stem.removeprefix("gpu"), marks=[
            [round(x/1e6,5),round(y/1e6,5),stage,ids] for x,y,stage,ids in intervals]))
    doc=dict(evidence=profile["evidence"],method=profile["method"],workload=profile["workload"],
             gpus=packed, duration=a.ms, requests=labels)
    with (a.out/"timeline_excerpt.csv").open("w") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(["physical_gpu","start_ms","end_ms","stage","request_indices"])
        for gpu in packed:
            for x,y,stage,reqs in gpu["marks"]:
                writer.writerow([gpu["gpu"],x,y,stage," ".join(map(str,reqs))])
    template=(Path(__file__).parent/"timeline.html.in").read_text()
    (a.out/"sd_pdv_timeline.html").write_text(template.replace(
        "__TIMELINE_DATA__",json.dumps(doc,separators=(",",":")).replace("<","\\u003c")))


if __name__=="__main__":
    main()
