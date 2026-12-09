"""Publish a small, self-contained host RPC timeline from matched raw traces."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .analyze import INTER, PLACEMENTS


def request_spans(row, layout):
    zero=row["scheduled"]
    spans=[]

    def add(role, gpu, lo, hi, group):
        if isinstance(gpu,list):
            if len(gpu)!=1:
                return
            gpu=gpu[0]
        if isinstance(gpu,int) and isinstance(lo,(int,float)) and isinstance(hi,(int,float)) and zero<=lo<hi:
            spans.append([role,gpu,round((lo-zero)*1000,2),round((hi-zero)*1000,2),group])

    for g in row["generations"]:
        add("Prefill",g.get("p_gpu"),g.get("p_submit"),g.get("p_ready"),g["id"])
        for d in g["emissions"]:
            add("Decode" if layout in ("P/DV","PV/D") else "Prefill + decode",
                d.get("gpu",g.get("d_gpu")),d.get("d_submit"),d.get("d_ready"),g["id"])
    for v in row["verifications"]:
        add("Verification",v.get("v_gpu"),v.get("v_submit"),v.get("v_ready"),v["id"])
    return dict(spans=sorted(spans,key=lambda x:x[2]),final_ms=round(row["final_ms"],2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--data",required=True,type=Path)
    a=p.parse_args()
    source=INTER/"pdvi_m1_scoring_sustain_cal_s1"
    runs={}
    for path in sorted(source.glob("*/beam8.json.gz")):
        ready=json.loads((path.parent/"server/ready.json").read_text())
        layout=PLACEMENTS[",".join(ready["layout"])]
        with gzip.open(path,"rt") as f:
            raw=json.load(f)
        runs[layout]=dict(gpus=ready["requested_gpus"],rows=raw["rows"],digest=sha256(path.read_bytes()).hexdigest())
    if set(runs)!=set(PLACEMENTS.values()):
        raise ValueError("The archived comparison is incomplete.")
    indices=[i for i in range(512) if all(x["rows"][i]["status"]=="OK" and x["rows"][i]["verified"]
                                          for x in runs.values())][:8]
    payload=dict(case="Case 2 · Beam8 / K1 · 1.95 req/s · N512",indices=indices,layouts={})
    if any(len({r["rows"][i]["id"] for r in runs.values()})!=1 for i in indices):
        raise ValueError("Requests do not match.")
    for layout,x in runs.items():
        data=[request_spans(x["rows"][i],layout) for i in indices]
        if not all(d["spans"] for d in data):
            raise ValueError("No GPU-tagged host spans in a selected example.")
        payload["layouts"][layout]=dict(gpus=x["gpus"],trace_sha256=x["digest"],requests=data)
    a.data.write_text(json.dumps(payload,ensure_ascii=False,indent=1))
    template=Path(__file__).with_name("timeline_template.html").read_text()
    a.out.write_text(template.replace("<!-- TRACE DATA -->",json.dumps(payload,ensure_ascii=True).replace("<","\\u003c")))


if __name__=="__main__":
    main()
