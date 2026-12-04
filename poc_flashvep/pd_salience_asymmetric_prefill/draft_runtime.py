"""Matched drafter quantum-size and look-ahead timing control."""
import argparse
import json
import os
from pathlib import Path
from time import time

from ..pd_tts_salience_workload_reduction.salience import Drafter, choose
from ..pd_tts_salience_workload_reduction.serve import available, sha, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--count",type=int,default=8)
    a=p.parse_args()
    uid=available([a.gpu])[0]
    os.environ["CUDA_VISIBLE_DEVICES"]=uid
    rows=json.loads(a.manifest.read_text())["rows"]
    ordered=sorted(rows,key=lambda r:r["input_tokens"])
    cases=[ordered[round(q*(len(ordered)-1)/(a.count-1))] for q in range(a.count)]
    start=time()
    scorer=Drafter(a.draft)
    measures={}
    for chunk,look in ((0,8),(128,8),(512,8),(1024,8),(2048,8),(0,1),(0,4)):
        scorer.score(cases[0],look,chunk,bool(chunk))
        label=f"chunk{chunk}_look{look}"
        batch=[]
        for row in cases:
            r=scorer.score(row,look,chunk,bool(chunk))
            keep=choose(row,.5,"span",r.pop("score"))["kept_original_positions"]
            r["selected"]=keep
            batch.append(r)
        measures[label]=batch
        print(label,[round(x["wall_ms"],1) for x in batch],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,dict(scope="MEASURED_OFFLINE",gpu_uuid=uid,draft_revision=a.draft.name,
                     manifest_sha256=sha(a.manifest),start_epoch=start,end_epoch=time(),arms=measures,
                     limitation="Allocator and synchronizations are charged. This is not D-side online headroom."))


if __name__=="__main__":
    main()
