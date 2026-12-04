"""Compare bounded layer-group salience with the original synchronous drafter."""
import argparse
import json
import os
from pathlib import Path

from ..pd_prefill_acceleration_composability.benchmark import percentile
from ..pd_tts_salience_workload_reduction.salience import Drafter,choose
from ..pd_tts_salience_workload_reduction.serve import available,sha,write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draft",required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--look",type=int,default=1)
    a=p.parse_args()
    uuid=available([a.gpu])[0]
    os.environ["CUDA_VISIBLE_DEVICES"]=uuid
    import torch
    from .layer_draft import DraftJob
    from .model import Dense,now
    rows=sorted(json.loads(a.manifest.read_text())["rows"],key=lambda r:len(r["prompt"]))
    cases=[rows[round(i*(len(rows)-1)/(a.count-1))] for i in range(a.count)]
    d=Dense(a.draft,"cuda:0")
    reference=Drafter(a.draft)
    records=[]
    with torch.inference_mode():
        for index,r in enumerate([cases[0],*cases]):
            base=reference.score(r,a.look,0)
            start=now()
            job=DraftJob(d,r["prompt"],a.look)
            steps=[]
            while True:
                phase=job.phase
                done=job.step(1)
                values=job.result() if done else None
                torch.cuda.current_stream().synchronize()
                end=now()
                steps.append(dict(phase=phase,ms=end-start,layer=job.cursor))
                start=end
                if done:
                    break
            old=set(choose(r,.70,"span",base["score"])["kept_original_positions"])
            new=set(choose(r,.70,"span",values)["kept_original_positions"])
            view=dict(id=r["id"],n=len(r["prompt"]),base_ms=base["wall_ms"],layer_ms=sum(x["ms"] for x in steps),
                      quantum_ms_max=max(x["ms"] for x in steps),quantum_ms_p95=percentile([x["ms"] for x in steps],.95),
                      keep_jaccard=len(old&new)/len(old|new),look_ids_equal=job.look_ids==base["lookahead_ids"],
                      estimated_resident_bytes=job.bytes_for(d,len(r["prompt"]),a.look),steps=steps,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if index:
                records.append(view)
            print(r["id"],view["n"],view["quantum_ms_max"],view["keep_jaccard"],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,dict(scope="MEASURED_OFFLINE",manifest_sha256=sha(a.manifest),gpu_uuid=uuid,look=a.look,
                     revision=d.revision,records=records))


if __name__=="__main__":
    main()
