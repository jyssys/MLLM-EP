"""Verify contiguous multi-window causal state against the same P-only policy."""
import argparse
import json
import os
from pathlib import Path

from ..pd_tts_salience_workload_reduction.serve import available,sha,write


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True)
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--gpus",default="4,5")
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    uid=available(list(map(int,a.gpus.split(","))))
    os.environ["CUDA_VISIBLE_DEVICES"]=",".join(uid)
    import torch
    from transformers import AutoTokenizer
    from .cooperative import CausalChunkJob,Work,integrate,reference_work
    from .measure import different
    from .model import Dense,now,sync
    from .selectors import choose_spans
    rows=json.loads(a.manifest.read_text())["rows"]
    p,d=Dense(a.model,"cuda:0"),Dense(a.model,"cuda:1")
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    result=[]
    with torch.inference_mode():
        for r in [rows[i] for i in (0,3,8,11,16,24,31,45)]:
            prompt=r["prompt"]
            n=len(prompt)
            low,_=choose_spans(r,128,.50,"bm25",tok)
            ids={j for l,h in low for j in range(l,h)}
            limit=min(1024,n//2)
            for late in (0,9):
                base,ref=p.prefill(prompt,16,skip=set(range(len(p.layers)-late,len(p.layers))),
                                   low_rows=sorted(ids) if late else None)
                expected=p.generate(base,ref,n,16,True)[0]
                w=Work()
                with torch.cuda.device(d.device):
                    store=d.allocate(limit)
                    pieces=[]
                    start=now()
                    for lo in range(0,limit,256):
                        job=CausalChunkJob(d,prompt,lo,min(lo+256,limit),store,ids,late)
                        while not job.step(3):
                            pass
                        pieces.append(job.result())
                        w.add(job.work.projection_rows,job.work.pairs,job.work.ffn_neuron_rows)
                    sync(d.device)
                    d_ms=now()-start
                start=now()
                hand=integrate(p,prompt,16,pieces,low_rows=ids,late_skip=late)
                sync(p.device)
                p_ms=now()-start
                with torch.cuda.device(d.device):
                    logits,kv=hand.decode_cache(d)
                    got=d.generate(logits,kv,n,16,True)[0]
                one=reference_work(p,n)
                assert w.projection_rows+hand.work.projection_rows==one.projection_rows
                assert w.pairs+hand.work.pairs==one.pairs
                assert w.ffn_neuron_rows+hand.work.ffn_neuron_rows==one.ffn_neuron_rows-late*len(ids)*p.intermediate
                result.append(dict(id=r["id"],n=n,late_layers=late,prepared_rows=limit,
                                   native_work=one.dict(p),p_work=hand.work.dict(p),d_work=w.dict(d),
                                   p_wall_ms=p_ms,d_wall_ms=d_ms,greedy_equal=got==expected,
                                   **different(logits.to(p.device),base)))
                print(r["id"],late,got==expected,flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,dict(scope="CORRECTNESS_ONLY",gpu_uuids=uid,manifest_sha256=sha(a.manifest),
                     model_revision=p.revision,results=result))


if __name__=="__main__":
    main()
