"""Compare CUDA-graph and eager Decode over fixed and variable populated slots."""
import argparse
import json
import os
from pathlib import Path
from time import time

from ..pd_tts_salience_workload_reduction.serve import available, sha, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--count",type=int,default=4)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--num-splits",type=int,choices=(0,1),default=0)
    a=p.parse_args()
    uid=available([a.gpu])[0]
    os.environ["CUDA_VISIBLE_DEVICES"]=uid
    import torch
    from .model import Dense,now
    from .decode_graph import GraphDecode
    from .measure import different
    start=time()
    m=Dense(a.model,"cuda:0")
    sample=json.loads(a.manifest.read_text())["rows"]
    cases=[sample[0],sample[11],sample[28],max(sample,key=lambda r:len(r["prompt"]))][:a.count]
    length=[len(r["prompt"]) for r in cases]
    with torch.inference_mode(), torch.cuda.device(m.device), torch.cuda.stream(torch.cuda.Stream(m.device)):
        print("DECLARE",length,flush=True)
        g=GraphDecode(m,max(length)+96,len(cases),num_splits=a.num_splits)
        g.prepare()
        print("CAPTURED",flush=True)
        state=[]
        for slot,(row,n) in enumerate(zip(cases,length,strict=True)):
            logits,kv=m.prefill(row["prompt"],a.steps+1)
            g.slot(slot)[:,:,:n].copy_(kv[:,:,:n])
            state.append((int(logits.argmax().item()),kv,0))
        rec=[]
        for i in range(a.steps):
            active=[(j+i)%a.count for j in range((i%a.count)+1)]
            tokens=[state[j][0] for j in active]
            positions=[length[j]+state[j][2] for j in active]
            print("STEP",i,active,positions,flush=True)
            t=now()
            actual=g.step(tokens,positions,active)
            torch.cuda.current_stream().synchronize()
            elapsed=now()-t
            for k,slot in enumerate(active):
                prev,kv,done=state[slot]
                expect=m.decode_step(prev,positions[k],kv)
                result=different(actual[k],expect)
                rec.append(dict(step=i,slot=slot,batch=len(active),pos=positions[k],graph_ms=elapsed,**result))
                # Identical history for the next comparison, independently of BF16 sampling margins.
                state[slot]=(int(expect.argmax().item()),kv,done+1)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,dict(scope="CORRECTNESS_ONLY",rows=rec,gpu_uuid=uid,num_splits=a.num_splits,
                     model_revision=Path(a.model).name,manifest_sha256=sha(a.manifest),
                     start_epoch=start,end_epoch=time()))


if __name__=="__main__":
    main()
