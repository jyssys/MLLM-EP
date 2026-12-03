"""Compare compact and original RoPE positions on the same selected tokens."""

import argparse
import gzip
import json
import os
from pathlib import Path
import time

from .serve import available, sha


def evaluate(model, tok, r, preserve, torch):
    ids=r["prompt"]
    cap=r["output_tokens"]
    pos=r.get("kept_original_positions",list(range(len(ids)))) if preserve else list(range(len(ids)))
    if pos!=sorted(set(pos)) or len(pos)!=len(ids):
        raise ValueError("position vector violates token order")
    if preserve and pos[-1]+1!=r.get("original_input_tokens",len(ids)):
        raise ValueError("Protected last input position was removed.")
    used=[]
    config_eos=model.generation_config.eos_token_id
    eos_ids=set(config_eos) if isinstance(config_eos,list) else {config_eos,tok.eos_token_id}
    with torch.inference_mode():
        x=torch.tensor([ids],device="cuda",dtype=torch.long)
        position_ids=torch.tensor([pos],device="cuda",dtype=torch.long)
        t0=time.monotonic()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        out=model(x,position_ids=position_ids,use_cache=True,logits_to_keep=1)
        end.record()
        end.synchronize()
        ready=time.monotonic()
        result="length"
        for i in range(cap):
            next_id=out.logits[0,-1].argmax().item()
            if next_id in eos_ids:
                result="stop"
                break
            used.append(next_id)
            if i+1==cap:
                break
            out=model(torch.tensor([[next_id]],device="cuda"),
                      position_ids=torch.tensor([[pos[-1]+1+i]],device="cuda"),
                      past_key_values=out.past_key_values,use_cache=True,logits_to_keep=1)
    return dict(id=r["id"],task=r["task"],status="OK",input_tokens=len(ids),
                original_input_tokens=r.get("original_input_tokens",len(ids)),
                prefill_enclosure_ms=start.elapsed_time(end),prefill_host_ms=(ready-t0)*1000,
                end_to_end_ms=(time.monotonic()-t0)*1000,
                branches=[dict(text=tok.decode(used,skip_special_tokens=True),finish_reason=result,token_ids=used)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--full",type=Path,required=True)
    parser.add_argument("--compressed",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--count",type=int,default=0)
    a=parser.parse_args()
    uid=available([a.gpu])[0]
    os.environ["CUDA_VISIBLE_DEVICES"]=uid
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.bfloat16,attn_implementation="sdpa",
                                             local_files_only=True,trust_remote_code=False).to("cuda").eval()
    a.output.mkdir(parents=True,exist_ok=False)
    full=json.loads(a.full.read_text())["rows"]
    packed=json.loads(a.compressed.read_text())
    if packed.get("source_manifest_sha256")!=sha(a.full):
        raise ValueError("Compressed and full workloads differ")
    chosen={r["id"]:r for r in packed["rows"]}
    model(torch.tensor([[1,2,3]],device="cuda"),use_cache=False,logits_to_keep=1)
    for name,source,preserve in (("full",full,False),("compact",[chosen[r["id"]] for r in full],False),
                                  ("positional",[chosen[r["id"]] for r in full],True)):
        rows=[]
        for row in source[:a.count or None]:
            result=evaluate(model,tok,row,preserve,torch)
            rows.append(result)
            print(name,row["id"],round(result["prefill_enclosure_ms"],3),flush=True)
        path=a.full if name=="full" else a.compressed
        with gzip.open(a.output/f"{name}.json.gz","xt",encoding="utf8") as f:
            json.dump(dict(evidence="MEASURED_OFFLINE",model_revision=a.model.name,gpu_uuid=uid,
                           backend="transformers SDPA",mode=name,manifest_sha256=sha(path),rows=rows),
                      f,separators=(",",":"))


if __name__=="__main__":
    main()
