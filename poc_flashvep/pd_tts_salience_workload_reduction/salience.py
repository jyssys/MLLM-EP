"""Measure draft salience and materialize protected, ordered compact prompts."""

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import random
import time

from .serve import available, sha, write
from ..pd_prefill_acceleration_composability.benchmark import prompt_hash


def rank_positions(row, strategy, scores=None, seed=782043):
    lo,hi=row["context_span"]
    pos=list(range(lo,hi))
    if strategy=="headtail":
        return sorted(pos,key=lambda i:(min(i-lo,hi-1-i),i))
    if strategy=="random":
        random.Random(seed+row["branch_seed"]).shuffle(pos)
        return pos
    if strategy=="query":
        # Lexical overlap uses query words only. Ground truth never enters scoring.
        chunks=row["query_chunk_scores"]
        return sorted(pos,key=lambda i:(-chunks[(i-lo)//64],-(i-lo)))
    if strategy in ("draft","span"):
        if scores is None or len(scores)!=len(row["prompt"]):
            raise ValueError("Salience length does not match the frozen prompt.")
        if strategy=="span":
            # Favor contiguous evidence. Choose equal 32-token windows before filling any residual budget.
            windows=[range(i,min(i+32,hi)) for i in range(lo,hi,32)]
            def value(window):
                strongest=sorted((scores[i] for i in window),reverse=True)[:4]
                return sum(strongest)/len(strongest)
            return [i for win in sorted(windows,key=lambda win:(-value(win),win.start)) for i in win]
        return sorted(pos,key=lambda i:(-scores[i],i))
    raise ValueError(f"Unknown selection policy: {strategy}")


def choose(row, ratio, strategy, scores=None):
    full=row["prompt"]
    lo,hi=row["context_span"]
    need=min(hi-lo,max(0,round(len(full)*ratio)-(lo+len(full)-hi)))
    if ratio==1:
        keep=list(range(len(full)))
    else:
        keep=[*range(lo),*sorted(rank_positions(row,strategy,scores)[:need]),*range(hi,len(full))]
    result={**row, "original_input_tokens":len(full), "original_prompt_sha256":row["prompt_sha256"],
            "kept_original_positions":keep,"strategy":strategy,"target_keep":ratio}
    result["prompt"]=[full[i] for i in keep]
    result["prompt_sha256"]=prompt_hash(result["prompt"])
    result["input_tokens"]=len(result["prompt"])
    return result


def reserved_cache(config, capacity):
    """Append into one BF16 allocation per layer; expose only the live causal prefix."""
    from transformers.cache_utils import Cache, DynamicLayer

    if getattr(config,"use_sliding_window",False) or any(
            x!="full_attention" for x in (getattr(config,"layer_types",None) or [])):
        raise ValueError("This isolated A/B control supports dense full-attention caches only.")

    class ReservedPrefix(DynamicLayer):
        def update(self,key_states,value_states,*_args,**_kwargs):
            start=self.get_seq_length()
            finish=start+key_states.shape[-2]
            if finish>capacity or key_states.shape[-2]!=value_states.shape[-2]:
                raise ValueError("Drafter cache append must remain inside its reserved extent.")
            if not self.is_initialized:
                self.key_store=key_states.new_empty((*key_states.shape[:-2],capacity,key_states.shape[-1]))
                self.value_store=value_states.new_empty((*value_states.shape[:-2],capacity,value_states.shape[-1]))
                self.is_initialized=True
            self.key_store[...,start:finish,:].copy_(key_states)
            self.value_store[...,start:finish,:].copy_(value_states)
            self.keys=self.key_store[...,:finish,:]
            self.values=self.value_store[...,:finish,:]
            return self.keys,self.values

    return Cache(layers=[ReservedPrefix() for _ in range(config.num_hidden_layers)])


class Drafter:
    def __init__(self,path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch=torch
        self.path=Path(path)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForCausalLM.from_pretrained(
            path,dtype=torch.bfloat16,attn_implementation="sdpa",
            local_files_only=True,trust_remote_code=False).to("cuda").eval()

    def score(self,row,lookahead,chunk,sync_steps=False,reserve=False):
        torch=self.torch
        from torch.nn import functional as F
        length=len(row["prompt"])
        s0=time.monotonic()
        begin,prompt_end,done=(torch.cuda.Event(enable_timing=True) for _ in range(3))
        values=torch.tensor([row["prompt"]],dtype=torch.long,device="cuda")
        torch.cuda.reset_peak_memory_stats()
        self.model.set_attn_implementation("sdpa")
        scores=[]
        out_ids=[]
        segments=[]
        host_segments=[]

        def boundary():
            event=torch.cuda.Event(enable_timing=True)
            event.record()
            if sync_steps:
                event.synchronize()
            return event

        with torch.inference_mode():
            begin.record()
            past=reserved_cache(self.model.config,length+lookahead) if reserve else None
            for i in range(0,length,chunk or length):
                step=time.monotonic()
                first=boundary() if sync_steps else None
                out=self.model(values[:,i:i+(chunk or length)],use_cache=True,
                               past_key_values=past,logits_to_keep=1)
                past=out.past_key_values
                if sync_steps:
                    segments.append(("prefill",first,boundary()))
                    host_segments.append((time.monotonic()-step)*1e3)
            prompt_end.record()
            next_token=out.logits[:,-1:].argmax(-1)
            self.model.set_attn_implementation("eager")
            for _ in range(lookahead):
                step=time.monotonic()
                first=boundary() if sync_steps else None
                out_ids.append(next_token)
                out=self.model(next_token,use_cache=True,past_key_values=past,
                               logits_to_keep=1,output_attentions=True)
                past=out.past_key_values
                if not out.attentions or len(out.attentions)!=self.model.config.num_hidden_layers:
                    raise RuntimeError("Draft lookahead did not return all layer attentions.")
                reduced=torch.stack([x[..., :length].float().amax(dim=(0,1,2)) for x in out.attentions]).amax(0)
                scores.append(reduced)
                next_token=out.logits[:,-1:].argmax(-1)
                if sync_steps:
                    segments.append(("lookahead",first,boundary()))
                    host_segments.append((time.monotonic()-step)*1e3)
            score=F.avg_pool1d(torch.stack(scores).mean(0)[None,None,:],13,stride=1,
                               padding=6,count_include_pad=False).flatten()
            done.record()
            done.synchronize()
            return dict(id=row["id"],prompt_sha256=row["prompt_sha256"],input_tokens=length,
                        lookahead_ids=torch.cat(out_ids,dim=1).squeeze(0).tolist(),
                        prefill_enclosure_ms=begin.elapsed_time(prompt_end),
                        total_enclosure_ms=begin.elapsed_time(done),wall_ms=(time.monotonic()-s0)*1e3,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        bounded_steps=[dict(phase=kind,enclosure_ms=x.elapsed_time(y),host_ms=wall)
                                       for (kind,x,y),wall in zip(segments,host_segments,strict=True)],
                        score=score.tolist())


def measure(a):
    assigned=available([a.gpu])[0]
    os.environ["CUDA_VISIBLE_DEVICES"]=assigned
    d=Drafter(a.draft)
    from transformers import AutoTokenizer
    target=AutoTokenizer.from_pretrained(a.target,local_files_only=True,trust_remote_code=False)
    # Validate the exact vocabulary mapping, not only the family name.
    if target.get_vocab()!=d.tokenizer.get_vocab() or target.eos_token_id!=d.tokenizer.eos_token_id:
        raise ValueError("Draft and target token IDs are not identical.")
    rows=json.loads(a.manifest.read_text())["rows"]
    if a.count:
        rows=rows[:a.count]
    d.score(rows[0],a.lookahead,a.chunk,a.sync_steps,a.reserve_cache)
    raw=dict(scope="MEASURED_OFFLINE",source_sha256=sha(__file__),manifest_sha256=sha(a.manifest),gpu_uuid=assigned,
             draft_revision=a.draft.name,target_revision=a.target.name,lookahead=a.lookahead,
             draft_chunk=a.chunk,sync_steps=a.sync_steps,reserved_cache=a.reserve_cache,rows=[])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    for row in rows:
        started=time.monotonic()
        val=d.score(row,a.lookahead,a.chunk,a.sync_steps,a.reserve_cache)
        raw["rows"].append(val)
        print(row["id"],val["input_tokens"],round(val["total_enclosure_ms"],3),
              round((time.monotonic()-started)*1000,3),flush=True)
    with gzip.open(a.out,"xt",encoding="utf8",compresslevel=5) as f:
        json.dump(raw,f,separators=(",",":"))


def compress(a):
    work=json.loads(a.manifest.read_text())
    scores={}
    if a.scores:
        with gzip.open(a.scores,"rt",encoding="utf8") as f:
            chart=json.load(f)
        if chart["manifest_sha256"]!=sha(a.manifest):
            raise ValueError("Draft score file was prepared from a different trace")
        scores={r["id"]:r for r in chart["rows"]}
    prefix=a.out
    prefix.mkdir(parents=True,exist_ok=True)
    for ratio in a.ratios:
        if ratio==1:
            continue
        for policy in a.policies:
            rows=[]
            for r in work["rows"]:
                record=scores.get(r["id"])
                if policy in ("draft","span"):
                    if record is None or record["prompt_sha256"]!=r["prompt_sha256"]:
                        raise ValueError("draft score provenance mismatch")
                selected=choose(r,ratio,policy,record["score"] if record else None)
                # Benchmark mode uses compact, not sparse, position IDs.
                rows.append(selected)
            dest=prefix/f"{policy}{round(100*ratio):02d}.json"
            write(dest,{**work,"source_manifest_sha256":sha(a.manifest),"position_mode":"compact",
                        "compression_code_sha256":sha(__file__),"rows":rows})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="op",required=True)
    sc=sub.add_parser("score")
    sc.add_argument("--gpu",type=int,required=True)
    sc.add_argument("--draft",type=Path,required=True)
    sc.add_argument("--target",type=Path,required=True)
    sc.add_argument("--manifest",type=Path,required=True)
    sc.add_argument("--out",type=Path,required=True)
    sc.add_argument("--lookahead",type=int,default=8)
    sc.add_argument("--chunk",type=int,default=0)
    sc.add_argument("--sync-steps",action="store_true")
    sc.add_argument("--reserve-cache",action="store_true")
    sc.add_argument("--count",type=int,default=0)
    cp=sub.add_parser("compress")
    cp.add_argument("--manifest",type=Path,required=True)
    cp.add_argument("--scores",type=Path)
    cp.add_argument("--out",type=Path,required=True)
    cp.add_argument("--ratios",type=float,nargs="+",default=[.7,.5,.3,.2,.1])
    cp.add_argument("--policies",choices=["random","headtail","query","draft","span"],nargs="+",default=["draft"])
    a=p.parse_args()
    if a.op=="score":
        if a.lookahead<=0 or a.chunk<0 or a.out.exists():
            p.error("invalid draft policy or output already exists")
        measure(a)
    else:
        if not all(0<r<=1 for r in a.ratios):
            p.error("invalid keep ratio")
        compress(a)


if __name__=="__main__":
    main()
