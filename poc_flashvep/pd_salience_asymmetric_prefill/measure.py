"""Independent correctness and quality controls on owned H100 GPUs."""
import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
from statistics import mean
from time import time

from ..pd_tts_salience_workload_reduction.quality import load_gzip, qa_pair
from ..pd_tts_salience_workload_reduction.serve import available, sha


def setup(a):
    gpus = list(map(int,a.gpus.split(",")))
    if len(set(gpus)) != len(gpus):
        raise ValueError("GPU lease contains duplicates.")
    uuids = available(gpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    return uuids


def rms(x, ref):
    res = (x.float()-ref.float()).square().mean().sqrt()
    denom = ref.float().square().mean().sqrt().clamp_min(1e-8)
    return float(res/denom)


def different(logits, base):
    import torch
    kl = torch.nn.functional.kl_div(logits.log_softmax(-1), base.softmax(-1), reduction="sum")
    return dict(logit_abs_max=float((logits-base).abs().max()), logit_relative_rms=rms(logits,base),
                first_id_match=bool(logits.argmax().item()==base.argmax().item()), kl=float(kl))


def compare_correct(a,p,d,rows):
    import torch
    from .cooperative import SpanJob, batch_spans, integrate
    from .model import idx_gpu, now, sync

    evidence=[]
    for n in a.lengths:
        tokens=next(r["prompt"][:n] for r in rows if len(r["prompt"])>=n)
        cap=16
        points=sorted(set([0,n//5,n//2,n-2,n-1]))
        indexes=idx_gpu(points,p.device)
        hf_hidden={}
        hooks=[layer.register_forward_hook(lambda _m,_inp,x,i=i: hf_hidden.update(
                    {i:x[0].index_select(0,indexes).detach()})) for i,layer in enumerate(p.layers)]
        h=p.lm(idx_gpu(tokens,p.device)[None],use_cache=True,logits_to_keep=1)
        for x in hooks:
            x.remove()
        h_logits=h.logits[0,-1].float()
        h_kv={i:(layer.keys[0].transpose(0,1).index_select(0,indexes),
                 layer.values[0].transpose(0,1).index_select(0,indexes)) for i,layer in enumerate(h.past_key_values.layers)}
        native_out=[]
        tmp=h
        for j in range(cap):
            z=int(tmp.logits[0,-1].argmax().item())
            native_out.append(z)
            if j+1<cap:
                tmp=p.lm(idx_gpu([z],p.device)[None],past_key_values=tmp.past_key_values,use_cache=True,logits_to_keep=1)
        del h,tmp
        baseline_trace={}
        def trace(i,x,k,v):
            baseline_trace[i]=(x.index_select(0,indexes), k.index_select(0,indexes), v.index_select(0,indexes))
        sync(p.device)
        begin=now()
        base, cache=p.prefill(tokens,cap,capture=trace)
        sync(p.device)
        base_ms=now()-begin
        observed=p.generate(base,cache,n,cap,True)[0]
        del cache
        w=[dict(layer=i,hidden=rms(data[0],hf_hidden[i]),k=rms(data[1],h_kv[i][0]),v=rms(data[2],h_kv[i][1]))
           for i,data in baseline_trace.items()]
        noise=dict(logit=different(base,h_logits), layer=w, token_match=observed==native_out)
        round_data=dict(n=n,native_fa3_vs_hf_sdpa=noise,baseline_ms=base_ms,experiments=[])
        for arm in ("ffn_local_exact","ffn_peer_exact","prefix_exact","span_independent","span_recover10",
                    "span_recover50","span_recover100"):
            approx_map={}
            begin=now()
            if arm.startswith("ffn_"):
                if arm=="ffn_local_exact":
                    peer=p
                else:
                    peer=d
                logits,kv=p.prefill(tokens,cap,low_rows=list(range(0,n,2)),peer=peer,
                                    capture=lambda i,x,k,v:approx_map.update({i:(x[indexes],k[indexes],v[indexes])}))
                sync(p.device)
                gpu = p
                prep_ms, transfer = 0, 0 if peer is p else len(p.layers)*((n+1)//2)*p.hidden*4
            else:
                redo=0 if arm in ("span_independent","prefix_exact") else int(arm.rsplit("recover",1)[-1])/100
                with torch.cuda.device(d.device):
                    if arm=="prefix_exact":
                        job=SpanJob(d,tokens,0,n//2)
                        job.step(len(d.layers))
                        pieces=[job.result()]
                    else:
                        spans=[(i,min(i+64,n-1)) for i in range(32,n-1,128)]
                        pieces,_=batch_spans(d,tokens,spans)
                    sync(d.device)
                prep_ms=now()-begin
                def trac(i,x,k,v):
                    approx_map[i]=(x[-1:].clone(), k[indexes], v[indexes])
                hand=integrate(p,tokens,cap,pieces,redo,capture=trac)
                sync(p.device)
                with torch.cuda.device(d.device):
                    logits,kv=hand.decode_cache(d)
                    sync(d.device)
                gpu=d
                transfer=hand.d_to_p_bytes+hand.p_to_d_bytes
            total=now()-begin
            with torch.cuda.device(gpu.device):
                out=gpu.generate(logits,kv,n,cap,True)[0]
            errors=[]
            for i,(x,k,v) in approx_map.items():
                ref=baseline_trace[i]
                errors.append(dict(layer=i, hidden=rms(x,ref[0][-1:] if x.shape[0]==1 else ref[0]),
                                   k=rms(k,ref[1]),v=rms(v,ref[2])))
            agreement=dict(bf16_fa3=out==observed,hf_sdpa=out==native_out)
            round_data["experiments"].append(dict(arm=arm,agreement=agreement,metrics=different(logits.to(p.device),base),
                                                   host_prefill_merge_ms=total,host_d_prepare_ms=prep_ms,
                                                   logical_transfer_bytes=transfer,layer=errors))
            print("CORRECTNESS",n,arm,agreement,round(total,2),flush=True)
            del logits,kv
        evidence.append(round_data)
    return evidence


def scheduled_layers(n, ratio, pattern):
    m=round(ratio*n)
    if pattern=="early":
        return list(range(m))
    if pattern=="middle":
        return list(range((n-m)//2,(n-m)//2+m))
    if pattern=="late":
        return list(range(n-m,n))
    if pattern=="uniform":
        return [int((i+.5)*n/m) for i in range(m)]
    raise ValueError("Unknown layer policy.")


def quality(a,p,d,rows,tok):
    import torch
    from .cooperative import SpanJob, Work, batch_spans, integrate, reference_work
    from .model import now, sync
    from .selectors import choose_spans
    arms=json.loads(a.plan.read_text())
    if not arms or arms[0]["arm"]!="full":
        raise ValueError("Full must define the paired reference.")
    scores=load_gzip(a.scores) if a.scores else None
    if scores and scores["manifest_sha256"]!=sha(a.manifest):
        raise ValueError("Draft scores from the wrong workload.")
    draft={r["id"]:r for r in scores["rows"]} if scores else {}
    results=[]
    for arm in arms:
        out=[]
        cap_ceil=a.cap or 96
        if arm.get("width"):
            layers=scheduled_layers(len(p.layers),arm["skip"],arm["schedule"])
            p.prime_width(layers,round(p.intermediate*arm["width"]))
        for q in rows:
            tokens=q["prompt"]
            n=len(tokens)
            cap=min(q["output_tokens"],cap_ceil)
            nwork=reference_work(p,n)
            selection=0.0
            if arm["arm"]=="full":
                spans=[]
            elif arm.get("prefix"):
                spans=[(0,max(1,round(n*arm["prefix"])))]
            else:
                start=now()
                spans,_=choose_spans(q,arm.get("span",128),arm["keep"],arm["method"],tok,draft.get(q["id"]))
                selection=now()-start
            gpu=p
            d_ms=copy_ms=0
            db=pb=0
            recovered=base_rows=0
            dwork=Work()
            low_n=sum(hi-lo for lo,hi in spans)
            if a.mode=="partial" and arm["arm"]!="full":
                with torch.cuda.device(d.device):
                    start=now()
                    if arm.get("prefix"):
                        lo,hi=spans[0]
                        job=SpanJob(d,tokens,lo,hi,late_skip=arm.get("late_skip",0))
                        job.step(len(d.layers))
                        pieces,dwork=[job.result()],job.work
                    else:
                        pieces,dwork=batch_spans(d,tokens,spans,halo=arm.get("halo",0),
                                                 thin=arm.get("thin",0),anchor=arm.get("anchor",0),
                                                 late_skip=arm.get("late_skip",0))
                    sync(d.device)
                    d_ms=now()-start
                start=now()
                hand=integrate(p,tokens,cap,pieces,arm.get("recover",0),arm.get("rule","edge"))
                sync(p.device)
                p_ms=now()-start
                start=now()
                with torch.cuda.device(d.device):
                    logits,kv=hand.decode_cache(d)
                    sync(d.device)
                copy_ms=now()-start
                gpu=d
                pwork,db,pb,recovered,base_rows=hand.work,hand.d_to_p_bytes,hand.p_to_d_bytes,hand.recovered,hand.used_base_rows
            else:
                layers=scheduled_layers(len(p.layers),arm["skip"],arm["schedule"]) if "skip" in arm else []
                width=round(p.intermediate*arm["width"]) if arm.get("width") else None
                low=[i for lo,hi in spans for i in range(lo,hi)]
                start=now()
                logits,kv=p.prefill(tokens,cap,skip=set(layers),low_rows=low,width=width)
                sync(p.device)
                p_ms=now()-start
                pwork=Work(nwork.projection_rows,nwork.ffn_neuron_rows-len(layers)*low_n*(p.intermediate-(width or 0)),
                           nwork.pairs)
            with torch.cuda.device(gpu.device):
                ids,_,finish=gpu.generate(logits,kv,n,cap)
            answer=tok.decode(ids,skip_special_tokens=True)
            f1,em=(lambda s:(max(v[0] for v in s),max(v[1] for v in s)))([qa_pair(answer,y) for y in q["answer"]])
            if arm["arm"]=="full":
                reference=getattr(a,"_reference",{})
                reference[q["id"]]=logits.cpu()
                a._reference=reference
            measured=dict(id=q["id"],task=q["task"],f1=f1,em=em,tokens=n,outputs=len(ids),answer=answer,
                          output_ids=ids,finish=finish,selection_ms=selection,non_salient_rows=low_n,
                          draft_score_wall_ms=draft[q["id"]]["wall_ms"] if arm.get("method") in ("draft","hybrid") else 0,
                          d_prefill_ms=d_ms,p_prefill_integration_ms=p_ms,p_to_d_merge_ms=copy_ms,
                          used_non_salient_rows=base_rows,recovered_rows=recovered,d_to_p_bytes=db,p_to_d_bytes=pb,
                          native_work=nwork.dict(p),p_work=pwork.dict(p),d_work=dwork.dict(p),
                          **different(logits,a._reference[q["id"]].to(gpu.device)))
            out.append(measured)
            del logits,kv
            if len(out)%8==0 or len(out)==len(rows):
                print("QUALITY",arm["arm"],len(out),len(rows),round(mean(r["f1"] for r in out),4),flush=True)
        results.append(dict(config=arm,rows=out))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("correct","ffn","partial"))
    parser.add_argument("--gpus",required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--scores",type=Path)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--per-task",type=int,default=8)
    parser.add_argument("--cap",type=int,default=0)
    parser.add_argument("--lengths",type=int,nargs="+",default=[256,1024,4096,8192])
    a=parser.parse_args()
    uuids=setup(a)
    start=time()
    import torch
    from transformers import AutoTokenizer
    from .model import Dense,sync
    work=json.loads(a.manifest.read_text())
    rows=work["rows"]
    with torch.inference_mode():
        p=Dense(a.model,"cuda:0")
        d=Dense(a.model,"cuda:1") if a.mode!="ffn" else None
        if d is not None and not torch.cuda.can_device_access_peer(0,1):
            raise RuntimeError("No direct CUDA peer access between prepared roles.")
        for model in (p,d):
            if model:
                with torch.cuda.device(model.device):
                    logits,kv=model.prefill(rows[0]["prompt"][:256],8)
                    model.generate(logits,kv,256,4,True)
                    sync(model.device)
                    del logits,kv
        if a.mode=="correct":
            result=compare_correct(a,p,d,rows)
        else:
            count=defaultdict(int)
            keep=[]
            for r in rows:
                if count[r["task"]]<a.per_task:
                    keep.append(r)
                    count[r["task"]]+=1
            tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
            result=quality(a,p,d,keep,tokenizer)
    with gzip.open(a.out,"xt",encoding="utf8",compresslevel=5) as f:
        json.dump(dict(scope="CORRECTNESS_ONLY" if a.mode=="correct" else "MEASURED_OFFLINE",
                       mode=a.mode,gpu_uuids=uuids,model_revision=Path(a.model).name,
                       manifest_sha256=sha(a.manifest),plan_sha256=sha(a.plan) if a.plan else None,
                       source_sha256=sha(__file__),start_epoch=start,end_epoch=time(),latency_scope="synced host enclosure",
                       peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(len(uuids))],
                       data=result),f,separators=(",",":"))


if __name__=="__main__":
    main()
