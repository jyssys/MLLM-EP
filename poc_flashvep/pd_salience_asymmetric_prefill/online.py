"""Open-loop screen for repeated, decode-first ahead-of-time prefill."""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import time

from ..pd_prefill_acceleration_composability.nvlink import delta, snapshot
from ..pd_tts_salience_workload_reduction.serve import available, sha, write
from ..pd_prefill_acceleration_composability.benchmark import prompt_hash, percentile


def warm_and_guard(p,d,rows,o,draft=None):
    import torch
    from .cooperative import CausalChunkJob,SpanJob,PackedSpanJob
    from .model import now,sync
    p_samples=[]
    for model in (p,d):
        with torch.cuda.device(model.device):
            logits,kv=model.prefill(rows[0]["prompt"][:1024],16)
            model.generate(logits,kv,1024,4,True)
            sync(model.device)
            del logits,kv
    with torch.cuda.device(p.device):
        for row in sorted(rows,key=lambda x:len(x["prompt"]))[::max(1,len(rows)//5)]:
            start=now()
            l,kv=p.prefill(row["prompt"],16)
            sync(p.device)
            p_samples.append(dict(n=len(row["prompt"]),wall_ms=now()-start))
            del l,kv
    # Do not use measured future completion or an observed entire idle gap online.
    floor=.55*min(r["wall_ms"]/r["n"] for r in p_samples)
    if o["variant"]=="sp_d":
        from .layer_draft import DraftJob
        sample=sorted((r for r in rows if len(r["prompt"])<=o["draft_max_input"]),key=lambda r:len(r["prompt"]))[-3:]
        quanta=[]
        with torch.cuda.device(draft.device):
            store=draft.allocate(o["draft_max_input"]+o["lookahead"]) if o["reserve_draft"] else None
            for j,r in enumerate([sample[-1],*sample] if sample else []):
                t=now()
                job=DraftJob(draft,r["prompt"],o["lookahead"],store)
                while True:
                    phase=job.phase
                    done=job.step(1)
                    if done:
                        job.result()
                    sync(draft.device)
                    end=now()
                    quanta.append(dict(ms=end-t,phase=phase,n=len(r["prompt"]),priming=j==0))
                    t=end
                    if done:
                        break
                del job
        core=[r["ms"] for r in quanta if not r["priming"]]
        return dict(p_floor_ms_token=floor,p_samples=p_samples,quanta=quanta,
                    max=max(core,default=None),eligible=bool(core) and max(core)<=o["quantum_cap_ms"])
    if o["variant"] not in ("exact","asym","chain"):
        return dict(p_floor_ms_token=floor,p_samples=p_samples,eligible=False)
    quanta=[]
    with torch.cuda.device(d.device):
        for j,row in enumerate(rows[:4]):
            tokens=row["prompt"]
            since=now()
            if o["variant"]=="exact":
                size=min(o["prefix"],len(tokens)-1)
                job=SpanJob(d,tokens,0,size)
            elif o["variant"]=="chain":
                capacity=min(o["prefix"],len(tokens)-1)
                lo=max(0,capacity-o["chain_chunk"])
                cache=d.allocate(capacity)
                cache.zero_()  # Shape/timing probe only; online jobs always use valid preceding state.
                job=CausalChunkJob(d,tokens,lo,capacity,cache,set(range(lo,capacity,2)),o["chain_skip"])
            else:
                span=o["span"]
                pieces=[(i,i+span) for i in range(0,o["group_spans"]*span,span)]
                job=PackedSpanJob(d,tokens,pieces,thin=o["thin"],halo=o["halo"])
            while True:
                finished=job.step(o["quantum_layers"])
                if finished:
                    materialized=job.pieces() if o["variant"]=="asym" else [job.result()]
                sync(d.device)
                end=now()
                quanta.append(dict(ms=end-since,request=j,end_layer=job.cursor,priming=j==0))
                since=end
                if finished:
                    del job,materialized
                    break
    core=[r["ms"] for r in quanta if not r["priming"]]
    return dict(p_floor_ms_token=floor,p_samples=p_samples,quanta=quanta,p99=percentile(core,.99),
                max=max(core),eligible=max(core)<=o["quantum_cap_ms"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True)
    ap.add_argument("--draft")
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--calibration",type=Path,
                    help="Separate frozen prompts for startup; required for strict online evidence.")
    ap.add_argument("--context-capacity",type=int,default=32768)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--gpus",default="0,1")
    ap.add_argument("--variants",nargs="+",choices=("full","exact","asym","chain","sp_p","sp_d","p_ffn"),required=True)
    ap.add_argument("--fixed",type=int,default=16)
    ap.add_argument("--count",type=int,default=64)
    ap.add_argument("--scale",type=float,default=1)
    ap.add_argument("--span",type=int,default=128)
    ap.add_argument("--group-spans",type=int,default=4)
    ap.add_argument("--keep",type=float,default=.70)
    ap.add_argument("--prefix",type=int,default=512)
    ap.add_argument("--chain-chunk",type=int,choices=(128,256,512),default=128)
    ap.add_argument("--chain-skip",type=int,choices=(0,9,18),default=0)
    ap.add_argument("--chain-p-reduce",action="store_true")
    ap.add_argument("--recovery",type=float,default=.20)
    ap.add_argument("--rule",choices=("edge","first","spaced"),default="edge")
    ap.add_argument("--thin",type=int,default=0)
    ap.add_argument("--halo",type=int,default=0)
    ap.add_argument("--inflight",type=int,default=2)
    ap.add_argument("--bg-gib",type=float,default=2)
    ap.add_argument("--quantum-cap-ms",type=float,default=12)
    ap.add_argument("--guard-ms",type=float,default=4)
    ap.add_argument("--quantum-layers",type=int,default=2)
    ap.add_argument("--prime-workers",action="store_true")
    ap.add_argument("--decode-slots",type=int,choices=(0,1,2,3,4),default=0)
    ap.add_argument("--bg-graph",action="store_true")
    ap.add_argument("--lookahead-requests",type=int,choices=(1,2,3),default=1)
    ap.add_argument("--max-groups",type=int,choices=(0,1,2,4,8),default=0,
                    help="Cap optional spans per request; zero preserves all selected groups.")
    ap.add_argument("--lookahead",type=int,default=8)
    ap.add_argument("--p-layer-draft",action="store_true")
    ap.add_argument("--draft-max-input",type=int,default=12288)
    ap.add_argument("--reserve-draft",action="store_true")
    ap.add_argument("--sp-keep",type=float,default=.70)
    ap.add_argument("--sp-position-original",action="store_true")
    a=ap.parse_args()
    gpus=list(map(int,a.gpus.split(",")))
    if len(set(gpus))!=2 or len(gpus)!=2 or a.count<2 or a.scale<=0 or not 1<=a.quantum_layers<=4:
        ap.error("Need two distinct owned GPUs and bounded quanta.")
    if any(arm.startswith("sp_") for arm in a.variants) and not a.draft:
        ap.error("SP must run a real drafter.")
    if "sp_d" in a.variants and (a.lookahead!=1 or not 4096<=a.draft_max_input<=12288):
        ap.error("D-side layer draft is restricted to the validated one-lookahead screen.")
    if a.group_spans*a.span>4096 or a.prefix>2048 or not 1<=a.chain_chunk<=a.prefix:
        ap.error("Background geometry exceeds the prototype's frozen bounds.")
    if a.bg_graph and a.halo:
        ap.error("Graph background uses fixed full width spans with no halo.")
    uuid=available(gpus)
    os.environ["CUDA_VISIBLE_DEVICES"]=",".join(uuid)
    dependencies=("online.py","pipeline.py","model.py","cooperative.py","selectors.py",
                  "decode_graph.py","background_graph.py","layer_draft.py")
    source={name:sha(Path(__file__).with_name(name)) for name in dependencies}
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(a.manifest.read_text())
    rows=manifest["rows"][:a.count]
    if len(rows)!=a.count or rows[0]["at_s"]!=0:
        ap.error("Insufficient frozen requests or invalid arrival origin.")
    if any(r["prompt_sha256"]!=prompt_hash(r["prompt"]) for r in rows):
        ap.error("Frozen prompt mismatch.")
    cal=json.loads(a.calibration.read_text())["rows"] if a.calibration else rows
    if a.calibration:
        for key in ("id","prompt_sha256","context_sha256"):
            if {r[key] for r in cal if key in r}&{r[key] for r in rows if key in r}:
                ap.error(f"Calibration and evaluation overlap on {key}.")
    if not cal or any(r["prompt_sha256"]!=prompt_hash(r["prompt"]) for r in cal):
        ap.error("Invalid calibration manifest.")
    if a.context_capacity>40960 or any(len(r["prompt"])+(a.fixed or r["output_tokens"])>a.context_capacity for r in rows):
        ap.error("An eval request violates the frozen capacity contract.")
    sample=max((r["prompt"] for r in cal),key=len)
    import torch
    from transformers import AutoTokenizer
    from .pipeline import Pipeline
    from .model import Dense
    start=time()
    if not torch.cuda.can_device_access_peer(0,1):
        raise RuntimeError("Owned GPUs lack direct peer access.")
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True,trust_remote_code=False)
    p,d=Dense(a.model,"cuda:0"),Dense(a.model,"cuda:1")
    scores=None
    options={k:v for k,v in vars(a).items() if isinstance(v,(str,bool,float,int))}
    options["bg_bytes"]=int(a.bg_gib*2**30)
    options["prime_workers"]=a.prime_workers or bool(a.decode_slots)
    receipts=[]
    with torch.inference_mode():
        for arm in a.variants:
            policy={**options,"variant":arm}
            layer_draft=None
            if arm=="sp_d" or (arm=="sp_p" and a.p_layer_draft):
                td=AutoTokenizer.from_pretrained(a.draft,local_files_only=True,trust_remote_code=False)
                if td.get_vocab()!=tok.get_vocab():
                    raise ValueError("Layer-draft vocabulary mismatch.")
                layer_draft=Dense(a.draft,d.device if arm=="sp_d" else p.device)
            guard=warm_and_guard(p,d,cal,policy,layer_draft)
            policy["p_floor_ms_token"]=guard["p_floor_ms_token"]
            policy["background_enabled"]=guard["eligible"] and arm in ("exact","asym","chain","sp_d")
            if arm=="sp_p" and scores is None and layer_draft is None:
                from ..pd_tts_salience_workload_reduction.salience import Drafter
                scores=Drafter(a.draft)
                if scores.tokenizer.get_vocab()!=tok.get_vocab():
                    raise ValueError("P-drafter vocabulary mismatch.")
                    scores.score(cal[0],a.lookahead,0)
            for i in (0,1):
                torch.cuda.reset_peak_memory_stats(i)
            pipe=Pipeline(p,d,tok,policy)
            pipe.layer_draft=layer_draft
            if arm=="sp_p":
                pipe.cut_draft=scores
            link=snapshot(uuid)
            rec,events,stats=pipe.run(rows,a.scale,sample)
            counters=delta(link,snapshot(uuid))
            for row in rec:
                row["decoded"]=tok.decode(row["output_ids"],skip_special_tokens=True)
            artifact=a.out/f"{arm}.json.gz"
            with gzip.open(artifact,"xt",encoding="utf8",compresslevel=6) as file:
                json.dump(dict(scope="MEASURED_ONLINE_SCREEN",
                               runtime="PyTorch/FA3 with one P queue and bounded continuous graph decode batches"
                                          if a.decode_slots else "PyTorch/FA3 with single-request eager decode, not vLLM",
                               model_revision=Path(a.model).name,gpu_uuids=uuid,options=policy,
                               draft_revision=Path(a.draft).name if arm.startswith("sp_") else None,
                               source_sha256=source,
                               calibration_policy="disjoint" if a.calibration else "evaluation_warmup_diagnostic",
                               calibration_sha256=sha(a.calibration) if a.calibration else None,
                               manifest_sha256=sha(a.manifest),guard=guard,origin_ms=pipe.origin,
                               summary=stats,records=rec,timeline=events,nvlink_delta_kib=counters,
                               peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in (0,1)]),
                          file,separators=(",",":"))
            receipts.append(dict(arm=arm,sha256=sha(artifact),summary=stats))
            print(arm,json.dumps(stats),flush=True)
            if layer_draft is not None:
                pipe.layer_draft=None
                del layer_draft
    write(a.out/"receipt.json",dict(start_epoch=start,end_epoch=time(),runs=receipts,
                                    calibration_sha256=sha(a.calibration) if a.calibration else None,
                                    source_sha256=source,
                                    source_changed=any(sha(Path(__file__).with_name(k))!=s for k,s in source.items())))


if __name__=="__main__":
    main()
