"""Independent reference evaluation. Do not score these as common vLLM arms."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
from threading import Thread
from time import monotonic,sleep,time

from ..sd_pdv_phase5.reference import only_local_sockets,wait
from ..sd_pdv_phase7.common import digest, read, write


def mark_window(out):
    import torch

    wait([],monotonic()+180,lambda:(out/"arrivals.json").exists())
    origin=read(out/"arrivals.json")["zero"]
    sleep(max(0.,origin+12-monotonic()))
    torch.cuda.nvtx.range_push("phase10-window")
    try:
        sleep(max(0.,origin+38-monotonic()))
    finally:
        torch.cuda.nvtx.range_pop()


def star_ar(model, ids, cap):
    """Use the same StarSD Target kernels without a speculative tree."""
    import torch
    from eagle.model.kv_cache import initialize_past_key_values

    with torch.inference_mode():
        cache, _, _=initialize_past_key_values(model.base_model,max_length=1536)
        model.base_model.model.tree_mask=None
        model.base_model.model.tree_mode=None
        next_input=ids
        output=[]
        for _ in range(cap):
            result=model.base_model(next_input,past_key_values=cache,use_cache=True)
            next_input=result.logits[:,-1:,:].argmax(dim=-1)
            token=next_input.item()
            output.append(token)
            if token==model.tokenizer.eos_token_id:
                break
    return output


def star_child(a):
    only_local_sockets()
    if a.profile_window:
        Thread(target=mark_window,args=(a.out,),daemon=True).start()
    if a.kind=="star_draft":
        from draft_server import DraftServer

        s=DraftServer(a.port)
        s.initialize_model()
        s.start_server()
        (a.out/"draft.ready").touch(exist_ok=False)
        try:
            while not (a.out/"draft.stop").is_file():
                sleep(.2)
        finally:
            s.stop_server()
        return
    from base_client import BaseModelClient
    from eagle.model.config_loader import config as StarSD_config

    c=BaseModelClient()
    c.connect_to_draft_server("127.0.0.1",a.port)
    try:
        c.initialize_model()
        text = "USER: Explain why ice floats on water. ASSISTANT:"
        model=c.model
        def translate(prompt):
            return model.tokenizer(prompt,return_tensors="pt").input_ids.to("cuda:0")
        def generate(prompt):
            ids=translate(prompt)
            y=model.eagenerate(ids,temperature=0.,max_new_tokens=a.cap,max_length=1536,
                               client_tag=c.client_tag)[0]
            actual=y[0,ids.shape[1]:].detach().cpu().tolist()
            suffix=actual[:a.cap]
            if model.tokenizer.eos_token_id in suffix:
                suffix=suffix[:suffix.index(model.tokenizer.eos_token_id)+1]
            return suffix,len(actual)
        if not generate(text)[0]:
            raise RuntimeError("No StarSD warm-up output.")
        (a.out/f"target{a.lane}.ready").touch(exist_ok=False)
        wait([],monotonic()+180,lambda:(a.out/"arrivals.json").exists())
        data=read(a.out/"arrivals.json")
        rows=[]
        for r in data["rows"]:
            if r["lane"]!=a.lane:
                continue
            at=data["zero"]+r["arrival"]
            sleep(max(0.,at-monotonic()))
            start=monotonic()
            output,actual_count=generate(r["prompt"])
            rows.append(dict(index=r["index"],question=r["question"],scheduled=at,start=start,
                             done=monotonic(),output_ids=output,completed=bool(output),
                             upstream_generated_tokens=actual_count))
        write(a.out/f"target{a.lane}.serving.json",rows)
        comparisons=[]
        if a.correct and a.star_ar=="hf":
            import torch
            from transformers import AutoModelForCausalLM

            reference=AutoModelForCausalLM.from_pretrained(StarSD_config.base_model_path,
                torch_dtype=torch.float16,local_files_only=True,attn_implementation="eager").to("cuda:0").eval()
        for row in rows[:a.correct]:
            r=data["rows"][row["index"]]
            ids=translate(r["prompt"])
            if a.star_ar=="hf":
                pred=reference.generate(ids,do_sample=False,max_new_tokens=a.cap,use_cache=True,
                                         pad_token_id=model.tokenizer.eos_token_id)
                ref=pred[0,ids.shape[1]:].detach().cpu().tolist()[:a.cap]
            else:
                ref=star_ar(model,ids,a.cap)
            comparisons.append(dict(index=row["index"],match=ref==row["output_ids"],
                                    reference_ids=ref))
        write(a.out/f"target{a.lane}.correctness.json",comparisons)
    finally:
        c.disconnect()


def physical():
    output=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,pci.bus_id",
                                    "--format=csv,noheader"],text=True)
    columns=[line.split(", ") for line in output.splitlines()]
    return {i:u for i,u,_ in columns}, {i:str(n) for n,(i,_,_) in enumerate(sorted(columns,key=lambda x:x[2]))}


def stop(*_):
    raise KeyboardInterrupt


def cleanup(children):
    for child in reversed(children):
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait(timeout=15)


def quantile(v,q):
    v=sorted(v)
    i=(len(v)-1)*q
    return v[int(i)]+(i%1)*(v[min(int(i)+1,len(v)-1)]-v[int(i)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",required=True,choices=("star","mine","star_draft","star_target"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--python",type=Path)
    p.add_argument("--dependencies",type=Path)
    p.add_argument("--gpus",default="")
    p.add_argument("--pool",type=Path)
    p.add_argument("--port",type=int,default=28850)
    p.add_argument("--n",type=int,default=64)
    p.add_argument("--qps",type=float,default=1.35)
    p.add_argument("--cap",type=int,default=96)
    p.add_argument("--correct",type=int,default=16)
    p.add_argument("--lane",type=int,default=0)
    p.add_argument("--memory-blocks",type=int)
    p.add_argument("--max-seqs",type=int,default=32)
    p.add_argument("--tetris",action="store_true")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--in-process",action="store_true")
    p.add_argument("--role",choices=("mine","ar","sd"),default="mine")
    p.add_argument("--engine-timeout",type=int,default=900)
    p.add_argument("--star-ar",choices=("same-target","hf"),default="same-target")
    p.add_argument("--profile-window",action="store_true")
    a=p.parse_args()
    signal.signal(signal.SIGTERM,stop)
    if a.kind in ("star_draft","star_target"):
        star_child(a)
        return
    if not a.upstream or not a.python:
        p.error("The reference needs the pinned tree and an isolated interpreter.")
    physical_uuids, pci=physical()
    devices=a.gpus.split(",")
    if len(devices)!=len(set(devices)) or not all(d in physical_uuids for d in devices):
        p.error("Reference devices must be physical GPU IDs.")
    a.out.mkdir()
    own=[]
    tree=a.upstream.resolve()
    env=os.environ | dict(PYTHONPATH=os.pathsep.join(str(x) for x in (
        tree,a.dependencies,Path(__file__).resolve().parents[2]) if x),
        HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",PYTHONUNBUFFERED="1",CUDA_DEVICE_ORDER="PCI_BUS_ID")
    command_receipts=[]
    with ExitStack() as stack:
        def launch(tag,args,ids,numeric=False,extra=None):
            gpu=pci if numeric else physical_uuids
            cmd=[str(a.python),"-B",*args]
            fp=stack.enter_context((a.out/f"{tag}.log").open("xb"))
            e=env|{"CUDA_VISIBLE_DEVICES":",".join(gpu[x] for x in ids)}|(extra or {})
            if a.profile_window:
                cmd=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
                     "--capture-range=nvtx","--nvtx-capture=phase10-window","--capture-range-end=stop",
                     "--kill=none","--export=sqlite","--output",str(a.out/tag),*cmd]
                e["NSYS_NVTX_PROFILER_REGISTER_ONLY"]="0"
            child=subprocess.Popen(cmd,cwd=tree,env=e,stdin=subprocess.DEVNULL,stdout=fp,
                                   stderr=subprocess.STDOUT,start_new_session=True)
            command_receipts.append(dict(command=cmd,physical_gpus=ids,visible=e["CUDA_VISIBLE_DEVICES"]))
            own.append(child)
            return child
        try:
            if a.kind=="mine":
                if not a.pool:
                    p.error("MineDraft needs a known public request bank.")
                tp=len(devices)-int(a.role=="mine")
                args=["-m",__package__+".mine_reference","--out",str(a.out/"engine"),
                      "--pool",str(a.pool),"--role",a.role,"--tp",str(tp),"--n",str(a.n),
                      "--qps",str(a.qps),"--cap",str(a.cap),"--max-seqs",str(a.max_seqs)]
                if a.memory_blocks:
                    args+=["--blocks",str(a.memory_blocks)]
                args+=["--tetris"] if a.tetris else []
                args+=["--eager"] if a.eager else []
                args+=["--in-process"] if a.in_process else []
                child=launch("engine",args,devices,numeric=True,extra=dict(
                    VLLM_USE_V1="0",VLLM_PLUGINS="" if a.role=="ar" else "minedraft",
                    VLLM_WORKER_MULTIPROC_METHOD="spawn"))
                state=child.wait(timeout=a.engine_timeout)
                if state!=0:
                    raise RuntimeError(f"MineDraft engine exit {state}.")
            else:
                if len(devices)<3:
                    p.error("Use at least two concurrent official StarSD Targets.")
                def child_kind(kind):
                    return ["-m",__package__+".external","--kind",kind,"--out",str(a.out),
                            "--port",str(a.port),"--cap",str(a.cap),"--correct",str(a.correct),
                            "--star-ar",a.star_ar]+(["--profile-window"] if a.profile_window else [])
                launch("draft",child_kind("star_draft"),devices[:1])
                wait(own,monotonic()+180,lambda:(a.out/"draft.ready").exists())
                for i,d in enumerate(devices[1:]):
                    launch(f"target{i}",child_kind("star_target")+["--lane",str(i)],[d])
                    sleep(.20)
                lanes=len(devices)-1
                wait(own,monotonic()+180,lambda:all((a.out/f"target{i}.ready").exists()
                                                     for i in range(lanes)))
                questions=[json.loads(line) for line in (tree/"question.jsonl").read_text().splitlines()]
                rng=random.Random(276130)
                rng.shuffle(questions)
                rows=[]
                arrival=0.
                for i in range(a.n):
                    q=questions[i%len(questions)]
                    rows.append(dict(index=i,question=q["question_id"],lane=i%lanes,arrival=arrival,
                                     prompt="USER: "+q["turns"][0]+" ASSISTANT:"))
                    arrival+=rng.expovariate(a.qps)
                write(a.out/"arrivals.json",dict(zero=monotonic()+1.,rows=rows))
                wait(own,monotonic()+max(300.,a.n/a.qps*3.),lambda:all(x.poll()==0 for x in own[1:]))
                counts=[r for i in range(lanes) for r in read(a.out/f"target{i}.serving.json")]
                exact=[r for i in range(lanes) for r in read(a.out/f"target{i}.correctness.json")]
                (a.out/"draft.stop").touch(exist_ok=False)
                own[0].wait(timeout=35)
                result=dict(status="REFERENCE_ONLY",kind="STAR_OPEN_LOOP_SINGLE_SEQUENCE_PER_TARGET",
                    offered=len(rows),completed=sum(r["completed"] for r in counts),
                    actual_gpus=len(devices),offered_arrival_seconds=rows[-1]["arrival"],
                    e2e_p95_ms=quantile([(r["done"]-r["scheduled"])*1000 for r in counts],.95),
                    queue_p95_ms=quantile([(r["start"]-r["scheduled"])*1000 for r in counts],.95),
                    tokens=sum(len(r["output_ids"]) for r in counts),
                    generated_before_cap=sum(r["upstream_generated_tokens"] for r in counts),
                    ar_exact=sum(r["match"] for r in exact),ar_checked=len(exact),
                    ar_contract=a.star_ar,profile_window=a.profile_window,
                    streaming_metrics="UNOBSERVED_NON_STREAMING_UPSTREAM_CALL")
                write(a.out/"reference_result.json",result)
                print(result,flush=True)
        finally:
            cleanup(own)
            patch_id=subprocess.check_output(["git","diff","--binary","HEAD"],cwd=tree)
            from hashlib import sha256
            write(a.out/"reference_invocation.json",dict(epoch=time(),kind=a.kind,upstream=str(tree),
                commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=tree,text=True).strip(),
                patch_sha256=sha256(patch_id).hexdigest(),source_sha256=digest(Path(__file__)),
                gpus=devices,commands=command_receipts,python=str(a.python)))


if __name__=="__main__":
    main()
