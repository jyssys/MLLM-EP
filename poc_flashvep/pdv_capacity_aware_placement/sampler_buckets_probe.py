"""Diagnose new Native top-p kernel buckets with cold, process-local caches."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from .optimizer import save, sha


BATCHES = (16,24,48)
VOCAB = 151936


def child(args):
    import torch
    import vllm
    from vllm.v1.sample.ops import topk_topp_triton as k

    if torch.cuda.device_count()!=1:
        raise ValueError("This diagnostic requires exactly one visible reserved GPU.")
    device = torch.cuda.get_device_properties(0)
    split = {b:k._topp_split_count(b,device.multi_processor_count) for b in BATCHES}
    if len(set(split.values())) != len(BATCHES) or max(BATCHES)>k._SPLIT_MAX_BATCH:
        raise ValueError("The selected batch sizes do not span three Native split buckets.")
    rng = torch.Generator(device="cuda").manual_seed(601214)
    tensors = {}
    for b in BATCHES:
        logits = torch.randn((b,VOCAB), device="cuda", dtype=torch.float32,generator=rng)
        ks = torch.full((b,),VOCAB,device="cuda",dtype=torch.int32)
        ks[::2] = 20
        ps = torch.full((b,),.9,device="cuda")
        tensors[b] = logits,ks,ps

    def call(b):
        logits,ks,ps = tensors[b]
        logits=logits.clone()
        torch.cuda.synchronize()
        started=perf_counter()
        output=k.apply_top_k_top_p_triton(logits,ks,ps)
        torch.cuda.synchronize()
        return output,1000*(perf_counter()-started)

    warmed = BATCHES if args.mode=="coverage" else BATCHES[:1]
    warm = {b:call(b)[1] for b in warmed}
    rows = []
    for b in BATCHES:
        output,first=call(b)
        digest=hashlib.sha256(torch.isfinite(output).cpu().numpy().tobytes()).hexdigest()
        rows.append(dict(batch=b,split=split[b],first_wall_ms=first,
                         repeat_wall_ms=[call(b)[1] for _ in range(5)],mask_sha256=digest))
    save(args.root/"result.json",dict(mode=args.mode,warm_wall_ms=warm,rows=rows,
         native_version=vllm.__version__,sampler_source_sha256=sha(Path(k.__file__)),
         device_name=device.name,device_uuid=str(getattr(device,"uuid",None)),
         physical_sms=device.multi_processor_count))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--mode",choices=("reference","coverage"))
    a=p.parse_args()
    if a.mode:
        return child(a)
    gpu_uuid=subprocess.check_output(["nvidia-smi","--id",str(a.gpu),"--query-gpu=uuid",
                                      "--format=csv,noheader"],text=True).strip()
    if not re.fullmatch(r"GPU-[0-9a-f-]{36}",gpu_uuid):
        p.error("The selected physical GPU did not resolve to a single UUID.")
    a.root.mkdir(parents=True,exist_ok=False)
    records=[]
    for rid,order in enumerate((("reference","coverage"),("coverage","reference")),1):
        for mode in order:
            path=a.root/f"r{rid}_{mode}"
            path.mkdir(exist_ok=False)
            env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=gpu_uuid,
                     TRITON_CACHE_DIR=str(path/"triton"), VLLM_CACHE_ROOT=str(path/"vllm"),
                     TORCHINDUCTOR_CACHE_DIR=str(path/"inductor"))
            cmd=[sys.executable,"-B","-m",__spec__.name,"--root",str(path),
                 "--gpu",str(a.gpu),"--mode",mode]
            with (path/"worker.log").open("x") as f:
                subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=150)
            rec=json.loads((path/"result.json").read_text())
            rec["start_pair"]=rid
            rec["command"]=cmd
            rec["worker_log_sha256"]=sha(path/"worker.log")
            records.append(rec)
    for b in BATCHES:
        if len({r["mask_sha256"] for x in records for r in x["rows"] if r["batch"]==b}) != 1:
            raise ValueError("The two warm-up paths computed different measured masks.")
    save(a.root/"physical_control.json",dict(
        scope="DIAGNOSTIC_NATIVE_SAMPLER_MICROBENCHMARK_NOT_ONLINE",
        limit="No model forward, HTTP, or serving. Random synthetic logits and an isolated cache per process. "
              "Wall time synchronizes before and after the Native call and can include host compilation. "
              "Not a physical GPU busy estimate or proof of removing Online JIT.",
        physical_gpu=a.gpu,physical_gpu_uuid=gpu_uuid,records=records))


if __name__=="__main__":
    main()
