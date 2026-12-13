"""Run a scoped official SwiftSpec single-query reference."""

import argparse
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess
from time import time

from ..sd_pdv_phase7.common import digest, read, write
from ..sd_pdv_phase7.history_dataset import percentile
from .external import physical


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","upstream","python","target","draft","dataset","dataset-cache"):
        p.add_argument("--"+key,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--gpus")
    g.add_argument("--gpu")
    p.add_argument("--calibrate-only",action="store_true")
    p.add_argument("--calibrated",type=Path)
    p.add_argument("--converted",type=Path,help="Reuse TP rank files from a matching scoped conversion.")
    p.add_argument("--port",type=int,default=29100)
    p.add_argument("--queries",type=int,default=16)
    a=p.parse_args()
    devices=(a.gpus or a.gpu).split(",")
    uuids,_=physical()
    allowed=(1,) if a.calibrate_only else (3,5)
    if len(devices) not in allowed or len(set(devices))!=len(devices) or not set(devices)<=set(uuids):
        raise ValueError("Use one exclusive Draft GPU and a reserved TP2 or TP4 Target group.")
    if a.converted and a.calibrate_only:
        p.error("A previously converted model is for inference, not calibration.")
    a.out.mkdir()
    tp=max(1,len(devices)-1)
    tree=a.upstream.resolve()
    path=tree/"data"/"mt_bench"/"question.jsonl"
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and digest(path)!=digest(a.dataset):
        raise ValueError("The benchmark source path contains different questions.")
    if not path.is_file():
        copy2(a.dataset,path)
    env=os.environ|dict(PYTHONPATH=os.pathsep.join(map(str,(tree,Path(__file__).resolve().parents[2]))),
        HF_HOME=str(a.dataset_cache),HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",OMP_NUM_THREADS="4",ENABLE_INTRA_NODE_COMM="1",
        GEMM_VERSION="2",ATTN_VERSION="2",FUSE_AR="1",A40_RUN="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",PYTHONUNBUFFERED="1")
    commands=[]
    def call(name,args,g,timeout):
        cmd=[str(a.python),"-B",*map(str,args)]
        local=env|{"CUDA_VISIBLE_DEVICES":",".join(uuids[d] for d in g),"NUM_DEVICES":str(len(g))}
        commands.append(dict(stage=name,command=cmd,visible_physical=g,epoch=time()))
        with (a.out/(name+".log")).open("xb") as fp:
            subprocess.run(cmd,cwd=tree,env=local,stdout=fp,stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL,check=True,timeout=timeout)
    def distributed(g,port):
        return ["-m","torch.distributed.run","--nnodes=1",f"--nproc-per-node={len(g)}",
                "--master-addr=127.0.0.1",f"--master-port={port}"]
    ckpt=a.converted.resolve() if a.converted else a.out.resolve()
    configs=dict(target_config_sha256=digest(a.target/"config.json"),
                 draft_config_sha256=digest(a.draft/"config.json"))
    source=None
    if a.converted:
        receipt=ckpt/"reference_invocation.json"
        old=read(receipt)
        if any(old.get(k)!=v for k,v in configs.items()):
            raise ValueError("The converted checkpoint has a different model configuration.")
        shards=[*(ckpt/f"target_model_tp{tp}_rank{i}.pt" for i in range(tp)),
                ckpt/"draft_model_tp1_rank0.pt"]
        recorded={r["stage"] for r in old["commands"]}
        if not {"target_convert","draft_convert"}<=recorded or not all(
                path.is_file() and path.stat().st_size>0 for path in shards):
            raise ValueError("The required independently converted TP shards are absent.")
        source=dict(receipt=str(receipt),receipt_sha256=digest(receipt),
                    shards={p.name:digest(p) for p in shards})
    try:
        arms=() if a.converted else (("target",a.target,devices[:tp]),("draft",a.draft,devices[-1:]))
        for i,(tag,model,g) in enumerate(arms):
            search=(a.calibrated or a.out)/(tag+"_awq.pt")
            if not a.calibrated:
                call(tag+"_calibration",["-m","awq.entry","--model_path",model,
                     "--w_bit","4","--q_group_size","128","--run_awq","--dump_awq",search],
                     g[:1],1550)
            if not a.calibrate_only:
                call(tag+"_convert",distributed(g,a.port+i)+[tree/"tinychat"/"convert_model.py",
                     "--model_type","llama","--model_path",model,"--q_group_size","128",
                     "--load_awq",search,"--store-ckpt-file-name",a.out/tag,"--precision","W4A16",
                     "--dtype","bf16"],g,1300)
        if a.calibrate_only:
            write(a.out/"reference_result.json",dict(status="OFFICIAL_CALIBRATION_ONLY",
                  weights_sha256={tag:digest(a.out/(tag+"_awq.pt")) for tag in ("target","draft")}))
            return
        answers=a.out/"answers.jsonl"
        # The upstream experiment puts one root width before its per-depth widths.
        depth=5
        widths=",".join(["8"]*(depth+1))
        call("official_single_query",distributed(devices,a.port+2)+["-m",__package__+".swift_worker",
             str(ckpt),str(tree/"tinychat"/"gen_bench.py"),"--ea-model-path",a.draft,
             "--base-model-path",a.target,"--load-ckpt-file-name","target",
             "--draft-load-ckpt-file-name","draft","--total-token","8","--top-k","8",
             "--depth",str(depth),"--widths",widths,"--bench-name","mt_bench",
             "--spec-type","pipe","--dtype","bfloat16","--target-tp-size",str(tp),
             "--temperature","0","--max-new-token","256","--question-begin","0",
             "--question-end",str(a.queries),"--answer-file",answers,"--bench-info","phase10_reference"],
             devices,1800)
        rows=[json.loads(x) for x in answers.read_text().splitlines() if x.strip()]
        turns=[(tokens,wall,prefill) for r in rows for choice in r["choices"]
               for tokens,wall,prefill in zip(choice["new_tokens"],choice["wall_time"],
                                               choice["prefill_time"],strict=True)
               if wall>0]
        generated=sum(r[0] for r in turns)
        seconds=sum(r[1] for r in turns)
        query_stats=dict(turns_timed=len(turns),generated_tokens=generated,
                         synchronized_generation_wall_s=seconds,
                         single_query_tok_s=generated/seconds if seconds else None,
                         turn_wall_p50_ms=percentile([r[1]*1000 for r in turns],.50),
                         turn_wall_p95_ms=percentile([r[1]*1000 for r in turns],.95),
                         upstream_prefill_p50_ms=percentile([r[2]*1000 for r in turns],.50))
        write(a.out/"reference_result.json",dict(status="REFERENCE_ONLY",mode="Pipe: sequential MT-Bench queries",
            n=len(rows),total_gpus=len(devices),target_tp=tp,draft_tp=1,weights="W4A16",activation="BF16",
            choices=sum(len(r.get("choices",[])) for r in rows),answers_sha256=digest(answers),
            scope="No multi-user arrival queue or matched Qwen3-8B SLO comparison.")|query_stats)
    finally:
        changed=subprocess.check_output(["git","diff","--binary","HEAD"],cwd=tree)
        from hashlib import sha256
        write(a.out/"reference_invocation.json",dict(
            commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=tree,text=True).strip(),
            source_sha256=digest(Path(__file__)),upstream_patch_sha256=sha256(changed).hexdigest(),
            launcher_sha256=digest(Path(__file__).with_name("swift_worker.py")),
            dataset_sha256=digest(a.dataset),converted_source=source,commands=commands)|configs)


if __name__=="__main__":
    main()
