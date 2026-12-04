"""Start native generator and PRM servers for a declared GPU placement."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep, time
from types import SimpleNamespace

from ..pd_prefill_acceleration_composability.dense import available, check_ports, close, query_gpu
from ..pd_tts_salience_workload_reduction.serve import lane_command, online, profile_descendant, sha, write


def make_plan(gpus, layout):
    if len(gpus) != len(set(gpus)) or len(gpus) != len(layout):
        raise ValueError("Specify one role set for each distinct GPU.")
    if any(role not in {"p", "d", "v", "pd", "pv", "dv", "pdv"} for role in layout):
        raise ValueError("Unknown placement role.")
    plan=[]
    for gpu, role in zip(gpus, layout, strict=True):
        if "p" in role or "d" in role:
            plan.append((gpu, "agg" if "pd" in role else role[0]))
        if "v" in role:
            plan.append((gpu, "v"))
    gen={role for _,role in plan if role!="v"}
    if gen not in (set(), {"p","d"}, {"agg"}):
        raise ValueError("Use an aggregated generator or include both P and D.")
    return sorted(plan,key=lambda item:item[1]=="v")


def command(a, port, gpu, role):
    if role=="v":
        pooler={"tok_pooling_type":"STEP", "step_tag_id":a.step_tag}
        cmd=[sys.executable,"-B","-m","vllm.entrypoints.openai.api_server",
             "--host","127.0.0.1","--port",str(port),"--model",str(a.prm),
             "--served-model-name","prm","--runner","pooling","--dtype","bfloat16",
             "--max-model-len",str(a.v_context),"--max-num-batched-tokens",str(a.v_batch),
             "--max-num-seqs",str(a.v_seqs),"--block-size",str(a.block),
             "--kv-cache-memory-bytes",str(a.v_kv*2**30),"--gpu-memory-utilization",".38",
             "--pooler-config",json.dumps(pooler),
             "--enable-prefix-caching" if a.v_apc else "--no-enable-prefix-caching"]
        if a.v_enforce_eager:
            cmd.append("--enforce-eager")
        if a.trust_config:
            cmd.append("--trust-remote-code")
        return cmd
    gen=SimpleNamespace(python=Path(sys.executable),model=a.model,kv_gib=a.gen_kv,d_kv_gib=None,
                        context=a.context,batch_tokens=a.gen_batch,seqs=a.gen_seqs,block=a.block,
                        apc=not a.no_gen_apc,profile=None)
    cmd=lane_command(gen,port,[gpu],role)+["--gpu-memory-utilization",".42"]
    if a.gen_eager:
        cmd.append("--enforce-eager")
    if a.compact_grammar:
        cmd+=["--structured-outputs-config",'{"backend":"xgrammar","disable_any_whitespace":true}']
    return cmd


def launch(a):
    ids=list(map(int,a.gpus.split(",")))
    layout=a.layout.split(",")
    plan=make_plan(ids, layout)
    if any(r=="v" for _,r in plan) and not a.prm:
        raise ValueError("A verifier placement requires a local --prm revision.")
    mapping=dict(zip(ids,available(ids),strict=True))
    ports=list(range(a.port,a.port+len(plan)))
    check_ports(ports+[x+100 for x in ports])
    a.out.mkdir(parents=True,exist_ok=False)
    launched=[]
    lanes=[]

    def start_gpu(gpu,role,port):
        command_line=command(a,port,gpu,role)
        if role==a.profile_role:
            command_line=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
                          "--capture-range=cudaProfilerApi","--capture-range-end=stop",
                          "--cuda-graph-trace=node","-o",str(a.out/f"gpu{gpu}_{role}"),
                          *command_line,"--profiler-config",'{"profiler":"cuda"}']
        settings=dict(CUDA_VISIBLE_DEVICES=mapping[gpu],VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      VLLM_NIXL_SIDE_CHANNEL_PORT=str(port+100),VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
                      VLLM_KV_CACHE_LAYOUT="HND", HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      VLLM_NO_USAGE_STATS="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2",
                      PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH',os.defpath)}")
        with (a.out/f"gpu{gpu}_{role}.log").open("xb") as output:
            proc=subprocess.Popen(command_line,stdout=output,stderr=subprocess.STDOUT,
                                  start_new_session=True,env={**os.environ,**settings})
        launched.append(proc)
        lanes.append(dict(index=len(lanes),role=role,gpu=[gpu],uuids=[mapping[gpu]],
                          url=f"http://127.0.0.1:{port}",pid=proc.pid,cmd=command_line,env=settings))

    def wait_ready():
        deadline=monotonic()+a.timeout
        while monotonic()<deadline:
            if any(p.poll() is not None for p in launched):
                raise RuntimeError(f"Worker exited at startup: {[p.poll() for p in launched]}")
            if all(online(lane["url"]) for lane in lanes):
                return
            sleep(.5)
        raise TimeoutError("Native workers did not initialize.")

    versions={p:version(p) for p in ("vllm","torch","transformers","nixl","xgrammar")}
    runtime_path=Path(sys.executable).parent.parent
    details=dict(layout=layout,requested_gpus=ids,controller=os.getpid(),started_epoch=time(),
                 vllm_env=str(runtime_path),versions=versions,controller_sha256=sha(__file__),
                 source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 gen_snapshot=a.model.name,prm_snapshot=a.prm.name if a.prm else None,
                 gen_kv_gib=a.gen_kv,v_kv_gib=a.v_kv,cpu_load=os.getloadavg())
    try:
        # Initialize one worker at a time per device. Simultaneous memory
        # profiling of two models on one GPU would invalidate both receipts.
        for grouped_roles in ({"p","d","agg"},{"v"}):
            for (gpu,role),port in zip(plan,ports,strict=True):
                if role in grouped_roles:
                    start_gpu(gpu,role,port)
            wait_ready()
        occupied=[dict(uuid=u,pid=int(p),used_mib=int(m),session=os.getsid(int(p)))
                  for u,p,m in query_gpu("compute-apps","gpu_uuid,pid,used_memory")
                  if u in mapping.values()]
        if not all(any(app["uuid"]==lane["uuids"][0] and
                       (app["session"]==lane["pid"] or
                        (lane["role"]==a.profile_role and profile_descendant(app["pid"],lane["pid"])))
                       for lane in lanes) for app in occupied):
            raise RuntimeError(f"GPU process ownership does not match worker sessions: {occupied}")
        if any(not any(app["uuid"]==lane["uuids"][0] and
                       (app["session"]==lane["pid"] or
                        (lane["role"]==a.profile_role and profile_descendant(app["pid"],lane["pid"])))
                       for app in occupied) for lane in lanes):
            raise RuntimeError("A ready lane did not have a resident GPU process.")
        write(a.out/"ready.json",dict(**details,lanes=lanes,active_gpu_processes=occupied))
        print("READY",[(x["role"],x["gpu"],x["url"]) for x in lanes],flush=True)
        while all(p.poll() is None for p in launched):
            sleep(.5)
        raise RuntimeError(f"Native worker failed: {[p.poll() for p in launched]}")
    finally:
        close(launched)
        write(a.out/"closed.json",dict(**details,lanes=lanes,ended_epoch=time(),
                                      exit_codes=[p.poll() for p in launched]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",required=True)
    p.add_argument("--layout",required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--prm",type=Path)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--profile-role",choices=("p","d","v","agg"))
    for k,default in dict(context=16384,gen_batch=4096,gen_seqs=64,gen_kv=18,
                          v_context=4096,v_batch=4096,v_seqs=64,v_kv=8,
                          block=128,step_tag=151651,timeout=380).items():
        p.add_argument("--"+k.replace("_","-"),type=int,default=default)
    for flag in ("v-apc","v-enforce-eager","gen-eager","no-gen-apc","trust-config","compact-grammar"):
        p.add_argument("--"+flag,action="store_true")
    a=p.parse_args()

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    try:
        launch(a)
    except KeyboardInterrupt:
        print("CLOSED_OWNED_NATIVE_SERVERS",flush=True)


if __name__=="__main__":
    main()
