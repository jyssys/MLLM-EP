"""Start native vLLM model servers for a placement with explicit TP groups."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep, time

from ..pd_prefill_acceleration_composability.dense import available, check_ports, close, query_gpu
from ..pd_tts_salience_workload_reduction.serve import online, sha, write
from ..pd_verification_disaggregation.launch import make_plan
from ..pdv_feedback_aware_placement.launch import verifier_command


def grouped_lanes(gpus, layout, gen_tp, v_tp):
    single=make_plan(gpus,layout)
    out=[]
    for role in ("agg","p","d","v"):
        devices=[g for g,r in single if r==role]
        tp=v_tp if role=="v" else gen_tp
        if len(devices)%tp:
            raise ValueError(f"The {role} pool cannot be divided into TP{tp} groups.")
        out.extend((role,devices[i:i+tp]) for i in range(0,len(devices),tp))
    return out


def command(a, role, physical, port):
    cmd=verifier_command(a,port,physical[0],role)
    tp_flag="--tensor-parallel-size"
    if tp_flag in cmd:
        cmd[cmd.index(tp_flag)+1]=str(len(physical))
    else:
        cmd+=[tp_flag,str(len(physical))]
    if role=="v" and a.v_utilization is not None:
        cmd[cmd.index("--gpu-memory-utilization")+1]=str(a.v_utilization)
    return cmd


def serve(a, gpus, layout, groups):
    mapping=dict(zip(gpus,available(gpus),strict=True))
    ports=list(range(a.port,a.port+len(groups)))
    check_ports(ports+[x+100 for x in ports])
    a.out.mkdir(parents=True,exist_ok=False)
    workers=[]
    lanes=[]
    details=dict(layout=layout,requested_gpus=gpus,controller=os.getpid(),started_epoch=time(),
                 vllm_env=str(Path(sys.executable).parent.parent),
                 versions={p:version(p) for p in ("vllm","torch","transformers","nixl","xgrammar")},
                 controller_sha256=sha(__file__),
                 source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 gen_snapshot=a.model.name,prm_snapshot=a.prm.name,gen_kv_gib=a.gen_kv,v_kv_gib=a.v_kv,
                 gen_tp=a.gen_tp,v_tp=a.v_tp,cpu_load=os.getloadavg())

    def wait_ready():
        deadline=monotonic()+a.timeout
        while monotonic()<deadline:
            if any(p.poll() is not None for p in workers):
                raise RuntimeError(f"Native worker failed at startup: {[p.poll() for p in workers]}.")
            if all(online(lane["url"]) for lane in lanes):
                return
            sleep(.5)
        raise TimeoutError("Native workers did not initialize.")

    try:
        for stage in ({"agg","p","d"},{"v"}):
            for (role,physical),port in zip(groups,ports,strict=True):
                if role not in stage:
                    continue
                uuids=[mapping[g] for g in physical]
                cmd=command(a,role,physical,port)
                env=dict(CUDA_VISIBLE_DEVICES=",".join(uuids),VLLM_WORKER_MULTIPROC_METHOD="spawn",
                         VLLM_NIXL_SIDE_CHANNEL_PORT=str(port+100),VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
                         VLLM_KV_CACHE_LAYOUT="HND",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                         VLLM_NO_USAGE_STATS="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2",
                         PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH',os.defpath)}")
                with (a.out/(f"gpu{physical[0]}_{role}.log")).open("xb") as f:
                    p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,
                                       env={**os.environ,**env})
                workers.append(p)
                lanes.append(dict(index=len(lanes),role=role,gpu=physical,uuids=uuids,tp=len(physical),pid=p.pid,
                                  url=f"http://127.0.0.1:{port}",cmd=cmd,env=env))
            wait_ready()
        processes=[dict(uuid=u,pid=int(p),used_mib=int(m),session=os.getsid(int(p)))
                   for u,p,m in query_gpu("compute-apps","gpu_uuid,pid,used_memory") if u in mapping.values()]
        expected={(u,l["pid"]) for l in lanes for u in l["uuids"]}
        if expected!={(x["uuid"],x["session"]) for x in processes}:
            raise RuntimeError("Native rank GPU ownership does not match the placement.")
        write(a.out/"ready.json",dict(details,lanes=lanes,active_gpu_processes=processes))
        print("READY",[(x["role"],x["gpu"],x["tp"]) for x in lanes],flush=True)
        while all(p.poll() is None for p in workers):
            sleep(.5)
        raise RuntimeError(f"Native worker exited: {[p.poll() for p in workers]}.")
    finally:
        close(workers)
        write(a.out/"closed.json",dict(details,lanes=lanes,ended_epoch=time(),
                                     exit_codes=[p.poll() for p in workers]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("gpus","layout"):
        p.add_argument("--"+name,required=True)
    for name in ("model","prm","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--verifier",choices=("llama","prm","think"),default="llama")
    p.add_argument("--v-utilization",type=float)
    for name, default in dict(gen_tp=1,v_tp=1,context=16384,gen_batch=4096,gen_seqs=48,gen_kv=12,
                              v_context=4096,v_batch=4096,v_seqs=24,v_kv=4,block=128,step_tag=151651,
                              timeout=380,decode_seqs=0).items():
        p.add_argument("--"+name.replace("_","-"),type=int,default=default)
    for flag in ("v-apc","v-enforce-eager","gen-eager","no-gen-apc","trust-config","compact-grammar",
                 "jit-monitor-verbose"):
        p.add_argument("--"+flag,action="store_true")
    p.set_defaults(v_scheduling_policy="fcfs")
    a=p.parse_args()
    gpus=list(map(int,a.gpus.split(",")))
    layout=a.layout.split(",")
    if a.gen_tp not in (1,2,4) or a.v_tp not in (1,2,4):
        p.error("Use TP1, TP2, or TP4.")
    if a.v_utilization is not None and not 0<a.v_utilization<=1:
        p.error("V memory reservation fraction must be in (0, 1].")
    groups=grouped_lanes(gpus,layout,a.gen_tp,a.v_tp)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    try:
        serve(a,gpus,layout,groups)
    except KeyboardInterrupt:
        print("CLOSED_OWNED_NATIVE_SERVERS",flush=True)


if __name__=="__main__":
    main()
