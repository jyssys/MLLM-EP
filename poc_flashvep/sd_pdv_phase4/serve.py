"""Run matched Native V2 online serving on an explicit physical GPU set."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch
from zlib import crc32

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_motivation_discovery.config import ALLOWED_K, DEFAULT_K, WORKLOADS
from ..sd_pdv_phase2 import serve as split
from ..sd_pdv_phase3 import serve as async_split


@dataclass(frozen=True)
class Layout:
    roles: tuple
    remote: tuple = ()
    pools: tuple = ()
    shared: tuple = ()
    # Entries are (Target ordinal, Draft ordinal). A colocated set of
    # independent proposers is not a single shared Draft model.


TWO_GPU = {"agg","pd","pv_d","pd_v","dynamic","fixed","pv_d2","pv_shared_ref"}
LAYOUTS = {
    "pv_shared_ref": Layout(("agg","draft"),shared=((0,),1)),
    "1p_2dv": Layout(("p","d","d")),
    "2p_1dv": Layout(("p","p","d")),
    "1p_3dv": Layout(("p","d","d","d")),
    "2p_2dv": Layout(("p","p","d","d")),
    "3p_1dv": Layout(("p","p","p","d")),
    "1p_1d_1v": Layout(("p","draft","d"),((2,1),)),
    "2p_1d_1v": Layout(("p","p","draft","d"),((3,2),)),
    "1p_1d_2v_replicas": Layout(("p","draft","d","d"),((2,1),(3,1))),
    "2pv_1d_replicas": Layout(("agg","agg","draft"),((0,2),(1,2))),
    "3pv_1d_replicas": Layout(("agg","agg","agg","draft"),((0,3),(1,3),(2,3))),
    "1pd_2v_replicas": Layout(("p","d","d"),((1,0),(2,0))),
    "1pd_3v_replicas": Layout(("p","d","d","d"),((1,0),(2,0),(3,0))),
    "2pd_2v": Layout(("p","p","d","d"),((2,0),(3,1))),
    "1pv_2d": Layout(("agg","draft","draft"),pools=((0,(1,2)),)),
    "1pv_3d": Layout(("agg","draft","draft","draft"),pools=((0,(1,2,3)),)),
    "2pv_1d": Layout(("agg","agg","draft"),shared=((0,1),2)),
    "3pv_1d": Layout(("agg","agg","agg","draft"),shared=((0,1,2),3)),
    "2pv_2d": Layout(("agg","agg","draft","draft"),remote=((0,2),(1,3))),
    "2pd_1v": Layout(("p","p","d"),pools=((2,(0,1)),)),
    "3pd_1v": Layout(("p","p","p","d"),pools=((3,(0,1,2)),)),
}


def worker(a, physical, gpu, role, port):
    single=SimpleNamespace(**a.__dict__)
    single.gpus=[gpu,gpu]
    if role=="agg":
        return split.servers(single,"agg",physical,port)[0]
    index=int(role=="d")
    return split.servers(single,"pd",physical,port-index)[index]


def isolate_draft_cache(worker_plan,gpu):
    cache=Path(worker_plan["env"]["VLLM_CACHE_ROOT"])/(
        f"remote-target{worker_plan['gpu']}-draft{gpu}")
    worker_plan["env"].update(VLLM_CACHE_ROOT=str(cache),
                              TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"),
                              TRITON_CACHE_DIR=str(cache/"triton"))


def remote(worker_plan, gpu, physical, *, feature, peer, transport):
    uuid=physical[gpu]
    if uuid == worker_plan["uuid"]:
        raise ValueError("A remote Draft requires a different physical device")
    isolate_draft_cache(worker_plan,gpu)
    worker_plan["env"].update(
        CUDA_VISIBLE_DEVICES=worker_plan["uuid"]+","+uuid,
        SD2_DRAFT_DEVICE="1",
        SD2_BLOCK_TRANSPORT="mirror",
        SD2_FEATURE_TRANSPORT=feature,
        SD2_PEER_TRANSPORT=peer,
    )
    worker_plan.update(draft_physical_gpu=int(gpu),draft_uuid=uuid,
                       draft_residency="private_native_proposer")
    cmd=worker_plan["cmd"]
    cls="poc_flashvep.sd_pdv_phase2."+("trace.PlacedWorker" if transport=="cupti"
                                      else "placement.Worker")
    if transport=="none" and os.environ.get("SD4_REMOTE_DRAFT_UNCOMPILED"):
        cls=__package__+".placed.Worker"
        worker_plan["remote_inductor"]="disabled; Native draft CUDA Graph remains enabled"
    if "--worker-cls" in cmd:
        cmd[cmd.index("--worker-cls")+1]=cls
    else:
        cmd.extend(["--worker-cls",cls])


@contextmanager
def serving_ports(a,requested):
    # The campaign uses disjoint sets of GPU leases but shares localhost.
    # Avoid Linux's ephemeral TCP range. Probe only our intended local ports.
    registry=a.out.parent.parent/"port_locks"
    registry.mkdir(exist_ok=True)
    first=crc32(str(a.out).encode())%250
    candidates=([requested] if 1024<=requested<=32720 else [])+[
        10000+40*((first+i)%250) for i in range(250)
    ]
    for port in candidates:
        offsets=(*range(len(a.gpus)),*range(20,20+len(a.gpus)),30)
        # Lock individual sockets. The block base alone does not protect an
        # overlapping HTTP/NIXL pair with a different alignment.
        with ExitStack() as leases:
            try:
                for offset in offsets:
                    lease=leases.enter_context((registry/f"{port+offset}.lock").open("a"))
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            probes=[]
            try:
                for off in offsets:
                    sock=socket.socket()
                    probes.append(sock)
                    sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                    sock.bind(("127.0.0.1",port+off))
            except OSError:
                continue
            finally:
                for sock in probes:
                    sock.close()
            if port!=requested:
                print(f"LOCAL_PORT actual={port} registered={requested}",flush=True)
            yield port
            return
    raise RuntimeError("No collision-free local serving ports are available")


def servers(a, layout, physical, port):
    if len(a.gpus)==2 and layout!="pv_shared_ref":
        plan=async_split.servers(a,layout,physical,port)
        for item in plan:
            if "draft_physical_gpu" in item:
                isolate_draft_cache(item,item["draft_physical_gpu"])
                if (a.profile=="none" and layout in {"pv_d","pd_v"} and
                        os.environ.get("SD4_REMOTE_DRAFT_UNCOMPILED")):
                    cmd=item["cmd"]
                    cmd[cmd.index("--worker-cls")+1]=__package__+".placed.Worker"
                    item["remote_inductor"]="disabled; Native draft CUDA Graph remains enabled"
        if a.profile=="nsys":
            for item in plan:
                cmd=item["cmd"]
                cmd[cmd.index("--worker-cls")+1]=__package__+".trace.DeferredNsightWorker"
        if a.profile=="cupti" and os.environ.get("SD4_DEFER_CUPTI_STOP"):
            if layout not in {"agg","pd","pv_d","pd_v"}:
                raise RuntimeError("The deferred observer only supports the frozen synchronous workers")
            for item in plan:
                cmd=item["cmd"]
                cls="PlacedWorker" if "draft_physical_gpu" in item else "Worker"
                cmd[cmd.index("--worker-cls")+1]=__package__+".trace."+cls
        return plan
    spec=LAYOUTS[layout] if layout!="agg" else Layout(("agg",)*len(a.gpus))
    plan={}
    for i,(gpu,role) in enumerate(zip(a.gpus,spec.roles,strict=True)):
        if role!="draft":
            plan[i]=worker(a,physical,gpu,role,port+i)
    for i,j in spec.remote:
        remote(plan[i],a.gpus[j],physical,feature=a.feature_transport,
               peer=a.peer_transport,transport=a.profile)
    for i,indices in spec.pools:
        gpus=[a.gpus[j] for j in indices]
        remote(plan[i],gpus[0],physical,feature=a.feature_transport,
               peer=a.peer_transport,transport=a.profile)
        p=plan[i]
        p["draft_residency"]="request_affinity_native_pool"
        p["draft_physical_gpus"]=list(map(int,gpus))
        p["draft_uuids"]=[physical[g] for g in gpus]
        p["env"]["CUDA_VISIBLE_DEVICES"]=",".join([p["uuid"],*p["draft_uuids"]])
        p["env"]["SD4_DRAFT_LOCAL"]=",".join(str(j) for j in range(1,len(gpus)+1))
        if spec.roles[i]=="d":
            p["env"]["SD4_PD_ORIGINS"]=",".join(
                plan[j]["env"]["VLLM_NIXL_SIDE_CHANNEL_PORT"] for j in indices)
            p["draft_residency"]="nixl_origin_affinity_mirrored_draft_cache"
        cmd=p["cmd"]
        cmd[cmd.index("--worker-cls")+1]=__package__+".multi_draft.Worker"
        cmd.extend(["--no-async-scheduling","--scheduler-cls",
                    __package__+".multi_draft.Scheduler"])
    if spec.shared:
        targets, j = spec.shared
        for lane,i in enumerate(targets):
            p=plan[i]
            p.update(draft_physical_gpu=int(a.gpus[j]),draft_uuid=physical[a.gpus[j]],
                     draft_residency="one_shared_actor",draft_actor_pid=a.actor_pid,
                     draft_actor_lane=lane,draft_transport=a.shared_transport)
            p["env"].update(SD4_SHARED_LANE=str(lane), SD4_SHARED_SOCKET=a.actor_socket,
                            SD4_SHARED_TRANSPORT=a.shared_transport,
                            SD4_SHARED_CONTROL=a.shared_control)
            cls=__package__+(".actor_trace.Worker" if a.profile=="cupti" else
                             ".shared_draft.Worker")
            if "--worker-cls" in p["cmd"]:
                p["cmd"][p["cmd"].index("--worker-cls")+1]=cls
                p["env"]["SD4_DEFER_CUPTI_STOP"]="1"
            else:
                p["cmd"].extend(["--worker-cls",cls])
            p["cmd"].extend(["--async-scheduling","--scheduler-cls",
                             __package__+".shared_draft.GreedyScheduler"])
    used={x["gpu"] for x in plan.values()}|{x["draft_physical_gpu"]
                                           for x in plan.values() if "draft_physical_gpu" in x}
    used.update(g for x in plan.values() for g in x.get("draft_physical_gpus",()))
    if used!=set(map(int,a.gpus)):
        raise ValueError("Every reserved GPU must execute a registered role.")
    return list(plan.values())


@contextmanager
def shared_actor(a, layout, port):
    topology = LAYOUTS.get(layout)
    if topology is None or not topology.shared:
        yield
        return
    targets, j=topology.shared
    physical=native.available(a.gpus)
    # Both the listener and workers inherit this private, short-lived credential.
    # It is deliberately excluded from plan.json and the command line.
    name="SD4_SHARED_KEY"
    previous=os.environ.get(name)
    os.environ[name]=secrets.token_hex()
    root=a.out
    env=worker(a,physical,a.gpus[j],"agg",port)["env"]
    if a.shared_transport in ("ipc","mapped","mapped_host"):
        env["CUDA_VISIBLE_DEVICES"]=",".join(physical[a.gpus[i]] for i in (j,*targets))
    if a.profile=="cupti":
        env.update(SD4_ACTOR_CUPTI=str(a.activity_lib),
                   SD4_ACTOR_TRACE_OUT=str(a.out/layout/f"gpu{a.gpus[j]}"))
        if not os.environ.get("SD4_ACTOR_FULL_CALLBACKS"):
            env.update(SD2_CUPTI_KERNEL_ONLY="1",SD2_CUPTI_DRIVER_ONLY="1")
    with tempfile.TemporaryDirectory(prefix="sd4-") as runtime, (
            root/f"{layout}.shared_draft.log").open("xb") as log:
        a.actor_socket=runtime+"/worker.sock"
        cmd=[sys.executable,"-B","-m",__package__+".shared_draft",
             "--socket",a.actor_socket,"--rendezvous",f"tcp://127.0.0.1:{port+30}",
             "--method",a.method,"--k",str(a.k),"--context",str(a.context),
             "--batch",str(a.batch),"--seqs",str(a.seqs),"--lanes",str(len(targets)),
             "--merge-us",str(a.shared_merge_us),"--draft-graph",a.shared_draft_graph]
        proc=subprocess.Popen(cmd,env=os.environ|env,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=True)
        a.actor_pid=proc.pid
        native.save(root/f"{layout}.shared_actor.json",dict(cmd=cmd,physical_gpu=int(a.gpus[j]),
                                                  uuid=physical[a.gpus[j]],pid=proc.pid,
                                                  graph=a.shared_draft_graph,transport=a.shared_transport,
                                                  visible_devices=env["CUDA_VISIBLE_DEVICES"]))
        try:
            stop_time=monotonic()+a.startup
            while not Path(a.actor_socket).exists():
                if proc.poll() is not None:
                    raise RuntimeError(f"Shared Draft exited with status {proc.returncode}")
                if monotonic()>=stop_time:
                    raise TimeoutError("Shared Draft did not start before the lease guard")
                sleep(.1)
            check_available=native.available
            def owned_available(ids):
                if proc.poll() is not None or set(ids)!=set(a.gpus):
                    raise RuntimeError("The shared Draft lease is no longer valid")
                return check_available([g for g in ids if g!=a.gpus[j]]) | {
                    a.gpus[j]:physical[a.gpus[j]]}
            with patch.object(native,"available",owned_available):
                yield
            # Read exact final counts instead of rounding down to a log checkpoint.
            from multiprocessing.connection import Client
            try:
                with Client(a.actor_socket,authkey=bytes.fromhex(os.environ[name])) as conn:
                    conn.send(("stats",))
                    if not conn.poll(5):
                        raise TimeoutError("Draft telemetry did not respond")
                    kind,stats=conn.recv()
                    if kind!="stats":
                        raise ValueError("Invalid Draft telemetry reply")
                native.save(root/f"{layout}.shared_draft_metrics.json",stats)
            except (OSError,EOFError,ValueError) as exc:
                print(f"DRAFT_TELEMETRY_UNAVAILABLE {layout}: {exc}",flush=True)
        finally:
            native.stop([proc])
            if previous is None:
                os.environ.pop(name,None)
            else:
                os.environ[name]=previous


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",required=True)
    p.add_argument("--method",choices=("ar","eagle3","dflash"),required=True)
    p.add_argument("--k",type=int)
    p.add_argument("--layouts",required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pools",type=Path,required=True)
    p.add_argument("--split",default="screen")
    p.add_argument("--workloads",required=True)
    p.add_argument("--arrival",choices=("poisson","constant"),default="poisson")
    p.add_argument("--cache",type=Path,default=Path(sys.prefix)/"vllm-cache")
    p.add_argument("--graph",default="FULL_AND_PIECEWISE")
    p.add_argument("--attention")
    p.add_argument("--profile",choices=("none","cupti","nsys"),default="none")
    p.add_argument("--activity-lib",type=Path)
    p.add_argument("--transport",choices=("snapshot","ring"),default="ring")
    p.add_argument("--peer-transport",choices=("individual","packed"),default="packed")
    p.add_argument("--feature-transport",choices=("required","full_payload"),default="required")
    p.add_argument("--shared-transport",choices=("cpu","ipc","mapped","mapped_host"),default="cpu")
    p.add_argument("--shared-control",choices=("fields","packed"),default="fields")
    p.add_argument("--shared-draft-graph",choices=("NONE","FULL_DECODE_ONLY"),default="NONE")
    for key,num in dict(n=64,warm=16,offset=0,cap=0,seed=410127,timeout=240,total_kv=0,
                         startup=420,context=18432,kv=24,batch=8192,seqs=32,
                         shared_merge_us=150).items():
        p.add_argument("--"+key.replace("_","-"),type=int,default=num)
    for key in ("batch-invariant","monitor-memory","apc","cpu-async","cancel-probe","correctness-only"):
        p.add_argument("--"+key,action="store_true")
    a=p.parse_args()
    a.gpus=a.gpus.split(",")
    a.layouts=a.layouts.split(",")
    a.k=a.k if a.k is not None else DEFAULT_K[a.method]
    a.workloads=[(name,float(qps) if sep else WORKLOADS[name][2])
                 for name,sep,qps in (x.partition(":") for x in a.workloads.split(","))]
    a.collector,a.round_trace,a.block_transport="callbacks",False,"mirror"
    a.runner,a.producer_spec,a.detailed_spec="v2",True,a.method!="ar"
    a.draft_graph,a.synchronous_control,a.pending=None,False,0
    n=len(a.gpus)
    if n<2 or n>8 or len(set(a.gpus))!=n or not set(a.gpus)<=set("01234567"):
        p.error("Use distinct approved physical GPUs.")
    if a.k not in ALLOWED_K[a.method] or (a.method=="eagle3" and a.k not in (3,5,7)):
        p.error("Use a registered speculation length.")
    if n==2:
        if not set(a.layouts)<=TWO_GPU:
            p.error("Invalid two-GPU layout.")
        placed=bool(set(a.layouts)-{"agg","pd"})
    else:
        if any(x!="agg" and (x not in LAYOUTS or len(LAYOUTS[x].roles)!=n) for x in a.layouts):
            p.error("Layout role count must match the physical GPU budget.")
        placed=any(x!="agg" and (LAYOUTS[x].remote or LAYOUTS[x].pools or
                                  LAYOUTS[x].shared) for x in a.layouts)
        if a.profile!="none" and any(x!="agg" and LAYOUTS[x].pools for x in a.layouts):
            p.error("Multiple private Drafts do not use the actor collector.")
        if not 0<=a.shared_merge_us<=1000:
            p.error("The optional shared Draft batching window must be 0–1000 microseconds.")
    if placed and (a.apc or a.method=="ar"):
        p.error("Split Native Draft tests require a speculative model and APC off.")
    if os.environ.get("SD4_DIAGNOSTIC_LANE") is not None and not (
            a.correctness_only and a.batch_invariant and a.layouts==["1pv_2d"]):
        p.error("Single-lane routing is only a batch-invariant 1PV/2D correctness diagnostic.")
    if a.total_kv:
        if n!=2 or not set(a.layouts)<={"agg","pd","pv_d","pd_v"} or a.total_kv not in (32,40,48):
            p.error("Equal requested cache budgets are registered for the four two-GPU paths only.")
    if a.profile=="cupti" and (not a.activity_lib or len(a.workloads)!=1):
        p.error("CUPTI requires the pinned collector and one workload.")
    if a.profile=="nsys" and (n!=2 or not set(a.layouts)<={"agg","pd"} or len(a.workloads)!=1):
        p.error("Nsight recovery uses the paired native collector with one two-GPU workload.")
    if a.shared_transport=="mapped_host" and a.shared_control!="packed":
        p.error("Mapped host staging requires the synchronous packed control copy.")
    if a.correctness_only and (a.profile!="none" or not a.batch_invariant):
        p.error("Use the separate batch-invariant Native correctness contract.")
    if os.environ.get("SD4_POOL_EAGLE_NO_DRAFT_GRAPH") and not a.correctness_only:
        p.error("The EAGLE Draft Graph control runs only as an explicit correctness check.")
    if a.cancel_probe and (a.profile!="none" or not a.cap or not 2<=a.n<=16):
        p.error("Use a short, capped cohort to check cancellation.")
    for name,_ in a.workloads:
        source=a.pools/f"{name}.{a.split}.json"
        if len(json.loads(source.read_text())["rows"])<a.n+a.warm+a.offset:
            p.error(f"The manifest is shorter than the registered cohort: {source}")
    return a


def main():
    a=parse()
    a.out.mkdir(parents=True)
    # Capture the current source, not only the hash of a changing worktree.
    source_dir=a.out/"source"
    source_dir.mkdir()
    source_sha={}
    for file in sorted(Path(__file__).parent.glob("*.py")):
        copy=source_dir/file.name
        with copy.open("xb") as target:
            target.write(file.read_bytes())
        source_sha[file.name]=native.sha(copy)
    native.servers=servers
    native.cohort=split.cohort if a.profile!="none" else split.split_cohort
    if a.cancel_probe:
        from ..sd_pdv_phase2.cancel import cohort
        native.cohort=cohort
    if a.correctness_only:
        run_cohort=native.cohort

        async def exact(*args,**kwargs):
            data=await run_cohort(*args,**kwargs)
            if data.get("summary"):
                data.update(status="CORRECTNESS_ONLY",correctness_only=True)
            return data

        native.cohort=exact
    signal.signal(signal.SIGTERM,lambda *_:signal.raise_signal(signal.SIGINT))
    native.save(a.out/"invocation.json",dict(
        argv=sys.argv,gpus=a.gpus,
        requested_total_kv_gib=a.total_kv or None,
        manifest_sha256={n:native.sha(a.pools/f"{n}.{a.split}.json") for n,_ in a.workloads},
        source_sha256=source_sha))
    errors=[]
    for i,layout in enumerate(a.layouts):
        requested=a.port+40*i
        if a.total_kv:
            a.kv=a.total_kv if layout=="pv_d" else a.total_kv//2
        try:
            with serving_ports(a,requested) as port:
                with shared_actor(a,layout,port):
                    split.run_with_memory(a,layout,port)
            folder=a.out/layout
            attempts=sorted(folder.glob("0*_*.json"))
            expected=len(a.workloads)*(3 if a.profile!="none" else 1)
            incomplete=[f.name for f in attempts if not json.loads(f.read_text()).get("summary")]
            if len(attempts)!=expected or incomplete:
                errors.append(dict(layout=layout,type="IncompleteCohort",
                                   expected=expected,receipts=len(attempts),no_summary=incomplete))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            errors.append(dict(layout=layout,type=type(exc).__name__,reason=str(exc)))
    if errors:
        native.save(a.out/"arm_failures.json",errors)
        sys.exit(1)


if __name__=="__main__":
    main()
