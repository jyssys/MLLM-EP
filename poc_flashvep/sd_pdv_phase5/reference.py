"""Run pinned upstream reference probes apart from Native serving results."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import ipaddress
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic,sleep


def only_local_sockets():
    bind=socket.socket.bind

    def local(sock,address):
        if sock.family in (socket.AF_INET,socket.AF_INET6):
            host,*rest=address
            if host in ("","0.0.0.0","::","localhost"):
                host="127.0.0.1" if sock.family==socket.AF_INET else "::1"
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError("Reference servers may only bind to loopback.")
            address=(host,*rest)
        return bind(sock,address)

    socket.socket.bind=local


def write(path,value):
    with path.open("x") as out:
        json.dump(value,out,indent=2)


def star_child(a):
    only_local_sockets()
    if a.mode=="star-server":
        from draft_server import DraftServer

        server=DraftServer(a.port)
        server.initialize_model()
        server.start_server()
        (a.out/"draft.ready").touch(exist_ok=False)
        try:
            while True:
                sleep(.2)
        finally:
            server.stop_server()
    else:
        import torch
        from base_client import BaseModelClient

        client=BaseModelClient()
        client.connect_to_draft_server("127.0.0.1",a.port)
        try:
            client.initialize_model()
            (a.out/f"client{a.lane}.ready").touch(exist_ok=False)
            deadline=monotonic()+150
            while not (a.out/"generate.ready").exists():
                if monotonic()>=deadline:
                    raise TimeoutError("The other reference client did not initialize.")
                sleep(.04)
            prompt=("USER: Name three prime numbers and briefly explain your choices. ASSISTANT:"
                    if a.lane==0 else "USER: Explain why rainbows show different colors. ASSISTANT:")
            ids=client.model.tokenizer(prompt,return_tensors="pt").input_ids.to("cuda:0")
            start=monotonic()
            sequence,inference_wall,_=client.model.eagenerate(
                ids,temperature=0.,max_new_tokens=32,max_length=1024,client_tag=client.client_tag)
            torch.cuda.synchronize()
            count=sequence.shape[-1]-ids.shape[-1]
            receipt=dict(lane=a.lane,tag=client.client_tag,physical_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                         start=start,end=monotonic(),prompt_tokens=ids.shape[-1],
                         committed_tokens=count,upstream_time_s=inference_wall)
            write(a.out/f"client{a.lane}.json",receipt)
            if count<=0:
                raise RuntimeError("No generated reference tokens.")
        finally:
            client.disconnect()


def wait(con,deadline,predicate):
    while not predicate():
        statuses=[p.poll() for p in con]
        if any(s not in (None,0) for s in statuses):
            raise RuntimeError(f"Reference child failed: {statuses}.")
        if monotonic()>=deadline:
            raise TimeoutError("Reference probe exceeded its scoped timeout.")
        sleep(.15)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("mine","star","star-client","star-server","swift"))
    p.add_argument("--gpus",default="")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--legacy-python",type=Path)
    p.add_argument("--deps",type=Path)
    p.add_argument("--pool",type=Path)
    p.add_argument("--port",type=int,default=60750)
    p.add_argument("--lane",type=int)
    a=p.parse_args()
    if a.mode in ("star-client","star-server"):
        signal.signal(signal.SIGTERM,lambda *_:signal.raise_signal(signal.SIGINT))
        star_child(a)
        return
    devices=a.gpus.split(",")
    expected={"mine":2,"star":3,"swift":1}[a.mode]
    if len(devices)!=expected or len(set(devices))!=expected or not set(devices)<=set("01234567"):
        p.error("Use the registered GPU count for this official reference.")
    if not a.legacy_python or not a.upstream:
        p.error("Use an isolated upstream checkout and Python environment.")
    a.out.mkdir()
    inventory=[row.split(", ") for row in subprocess.check_output(
        ["nvidia-smi","--query-gpu=index,uuid,pci.bus_id","--format=csv,noheader"],text=True
    ).splitlines()]
    uuid={i:u for i,u,_ in inventory}
    pci_order={i:str(n) for n,(i,_,_) in enumerate(sorted(inventory,key=lambda row:row[2]))}
    # The old vLLM worker parses CUDA selectors as integers.
    visible=pci_order if a.mode=="mine" else uuid
    env=os.environ | dict(
        PYTHONPATH=os.pathsep.join(str(x) for x in (a.upstream,a.deps,Path.cwd()) if x),
        HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID")
    write(a.out/"reference_invocation.json",dict(
        mode=a.mode,physical_gpus=devices,uuids=[uuid[x] for x in devices],
        upstream=str(a.upstream),python=str(a.legacy_python),scope="REFERENCE_ONLY",
        cuda_selectors=[visible[i] for i in devices],
        tracked_patch_sha256=sha256(subprocess.check_output(
            ["git","diff","--binary","HEAD"],cwd=a.upstream)).hexdigest(),
        upstream_sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.upstream,text=True).strip()))
    owned=[]
    with ExitStack() as stack:
        def launch(tag,ids,command,repo=a.upstream,legacy_flags=None):
            log=stack.enter_context((a.out/f"{tag}.log").open("xb"))
            child=subprocess.Popen([str(a.legacy_python),"-B",*command],cwd=repo,
                env=env|{"CUDA_VISIBLE_DEVICES":",".join(visible[x] for x in ids)}|(legacy_flags or {}),
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            owned.append(child)
            return child

        signal.signal(signal.SIGTERM,lambda *_:signal.raise_signal(signal.SIGINT))
        try:
            if a.mode=="star":
                command=["-m",__package__+".reference",
                         "--out",str(a.out),"--port",str(a.port)]
                draft=launch("draft",[devices[0]],command+["--mode","star-server"])
                wait([draft],monotonic()+170,lambda:(a.out/"draft.ready").exists())
                for i,gpu in enumerate(devices[1:]):
                    launch(f"client{i}",[gpu],command+["--mode","star-client","--lane",str(i)])
                    # Allow the official registry to finish each handshake.
                    sleep(.20)
                clients=owned[1:]
                wait(owned,monotonic()+180,lambda:all(
                    (a.out/f"client{i}.ready").exists() for i in range(len(clients))))
                (a.out/"generate.ready").touch(exist_ok=False)
                wait(owned,monotonic()+130,lambda:all(child.poll()==0 for child in clients))
                records=[json.loads((a.out/f"client{i}.json").read_bytes()) for i in range(len(clients))]
                overlap=max(0,min(r["end"] for r in records)-max(r["start"] for r in records))
                write(a.out/"reference_result.json",dict(status="REFERENCE_TWO_CLIENTS",
                      completion=len(records),client_host_overlap_s=overlap,
                      limitation="One sequence per upstream Target. No open-loop SLO comparison.",
                      clients=records))
            elif a.mode=="mine":
                if not a.pool:
                    p.error("MineDraft requires a registered prompt manifest.")
                for arm in ("ar","sd","mine"):
                    cmd=["-m","poc_flashvep.sd_pdv_phase2.mine_online","--arm",arm,
                         "--pool",str(a.pool),"--out",str(a.out/arm),"--n","64","--qps","1.35",
                         "--warm","4","--timeout","240","--gpu-blocks","8192" if arm=="mine" else "4096"]
                    if arm!="mine":
                        cmd.extend(["--replicas","2"])
                    child=launch(arm,devices,cmd,legacy_flags=dict(
                        VLLM_USE_V1="0",VLLM_PLUGINS="minedraft" if arm=="mine" else "",
                        VLLM_WORKER_MULTIPROC_METHOD="spawn"))
                    wait([child],monotonic()+360,lambda:child.poll()==0)
            else:
                child=launch("swift_import",devices,["-c",
                    "import torch; print(torch.__version__, flush=True); "
                    "from tinychat.utils.load_quant import load_awq_model"])
                wait([child],monotonic()+80,lambda:child.poll()==0)
        finally:
            for child in reversed(owned):
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                        child.wait()


if __name__=="__main__":
    main()
