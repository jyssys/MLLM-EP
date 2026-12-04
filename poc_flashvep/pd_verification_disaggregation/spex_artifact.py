"""Run the upstream closed-loop SPEX driver on its public reward fork."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from time import monotonic,sleep,time
from urllib.request import Request,urlopen

from ..pd_prefill_acceleration_composability.dense import available,check_ports,close,query_gpu
from ..pd_tts_salience_workload_reduction.serve import online,sha,write

DRIVER="6333f10f1ef9b637bd7e5accb7dcc6447a334ee4"
REWARD_FORK="9e9974d49e64739b5210b1195aa64305ec8687d1"


def check_tree(root,expected):
    sha_=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if sha_!=expected:
        raise ValueError("Unexpected SPEX source revision: "+sha_)


def validate_snapshot(root):
    index=root/"model.safetensors.index.json"
    if index.is_file():
        files=set(json.loads(index.read_text())["weight_map"].values())
    else:
        files={x.name for x in root.glob("*.safetensors")}
    if not files or any(not (root/name).is_file() for name in files):
        raise ValueError(f"Checkpoint is not completely downloaded: {root}")


def main():
    p=ArgumentParser(description=__doc__)
    for key in ("source","fork","python","generator","reward","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--gpus",type=int,nargs=2,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--reward-memory",type=float,default=.85)
    p.add_argument("--count",type=int,default=16)
    p.add_argument("--open-loop",action="store_true")
    a=p.parse_args()
    check_tree(a.source,DRIVER)
    check_tree(a.fork,REWARD_FORK)
    validate_snapshot(a.generator)
    validate_snapshot(a.reward)
    cuda=available(a.gpus)
    extra=[list(range(a.port+40+8*i,a.port+45+8*i)) for i in range(2)]
    check_ports([a.port,a.port+1,*extra[0],*extra[1]])
    a.out.mkdir(parents=True,exist_ok=False)
    subprocesses=[]
    base={**os.environ,"PYTHONPATH":str(a.fork/"python"),"HF_HUB_OFFLINE":"1",
          "TRANSFORMERS_OFFLINE":"1","CUDA_DEVICE_ORDER":"PCI_BUS_ID","OMP_NUM_THREADS":"2"}
    servers=[]
    try:
        for i,(role,model) in enumerate((("policy",a.generator),("reward",a.reward))):
            port=a.port+i
            cmd=[str(a.python),"-B","-m","sglang.launch_server","--model-path",str(model),
                  "--host","127.0.0.1","--port",str(port),"--tp-size","1",
                  "--context-length","4096","--mem-fraction-static",str(.80 if i==0 else a.reward_memory),
                  "--additional-ports",*map(str,extra[i])]
            port_env={**base,"CUDA_VISIBLE_DEVICES":str(a.gpus[i])}
            with (a.out/f"{role}.log").open("xb") as logfile:
                server=subprocess.Popen(cmd,env=port_env,stdout=logfile,stderr=subprocess.STDOUT,
                                        start_new_session=True)
            subprocesses.append(server)
            servers.append(dict(command=cmd,gpu=a.gpus[i],uuid=cuda[i],
                                role=role,session=server.pid,url=f"http://127.0.0.1:{port}"))
        write(a.out/"launch.json",dict(servers=servers,driver=DRIVER,fork=REWARD_FORK,started=time()))
        until=monotonic()+330
        while not all(online(s["url"]) for s in servers):
            if any(x.poll() is not None for x in subprocesses) or monotonic()>until:
                raise RuntimeError("The public SPEX fork failed to initialize.")
            sleep(.5)
        observed={uuid:os.getsid(int(pid)) for uuid,pid in query_gpu("compute-apps","gpu_uuid,pid")
                  if uuid in cuda}
        if observed!={s["uuid"]:s["session"] for s in servers}:
            raise RuntimeError("The SPEX server does not own the assigned GPU.")
        test=dict(text="What is 2+3? Step 1: 2+3=5. ки",
                  sampling_params=dict(max_new_tokens=0,forward_only=True,temperature=0.,
                                       logits_require_id=8094))
        with urlopen(Request(servers[1]["url"]+"/generate",data=json.dumps(test).encode(),
                     headers={"Content-Type":"application/json"}),timeout=80) as result:
            body=json.load(result)
        scores=body.get("scores") or body.get("meta_info",{}).get("scores")
        write(a.out/"reward_smoke.json",dict(request=test,reply=body,has_scores=bool(scores)))
        if not scores:
            raise RuntimeError("The public fork did not return step scores to the reward smoke test.")
        for tag,flags in (("sync",[]),("spec",["--speculative"])):
            out=a.out/tag
            out.mkdir()
            driver=[str(a.python),"-B",str(a.source/"bfs_async.py"),
                    "--input_path",str(a.source/"math500.jsonl"),"--output_path",str(out),
                    "--parameter_path",str(a.source/"hype-parameters/bfs.yaml"),
                    "--policy_host",servers[0]["url"],"--reward_host",servers[1]["url"],
                    "--width","4","--num_threads","4","--max_questions",str(a.count),
                    "--weight_func","min","--evaluation","majority","--trace_dir",str(out/"trace"),
                    *flags]
            if a.open_loop:
                driver=[str(a.python),"-B",str(Path(__file__).with_name("spex_open_loop.py")),
                        "--source",str(a.source),"--out",str(out),"--policy",servers[0]["url"],
                        "--reward",servers[1]["url"],"--count",str(a.count),*flags]
            with (out/"driver.log").open("xb") as log:
                res=subprocess.run(driver,env={**base,"TOTAL_PARALLEL_BUDGET":"24"},stdout=log,
                                   stderr=subprocess.STDOUT,timeout=900)
            write(out/"receipt.json",dict(command=driver,driver_sha256=sha(a.source/"bfs_async.py"),
                                         exit_code=res.returncode,
                                         scope="UPSTREAM_SPEX_OPEN_LOOP_COROUTINE_NONSTREAMING"
                                         if a.open_loop else "OFFICIAL_DRIVER_CLOSED_LOOP"))
    except Exception as exc:
        write(a.out/"failure.json",dict(error=str(exc),scope="FAILED_EXECUTION"))
        raise
    finally:
        close(subprocesses)


if __name__=="__main__":
    main()
