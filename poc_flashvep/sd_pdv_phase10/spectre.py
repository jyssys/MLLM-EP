"""Measure both services of the pinned SPECTRE reference on loopback."""

import argparse
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import signal
import subprocess
from time import monotonic,time
from urllib.request import urlopen

import httpx

from ..sd_pdv_motivation_discovery.config import DRAFTS,TARGET_REPO,snapshot
from ..sd_pdv_phase5.reference import wait
from ..sd_pdv_phase7.common import digest,read,write
from .external import cleanup,physical,quantile,stop


def healthy(port):
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=2.5) as r:
            return r.status==200
    except OSError:
        return False


def queue(n,qps,seed):
    rng=random.Random(seed)
    now=0.
    result=[]
    for _ in range(n):
        result.append(now)
        now+=rng.expovariate(qps)
    return result


async def serve(a,bank):
    async with httpx.AsyncClient(trust_env=False,timeout=200.) as client:
        async def sample(row,port,at,i,tag):
            await asyncio.sleep(max(0.,at-monotonic()))
            sent=monotonic()
            ids=[]
            times=[]
            finish=None
            failure=None
            spec_ct=0
            accepted=0
            cap=min(a.cap,row["output_tokens"])
            params={"temperature":0,"max_new_tokens":cap,"ignore_eos":not row.get("natural",False)}
            try:
                async with client.stream("POST",f"http://127.0.0.1:{port}/generate",
                        json={"input_ids":row["prompt"],"sampling_params":params,"stream":True}) as out:
                    out.raise_for_status()
                    async for line in out.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        body=line.removeprefix("data:").strip()
                        if body=="[DONE]":
                            break
                        event=json.loads(body)
                        meta=event.get("meta_info",{})
                        new=event.get("output_ids",[])
                        if new:
                            if new[:len(ids)]!=ids:
                                raise ValueError("The stream changed the already emitted token prefix.")
                            times.extend([monotonic()]*(len(new)-len(ids)))
                            ids=new
                        finish=meta.get("finish_reason") or finish
                        spec_ct=max(spec_ct,meta.get("spec_verify_ct",0) or 0)
                        accepted=max(accepted,meta.get("spec_accept_token_num",0) or 0)
                reason=finish.get("type") if isinstance(finish,dict) else finish
                if not ids or reason not in ("stop","length") or (params["ignore_eos"] and len(ids)!=cap):
                    raise ValueError("Missing normal completion or the requested output cap.")
            except (ValueError,httpx.HTTPError) as exc:
                failure=f"{type(exc).__name__}: {exc}"
            return dict(id=f"{tag}-{i}",source=row["id"],service=tag,scheduled=at,sent=sent,
                        done=monotonic(),output_ids=ids,token_times=times,finish_reason=finish,
                        speculative_verify_steps=spec_ct,expected_output_tokens=cap,
                        speculative_accepted_tokens=accepted,
                        status="OK" if failure is None else "FAILED",error=failure)

        main=queue(a.n,a.qps,a.seed)
        secondary=[t for t in queue(a.n*2,a.secondary_qps,a.seed+189) if t<=main[-1]]
        if len(bank)<4+max(len(main),len(secondary)):
            raise ValueError("The registered prompt bank is too short.")
        warm=await asyncio.gather(sample(bank[0],a.port,monotonic()+.2,0,"warm_main"),
                                  sample(bank[1],a.port+1,monotonic()+.2,0,"warm_secondary"))
        if any(r["status"]!="OK" for r in warm):
            return dict(status="BLOCKED_WARMUP",warm=warm,rows=[],arrival_window_s=main[-1])
        zero=monotonic()+.3
        rows=await asyncio.gather(*(sample(bank[4+i],a.port,zero+t,i,"main") for i,t in enumerate(main)),
                                  *(sample(bank[4+i],a.port+1,zero+t,i,"secondary") for i,t in enumerate(secondary)))
        return dict(status="REFERENCE_ONLINE",zero=zero,warm=warm,rows=rows,arrival_window_s=main[-1])


def summary(rows,zero):
    if not rows:
        return {"offered":0,"completed":0}
    complete=[r for r in rows if r["status"]=="OK"]
    duration=max(r["done"] for r in rows)-zero
    m=[(r["token_times"][0]-r["scheduled"])*1000 for r in complete]
    n=[(r["done"]-r["scheduled"])*1000 for r in complete]
    gaps=[[(b-a)*1000 for a,b in zip(r["token_times"],r["token_times"][1:]) if b>a] for r in complete]
    tails=[quantile(g,.95) if g else None for g in gaps]
    tp=[(r["done"]-r["token_times"][0])*1000/(len(r["token_times"])-1)
        if len(r["token_times"])>1 else None for r in complete]
    passes=[i for i,r in enumerate(complete) if (m[i]<=5000 and tp[i] is not None and tp[i]<=33
            and tails[i] is not None and tails[i]<=150 and n[i]<=5000+33*r["expected_output_tokens"])]
    return dict(offered=len(rows),completed=len(complete),service_window_s=duration,
                committed_tok_s=sum(len(r["output_ids"]) for r in complete)/duration,
                ttft_p95_ms=quantile(m,.95) if m else None,
                tpot_p95_ms=quantile([x for x in tp if x is not None],.95) if any(x is not None for x in tp) else None,
                e2e_p95_ms=quantile(n,.95) if n else None,
                slo_count=len(passes),slo_goodput=len(passes)/duration,
                verify_steps=sum(r["speculative_verify_steps"] for r in complete),
                accepted_speculative_tokens=sum(r["speculative_accepted_tokens"] for r in complete))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","pool","python","libdir","upstream"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--port",type=int,default=29100)
    p.add_argument("--n",type=int,default=96)
    p.add_argument("--qps",type=float,default=2.)
    p.add_argument("--secondary-qps",type=float,default=1.)
    p.add_argument("--cap",type=int,default=128)
    p.add_argument("--seed",type=int,default=930618)
    p.add_argument("--role",choices=("spectre","ar"),required=True)
    p.add_argument("--eager",action="store_true")
    a=p.parse_args()
    gpus=a.gpus.split(",")
    uuids,_=physical()
    if len(gpus) not in (2,3,5) or len(set(gpus))!=len(gpus) or not set(gpus)<=uuids.keys():
        p.error("Use a supported Target TP group and one remote Draft GPU.")
    a.out.mkdir()
    epoch=time()
    signal.signal(signal.SIGTERM,stop)
    children=[]
    invocations=[]
    env=os.environ|{"HF_HUB_OFFLINE":"1","OMP_NUM_THREADS":"2","PYTHONUNBUFFERED":"1",
                    "PATH":str(a.python.parent)+":"+os.environ["PATH"],
                    "CUDA_HOME":"/usr/local/cuda-12.8",
                    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION":"0",
                    "LD_LIBRARY_PATH":str(a.libdir)+":"+os.environ.get("LD_LIBRARY_PATH","")}
    with ExitStack() as st:
        def launch(role,g,model,tp,port):
            cmd=[str(a.python),"-B","-m","sglang.launch_server","--model-path",str(model),
                 "--host","127.0.0.1","--port",str(port),"--tp",str(tp),"--dtype","bfloat16",
                 "--mem-fraction-static",".68","--context-length","8192",
                 "--disable-radix-cache","--log-level","info","--enable-metrics"]
            if a.eager:
                cmd+=["--disable-cuda-graph"]
            if a.role=="spectre":
                cmd+=["--spectre-role",role,"--spectre-zmq-addr","127.0.0.1",
                      "--spectre-zmq-port",str(a.port+2)]
                if role=="draft":
                    cmd+=["--spectre-draft-priority","--spectre-max-draft-priority-steps","6"]
                else:
                    cmd+=["--disable-overlap-schedule","--speculative-algorithm","SPECTRE","--speculative-num-steps","5",
                          "--speculative-eagle-topk","1","--speculative-num-draft-tokens","6"]
            fp=st.enter_context((a.out/f"{role}.log").open("xb"))
            child=subprocess.Popen(cmd,env=env|{"CUDA_VISIBLE_DEVICES":",".join(uuids[x] for x in g)},
                cwd=a.upstream,stdin=subprocess.DEVNULL,stdout=fp,stderr=subprocess.STDOUT,
                start_new_session=True)
            children.append(child)
            invocations.append(dict(args=cmd,physical_gpus=g,pid=child.pid))
        try:
            launch("draft",gpus[-1:],snapshot(DRAFTS["draft_model"]),1,a.port+1)
            launch("target",gpus[:-1],snapshot(TARGET_REPO),len(gpus)-1,a.port)
            wait(children,monotonic()+360,lambda:healthy(a.port) and healthy(a.port+1))
            result=asyncio.run(serve(a,read(a.pool)["rows"]))
            reports={name:summary([r for r in result["rows"] if r["service"]==name],result.get("zero"))
                     for name in ("main","secondary")}
            write(a.out/"reference_result.json",result|dict(services=reports,role=a.role,gpus=gpus,
                settings={"target":TARGET_REPO,"draft":DRAFTS["draft_model"],
                          "seed":a.seed,"cap":a.cap,"main_qps":a.qps,"secondary_qps":a.secondary_qps,
                          "main_requests":a.n,"graph_enabled":not a.eager,
                          "target_overlap_scheduler":a.role!="spectre",
                          "scope":"REFERENCE_ONLY, separate runtime and SD algorithm"}))
            print(reports,flush=True)
        finally:
            cleanup(children)
            write(a.out/"invocations.json",dict(epoch=epoch,gpus=gpus,commands=invocations,
                source_sha256=digest(Path(__file__)),bank_sha256=digest(a.pool)))


if __name__=="__main__":
    main()
