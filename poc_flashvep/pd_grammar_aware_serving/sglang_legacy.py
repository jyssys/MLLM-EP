"""Run the original SGLang jump scheduler with matched runtime toggles."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
from time import monotonic,sleep,time

from ..pd_prefill_acceleration_composability.dense import available, check_ports, close, query_gpu
from ..pd_tts_salience_workload_reduction.serve import online, sha, write


PRE_REMOVAL = "110e0066735a3bd431c2640ae168fc040d7c0806"


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("source","model","manifest","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--client-python",type=Path,required=True)
    p.add_argument("--server-python",type=Path,required=True)
    p.add_argument("--qps",type=float,default=5.)
    p.add_argument("--count",type=int,default=128)
    p.add_argument("--starts",type=int,default=1)
    p.add_argument("--backend",choices=("xgrammar","outlines"),default="xgrammar")
    p.add_argument("--attention",choices=("flashinfer","triton"),default="flashinfer")
    p.add_argument("--with-native-overlap",action="store_true")
    p.add_argument("--kv-tokens",type=int,default=411840)
    p.add_argument("--cublas-preload",
                   help="Absolute colon-separated cuBLAS libraries. Applied only inside SGLang.")
    p.add_argument("--with-min-jump-bytes",nargs="*",type=int,default=[],
                   help="Diagnostic only. Requires the optional XGrammar min-byte patch.")
    p.add_argument("--gated-jump-log",action="store_true",
                   help="Set PDV_LOG_NATIVE_JUMP=1 for an explicitly instrumented source.")
    a=p.parse_args()
    source=a.source.resolve()
    commit=subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
    if commit!=PRE_REMOVAL:
        raise ValueError(f"Unsupported historical SGLang source: {commit}")
    check_ports([a.port])
    a.out.mkdir(parents=True,exist_ok=False)
    packages=["torch","vllm","flashinfer-python","sgl-kernel","transformers","xgrammar","pydantic","fastapi"]
    versions=json.loads(subprocess.check_output([str(a.server_python),"-c",
        "import json,sys; from importlib.metadata import version; "
        "print(json.dumps({x: version(x) for x in sys.argv[1:]}))",*packages],text=True))
    arms=["off","on"]+(["overlap"] if a.with_native_overlap else [])
    arms.extend(f"minbytes{x}" for x in a.with_min_jump_bytes)
    for rep in range(a.starts):
        for arm in (arms if rep%2==0 else reversed(arms)):
            run=a.out/f"s{rep}-{arm}"
            run.mkdir()
            uid,=available([a.gpu])
            # The legacy wheel parses CUDA_VISIBLE_DEVICES as integer ordinals.
            # Establish and verify PCI-bus order before granting the ordinal.
            pci=sorted(query_gpu("gpu","pci.bus_id,uuid"))
            ordinal=next(j for j,(_,uuid) in enumerate(pci) if uuid==uid)
            if ordinal!=a.gpu:
                raise RuntimeError("The legacy CUDA ordinal must match the NVML index on this host.")
            env=dict(CUDA_VISIBLE_DEVICES=str(ordinal),CUDA_DEVICE_ORDER="PCI_BUS_ID",
                     HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                     OMP_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false",
                     PYTHONPATH=str(source/"python"),
                     PATH=str(a.server_python.parent)+os.pathsep+os.environ.get("PATH",os.defpath))
            if a.gated_jump_log:
                env["PDV_LOG_NATIVE_JUMP"]="1"
            if arm.startswith("minbytes"):
                env["PDV_MIN_JUMP_BYTES"]=arm.removeprefix("minbytes")
            if a.cublas_preload:
                if any(not Path(lib).is_file() for lib in a.cublas_preload.split(":")):
                    p.error("Each named library must be a local file.")
                env["LD_PRELOAD"]=a.cublas_preload
            cmd=[str(a.server_python),"-B","-m","sglang.launch_server","--model-path",str(a.model),
                 "--host","127.0.0.1","--port",str(a.port),"--served-model-name","poc",
                 "--dtype","bfloat16","--grammar-backend",a.backend,"--attention-backend",a.attention,
                 "--mem-fraction-static",".55","--context-length","24576","--max-total-tokens",str(a.kv_tokens),
                 "--max-running-requests","64","--chunked-prefill-size","4096",
                 "--stream-interval","1","--enable-metrics"]
            if arm!="overlap":
                cmd.append("--disable-overlap-schedule")
            if arm=="off":
                cmd.append("--disable-jump-forward")
            lane=dict(index=0,role="agg",url=f"http://127.0.0.1:{a.port}",gpu=[a.gpu],uuids=[uid])
            ready=dict(layout=["pd"],requested_gpus=[a.gpu],lanes=[lane],
                       sglang_commit=commit,config=cmd,env=env,versions=versions,
                       diagnostic=a.gated_jump_log,started_epoch=time())
            client=[str(a.client_python),"-B","-m",__package__+".run","--runtime","sglang",
                    "--ready",str(run/"ready.json"),"--manifest",str(a.manifest),
                    "--model",str(a.model),"--out",str(run/"result.json.gz"),
                    "--qps",str(a.qps),"--count",str(a.count)]
            with (run/"server.log").open("xb") as log:
                server=subprocess.Popen(cmd,env={**os.environ,**env},stdout=log,
                                         stderr=subprocess.STDOUT,start_new_session=True)
            try:
                deadline=monotonic()+360
                while not (online(lane["url"]) and
                           "The server is fired up and ready to roll!" in (run/"server.log").read_text(errors="replace")):
                    if server.poll() is not None or monotonic()>deadline:
                        raise RuntimeError(f"Historical server failed; see {run/'server.log'}.")
                    sleep(.6)
                resources=[int(pid) for uuid,pid in query_gpu("compute-apps","gpu_uuid,pid") if uuid==uid]
                if not resources or not all(os.getsid(pid)==server.pid for pid in resources):
                    raise RuntimeError("The expected isolated historical server does not own the GPU.")
                ready.update(server_session=server.pid,engine_pids=resources)
                write(run/"ready.json",ready)
                with (run/"client.log").open("xb") as out:
                    status=subprocess.run(client,check=False,stdout=out,stderr=subprocess.STDOUT)
                write(run/"client_receipt.json",dict(command=client,retcode=status.returncode,
                                                     manifest_sha256=sha(a.manifest)))
            except RuntimeError as exc:
                write(run/"failure.json",dict(error=str(exc),launch=ready,scope="FAILED_EXECUTION"))
                print(run,exc,flush=True)
            finally:
                close([server])


if __name__=="__main__":
    main()
