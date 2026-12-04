"""Launch owned stock or patched native vLLM HTTP workers."""
import argparse
from importlib import metadata,util
import json
import os
from pathlib import Path
import signal
import sys
import subprocess

from ..pd_tts_salience_workload_reduction import serve
from .export_runtime_patch import FILES,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--groups",required=True)
    p.add_argument("--prefill",type=int,default=1)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--python",type=Path,default=Path(sys.executable))
    p.add_argument("--overlay",type=Path)
    p.add_argument("--ffn-layers",type=int,default=0)
    p.add_argument("--ffn-d",action="store_true")
    p.add_argument("--trace",action="store_true")
    p.add_argument("--bidi",action="store_true")
    p.add_argument("--apc",action="store_true")
    p.add_argument("--background-apc",action="store_true")
    p.add_argument("--context",type=int,default=40960)
    p.add_argument("--batch-tokens",type=int,default=8192)
    p.add_argument("--d-batch-tokens",type=int)
    p.add_argument("--d-chunk",type=int)
    p.add_argument("--d-quantum",type=int,help="Hard native chunk cap on tagged D-side work.")
    p.add_argument("--p-quantum",type=int,help="Hard native donor chunk cap for a matched-shape correctness control.")
    p.add_argument("--d-sync",action="store_true",help="Use native synchronous scheduling on D.")
    p.add_argument("--d-async-fence",action="store_true",
                   help="Preserve normal async D scheduling, but serialize optional work.")
    p.add_argument("--cuda-step-trace",action="store_true",help="Diagnostic CUDA stream envelopes with no forced synchronization.")
    p.add_argument("--debug-graph-addresses",action="store_true",
                   help="Enable the native replay input address assertions.")
    p.add_argument("--seqs",type=int,default=64)
    p.add_argument("--block",type=int,default=128)
    p.add_argument("--kv-gib",type=int,default=24)
    p.add_argument("--d-kv-gib",type=int)
    p.add_argument("--eager",action="store_true")
    p.add_argument("--profile",choices=("p","d","agg","external"))
    p.add_argument("--start-timeout",type=int,default=420)
    a=p.parse_args()
    if (a.ffn_layers or a.trace or a.d_quantum or a.p_quantum or a.cuda_step_trace) and not a.overlay:
        p.error("FFN and worker tracing require the isolated native overlay.")
    if a.d_async_fence and (a.d_sync or not a.d_quantum):
        p.error("Optional step fencing requires async D and a fixed D quantum.")
    stock=serve.lane_command
    record=serve.write
    root=os.getcwd()
    source=a.overlay.resolve() if a.overlay else Path(util.find_spec("vllm").origin).parents[1]
    versions={}
    for name in ("vllm","torch","transformers","nixl","nixl-cu12","nixl-cu13"):
        try:
            versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    build=dict(packages=versions,source_root=str(source),
               source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
               model_snapshot=a.model.name,python=sys.version,
               files={name:digest(source/name) for name in FILES})

    def write(path,data):
        if path.name in ("launch.json","ready.json"):
            data={**data,"nsfi_runtime":build}
        return record(path,data)

    def worker(args,port,devices,role):
        cmd=stock(args,port,devices,role)
        if role=="d" and a.d_batch_tokens is not None:
            cmd[cmd.index("--max-num-batched-tokens")+1]=str(a.d_batch_tokens)
        if role=="d" and a.d_chunk is not None:
            cmd.extend(("--long-prefill-token-threshold",str(a.d_chunk)))
        if role=="d" and a.d_sync:
            cmd.append("--no-async-scheduling")
        if a.eager:
            cmd.append("--enforce-eager")
        if role=="d" and a.background_apc:
            if "--no-enable-prefix-caching" in cmd:
                cmd[cmd.index("--no-enable-prefix-caching")]="--enable-prefix-caching"
        if role in ("p","d") and a.bidi:
            ind=cmd.index("--kv-transfer-config")+1
            kv=json.loads(cmd[ind])
            kv["kv_role"]="kv_both"
            if role=="p":
                kv["kv_connector_extra_config"]={"bidirectional_kv_xfer":True}
            cmd[ind]=json.dumps(kv)
        if a.overlay:
            layers=a.ffn_layers if role!="d" or a.ffn_d else 0
            values=["env",f"PYTHONPATH={a.overlay.resolve()}:{root}",f"NSFI_FFN_LAYERS={layers}"]
            if a.debug_graph_addresses:
                values.append("VLLM_LOGGING_LEVEL=DEBUG")
            if a.trace:
                values.append(f"NSFI_BATCH_TRACE={(a.output/f'worker_{role}_{port}.jsonl').resolve()}")
            if a.cuda_step_trace:
                values.append(f"NSFI_CUDA_STEP_TRACE={(a.output/f'cuda_{role}_{port}.jsonl').resolve()}")
            if role=="d" and a.d_quantum:
                values.append(f"NSFI_D_QUANTUM={a.d_quantum}")
                if a.d_async_fence:
                    values.append("NSFI_D_ASYNC_FENCE=1")
                if a.trace:
                    values.append(f"NSFI_D_GATE_TRACE={(a.output/f'gate_{role}_{port}.jsonl').resolve()}")
            if role=="p" and a.p_quantum:
                values.append(f"NSFI_D_QUANTUM={a.p_quantum}")
            cmd=values+cmd
        return cmd

    serve.lane_command=worker
    serve.write=write

    def done(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,done)
    try:
        serve.launch(a)
    except KeyboardInterrupt:
        print("CLOSED_OWNED_ENGINES",flush=True)


if __name__=="__main__":
    main()
