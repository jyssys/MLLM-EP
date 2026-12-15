"""Freeze shared inputs and execute a bounded set of same-pair comparisons."""

import argparse
from json import JSONDecodeError
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from ..sd_pdv_phase12.campaign import COLLECTOR, PYTHON, digest, read, write
from ..sd_pdv_phase8.workloads import crop
from .campaign import RAW


OLD = RAW.with_name("sd-pdv-phase8-20261212")/"workloads"


def initialize():
    out = RAW/"inputs"
    cases = {}

    def register(key, path, qps, axis, n, *, k=15, method="dflash", context=34816,
                 offset=0, seed=903316, capture_offset=4, max_capture=35):
        name, split, _ = path.name.split(".")
        capture = min(max_capture,(n-1)/qps-capture_offset-1)
        if capture <= 0 or len(read(path)["rows"]) < n+8+offset:
            raise ValueError(f"Unworkable request count or capture: {key}")
        cases[key]=dict(workload=name, split=split, bank=str(path), sha256=digest(path),
            qps=qps,n=n,warm=8,offset=offset,seed=seed,k=k,method=method,context=context,
            capture_offset_s=capture_offset,capture_seconds=round(capture,3),warm_output_cap=128,axis=axis)

    def freeze(path, name, func):
        src = read(path)
        target = out/f"{name}.matched.json"
        write(target,src | dict(workload=name,split="matched",parent_sha256=digest(path),
                                rows=[func(row) for row in src["rows"][:48]]),compact=True)
        return target

    short = OLD/"i1k_o1024.confirm.json"
    longest = OLD/"i32k_o64.confirm.json"
    mid = OLD/"i8k_o512.confirm.json"
    register("primary",short,1.25,"output",40,context=18432,max_capture=25)
    register("reverse",longest,.34,"reverse",28)
    for n in (1024,4096,8192,16384,32768):
        label=f"input{n}"
        bank=freeze(longest,label,lambda row:crop(row,n,128))
        register(label,bank,.55,"input",24)
    for n in (64,128,256,512):
        label=f"output{n}"
        bank=freeze(short,label,lambda row:row | dict(output_tokens=n,natural=False))
        register(label,bank,1.25,"output",32,context=18432)
    for qps in (.20,.60,.80):
        register(f"qps{round(qps*100)}",mid,qps,"qps",24,max_capture=42 if qps==.20 else 32)
    register("dflashk7",mid,.60,"k",24,k=7)
    for k in (3,5,7):
        register(f"eaglek{k}",OLD/"i1k_o512.confirm.json",1.25,"eagle_k",
                 32,k=k,method="eagle3",context=18432)
    write(RAW/"sweep_lock.json",dict(frozen_epoch=time(),cases=cases,
        rule="Within each case, fix the source SHA-256, order, constant arrivals and GPU pair. "
             "Scope names have suffix a/b/c for the requested architectures. "
             "Use phase VIII's reference only if prompt, output contract and pinned model match."))
    return cases


def argv(case, arm, gpus, port, scope, observer, runtime_callbacks=False,kernel_only=False,nsight=False):
    x = case
    bank = Path(x["bank"])
    label = {"a":"pd","b":"pv_d","c":"pv_d","ar":"agg"}[arm]
    k,method = (0,"ar") if arm=="ar" else (x["k"],x["method"])
    placement_cache={"a":"a","b":"on","c":"off","ar":"ar"}[arm]
    # A K-dependent staged embedding tensor has a different graph input
    # shape. It must not reuse another K's compiled Draft graph cache.
    if (method,k) not in {("dflash",15),("ar",0)}:
        placement_cache += f"-{method}-k{k}"
    module=(__package__+".serve" if arm in "bc" else __package__+".serve_native" if nsight
            else "poc_flashvep.sd_pdv_phase13.serve")
    args=[str(PYTHON),"-B","-m",module,
          "--gpus",gpus,"--port",str(port),"--layouts",label,"--method",method,"--k",str(k),
          "--pools",str(bank.parent),"--split",x["split"],"--workloads",f'{x["workload"]}:{x["qps"]:g}',
          "--n",str(x["n"]),"--warm",str(x["warm"]),"--offset",str(x["offset"]),
          "--arrival","constant","--seed",str(x["seed"]),"--context",str(x["context"]),
          "--batch","8192","--kv","24","--out",str(RAW/"runs"/scope),
          "--cache",str(RAW/"caches"/placement_cache),
          "--observer",observer,"--monitor-memory"]
    if arm=="a":
        args.extend(("--alpha","dflash_context" if method=="dflash" else "eagle_native_prefix","--state"))
    elif arm in "bc":
        args.extend(("--embedding","on" if arm=="b" else "off"))
    if observer in {"cupti","host"}:
        args.append("--batch-invariant")
        if observer=="cupti":
            args.extend(("--activity-lib",str(COLLECTOR)))
        flags=["-u","SD2_CUPTI_DRIVER_ONLY"] if runtime_callbacks else ["SD2_CUPTI_DRIVER_ONLY=1"]
        extra=["SD2_CUPTI_KERNEL_ONLY=1"] if kernel_only else []
        if nsight and arm=="a":
            extra.append("SDUM_NSIGHT_PEER=1")
        args=["env",*flags,*extra,f'SD2_WINDOW_OFFSET={x["capture_offset_s"]}',
              f'SD2_WINDOW_LENGTH={x["capture_seconds"]}',
              f'SD2_WARM_MAX_TOKENS={x["warm_output_cap"]}',*args]
    elif arm=="ar":
        args.extend(("--batch-invariant","--correctness-only"))
    return args


def serve_cases(names, gpus, cpus, port, tag, observer="cupti", runtime_callbacks=False,nvlink=False,
                verify_live=False,nsight=False,kernel_only=False,nsight_graph_only=False):
    cases=read(RAW/"sweep_lock.json")["cases"]
    cutoff=read(RAW/"campaign_start.json")["gpu_dispatch_cutoff_epoch"]
    for item in names:
        key,arms=item.split(":")
        if arms=="ar":
            arms=["ar"]
        x=cases[key]
        if digest(x["bank"])!=x["sha256"]:
            raise ValueError(f"The frozen input changed: {key}")
        for arm in arms:
            if arm=="c" and x["method"]!="dflash":
                raise ValueError("EAGLE3 OFF is not registered.")
            kind="off" if arm=="ar" else observer
            if nsight:
                if arm not in "abc" or nvlink or verify_live:
                    raise ValueError("Nsight recovery is scoped to a physical serving arm.")
                if nsight_graph_only and arm!="a":
                    raise ValueError("The graph-level probe is registered only for Native NIXL copy counting.")
                kind="host"
            scope=f"{tag}_{key}_{arm}"
            timeout=int(210+(3 if kind!="off" else 1)*((x["n"]-1)/x["qps"]+32))
            if time()+timeout+120>=cutoff:
                print("TIME_RESERVE_NOT_RUN",scope,flush=True)
                return
            launch=argv(x,arm,gpus,port,scope,kind,runtime_callbacks,kernel_only,nsight)
            if verify_live:
                if arm!="c" or kind!="off" or nvlink:
                    raise ValueError("Embedding row equality requires a separate non-timed OFF run")
                launch.append("--verify-live-embedding")
            if nvlink:
                launch=[sys.executable,"-B","-m",__package__+".nvlink","--gpus",gpus,
                        "--out",str(RAW/"runs"/f"{scope}.nvlink.json"),"--",*launch]
            if nsight:
                graph_scope="graph" if nsight_graph_only else "node"
                launch=["nsys","profile","--trace=cuda,nvtx","--sample=none","--cpuctxsw=none",
                         f"--cuda-graph-trace={graph_scope}",
                        "--capture-range=cudaProfilerApi","--capture-range-end=stop","--wait=all",
                        f"--output={RAW/'runs'/scope}.peer",*launch,
                        *(["--nsight-peer-observer"] if arm in "bc" else [])]
            cmd=[sys.executable,"-B","-m",__package__+".campaign","run","--name",scope,
                 "--track","motivation","--gpus",gpus,"--cpus",cpus,"--timeout",str(timeout),
                 "--",*launch]
            subprocess.run(cmd,check=True)
            lease=RAW/"leases"/f"{scope}.json"
            started=time()
            receipt=None
            while time()<min(cutoff,started+timeout+150):
                try:
                    receipt=read(lease)
                    break
                except (FileNotFoundError,JSONDecodeError):
                    # The guarded lease creates its receipt exclusively. A
                    # reader can see the file before the JSON has been written.
                    sleep(1)
            if receipt is None:
                raise TimeoutError(f"GPU lease did not produce a terminal receipt: {scope}")
            print(scope,receipt["status"],flush=True)
            if nsight:
                report=RAW/"runs"/f"{scope}.peer.nsys-rep"
                folder=RAW/"runs"/scope/{"a":"pd","b":"pv_d","c":"pv_d"}[arm]
                if report.is_file() and list(folder.glob("nsight_marks_gpu*.json")):
                    parsed=subprocess.run([sys.executable,"-B","-m",__package__+".nsight_normalize",
                                           str(report),str(folder)],check=False)
                    print(scope,"NSIGHT_NORMALIZED" if parsed.returncode==0 else "NSIGHT_NORMALIZE_HOLD",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("freeze")
    run=sub.add_parser("run")
    run.add_argument("--gpus",required=True)
    run.add_argument("--cpus",required=True)
    run.add_argument("--port",required=True,type=int)
    run.add_argument("--tag",required=True)
    run.add_argument("--observer",choices=("off","cupti"),default="cupti")
    run.add_argument("--runtime-callbacks",action="store_true")
    run.add_argument("--nvlink",action="store_true")
    run.add_argument("--verify-live-embedding",action="store_true")
    run.add_argument("--nsight",action="store_true")
    run.add_argument("--nsight-graph-only",action="store_true")
    run.add_argument("--kernel-only",action="store_true")
    run.add_argument("cells",nargs="+")
    a=p.parse_args()
    if a.action=="freeze":
        initialize()
    else:
        serve_cases(a.cells,a.gpus,a.cpus,a.port,a.tag,a.observer,a.runtime_callbacks,a.nvlink,
                    a.verify_live_embedding,a.nsight or a.nsight_graph_only,a.kernel_only,a.nsight_graph_only)


if __name__=="__main__":
    main()
