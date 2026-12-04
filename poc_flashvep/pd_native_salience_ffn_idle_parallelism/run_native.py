"""Manage independent native vLLM starts and record exact runner commands."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep, time

from ..pd_tts_salience_workload_reduction.serve import sha,write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--fixed",type=int,default=16)
    p.add_argument("--replay-lengths",type=Path)
    p.add_argument("--count",type=int,default=64)
    p.add_argument("--scale",type=float,nargs="+",default=[1.])
    p.add_argument("--strategy",nargs="+",default=["native"])
    p.add_argument("--case",action="append",nargs=3,metavar=("NAME","STRATEGY","MASK"),
                   help="Named arm in run order. Repeat to pair several arms in one server start.")
    p.add_argument("--case-executor",action="append",nargs=2,metavar=("NAME","EXECUTOR"),
                   default=[],help="Optional per-arm selector executor for a one-factor control.")
    p.add_argument("--case-p-cap",action="append",nargs=2,metavar=("NAME","CAP"),
                   default=[],help="Optional per-arm P in-flight cap for an admission control.")
    p.add_argument("--case-prefix-step",action="append",nargs=2,metavar=("NAME","TOKENS"),
                   default=[],help="Optional per-arm publication checkpoint for a lifecycle control.")
    p.add_argument("--mask",default="off")
    p.add_argument("--keep",type=float,default=.5)
    p.add_argument("--calibrate-router",action="store_true")
    p.add_argument("--p-cap",type=int,default=0)
    p.add_argument("--guard",choices=("http","engine","engine_quiet"),default="http")
    p.add_argument("--resident",action="store_true",help="Use one resumable native continuation for the large checkpoint.")
    p.add_argument("--router-calibration-in",type=Path,
                   help="Use a frozen, disjoint calibration from matching workers.")
    p.add_argument("--fluid-pressure",type=float,default=1000.)
    p.add_argument("--deflect-min-gain",type=float,default=30.)
    p.add_argument("--fluid-fenced",action="store_true")
    p.add_argument("--selector-executor",choices=("inline","thread","process"),default="inline")
    p.add_argument("--probe-loop",action="store_true")
    p.add_argument("--prefix-step",type=int,default=256)
    p.add_argument("--prefix-max",type=int,default=1024)
    p.add_argument("--model",required=True)
    p.add_argument("worker_args",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if a.worker_args[:1]==["--"]:
        a.worker_args.pop(0)
    frozen=json.loads(a.manifest.read_text())["rows"][:a.count]
    warm=json.loads(a.calibration.read_text())["rows"]
    for k in ("id","prompt_sha256","context_sha256"):
        if {x[k] for x in frozen if k in x}&{x[k] for x in warm if k in x}:
            p.error(f"Calibration overlaps evaluation: {k}")
    a.out.mkdir(parents=True,exist_ok=False)
    root=__package__
    server=[sys.executable,"-B","-m",root+".controller","--model",a.model,
            "--output",str(a.out/"server"),*a.worker_args]
    with (a.out/"controller.log").open("xb") as log:
        proc=subprocess.Popen(server,stdout=log,stderr=subprocess.STDOUT)
    commands=[]
    began=time()
    try:
        ready=a.out/"server/ready.json"
        end=monotonic()+480
        while not ready.exists():
            if proc.poll() is not None or monotonic()>end:
                raise RuntimeError("Native worker startup failed. See controller and lane log.")
            sleep(.4)

        def benchmark(tag,manifest,fixed,scale,count,strategy,mask,executor=None,p_cap=None,prefix_step=None):
            cmd=[sys.executable,"-B","-m",root+".http_bench","--ready",str(ready),
                 "--manifest",str(manifest),"--model",a.model,"--out",str(a.out/f"{tag}.json.gz"),
                 "--fixed",str(fixed),"--count",str(count),"--scale",str(scale),
                 "--strategy",strategy,"--mask",mask,"--keep",str(a.keep),
                 "--p-cap",str(a.p_cap if p_cap is None else p_cap),
                 "--prefix-step",str(a.prefix_step if prefix_step is None else prefix_step),
                 "--prefix-max",str(a.prefix_max),"--guard",a.guard,
                 "--fluid-pressure",str(a.fluid_pressure),"--deflect-min-gain",str(a.deflect_min_gain),
                 "--selector-executor",executor or a.selector_executor]
            if a.probe_loop:
                cmd.append("--probe-loop")
            if a.replay_lengths and tag!="warm":
                cmd.extend(("--replay-lengths",str(a.replay_lengths)))
            if a.fluid_fenced and strategy in ("fluidtoken_proxy","fluid_exact"):
                cmd.append("--fluid-fenced")
            if a.resident and strategy=="ahead":
                cmd.append("--resident")
            if a.calibrate_router:
                cmd.extend(("--calibration-file",str(a.out/"router_calibration.json")))
            elif a.router_calibration_in:
                cmd.extend(("--calibration-file",str(a.router_calibration_in)))
            rec=dict(command=cmd,tag=tag,exit=None)
            commands.append(rec)
            rec["exit"]=subprocess.run(cmd,check=False).returncode
            if rec["exit"]:
                raise RuntimeError(f"Benchmark failed: {tag}")

        if a.calibrate_router:
            cmd=[sys.executable,"-B","-m",root+".http_bench","--ready",str(ready),
                 "--manifest",str(a.calibration),"--model",a.model,"--out",
                 str(a.out/"router_calibration.json"),"--calibrate"]
            subprocess.run(cmd,check=True)
        benchmark("warm",a.calibration,16,.15,min(8,len(warm)),"native",a.mask)
        cases=a.case or [(arm,arm,a.mask) for arm in a.strategy]
        if len({c[0] for c in cases})!=len(cases):
            p.error("Each named arm must be unique")
        executors=dict(a.case_executor)
        if not set(executors)<={c[0] for c in cases} or set(executors.values())-{"inline","thread","process"}:
            p.error("Invalid per-arm selector executor")
        caps={name:int(value) for name,value in a.case_p_cap}
        if not set(caps)<={c[0] for c in cases} or any(n<0 for n in caps.values()):
            p.error("Invalid per-arm P cap")
        steps={name:int(value) for name,value in a.case_prefix_step}
        if not set(steps)<={c[0] for c in cases} or any(
            not 0<n<=a.prefix_max or n%128 for n in steps.values()
        ):
            p.error("Invalid per-arm publication checkpoint")
        for scale in a.scale:
            for name,arm,mask in cases:
                if not name.replace("_","").isalnum():
                    p.error("Case names must be alphanumeric or underscore")
                tag=f"{name}_out{a.fixed}_scale{scale:g}"
                benchmark(tag,a.manifest,a.fixed,scale,a.count,arm,mask,
                          executors.get(name),caps.get(name),steps.get(name))
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=35)
        write(a.out/"receipt.json",dict(server=server,commands=commands,start_epoch=began,
                                         end_epoch=time(),manifest_sha256=sha(a.manifest),
                                         calibration_sha256=sha(a.calibration),
                                         controller_sha256=sha(Path(__file__).with_name("controller.py")),
                                         client_sha256=sha(Path(__file__).with_name("http_bench.py"))))


if __name__=="__main__":
    main()
