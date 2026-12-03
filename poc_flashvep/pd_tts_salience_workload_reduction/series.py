"""Execute frozen GPU experiment arms with fresh, process-owned server starts."""
import argparse
import json
import subprocess
from pathlib import Path
import signal
import sys
import time

from .serve import available,sha,write
from .stop_owned import stop

BASE="poc_flashvep.pd_tts_salience_workload_reduction"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--arm",help="Run only the named arm from the existing frozen plan.")
    parser.add_argument("--port-base",type=int)
    parser.add_argument("--reverse-cases",action="store_true")
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text())
    if args.arm and not any(arm["name"]==args.arm for arm in plan["arms"]):
        parser.error("Unknown arm in the frozen plan.")
    args.out.mkdir(parents=True,exist_ok=False)
    records=[]
    start_port=args.port_base or plan["port"]
    python=plan["python"]
    start=time.time()
    for index,arm in enumerate(plan["arms"]):
        if args.arm and arm["name"]!=args.arm:
            continue
        folder=args.out/"serve"/arm["name"]
        folder.parent.mkdir(parents=True,exist_ok=True)
        cmd=[python,"-B","-m",f"{BASE}.serve","--python",python,"--model",plan["model"],
             "--groups",arm["groups"],"--prefill",str(arm.get("prefill",0)), "--port",str(start_port+index*8),
             "--context",str(plan["context"]), "--block",str(arm.get("block",plan["block"])),
             "--kv-gib",str(plan["kv_gib"]),"--seqs",str(arm.get("seqs",plan["seqs"])),
             "--output",str(folder)]
        if plan["apc"]:
            cmd.append("--apc")
        if "d_kv_gib" in arm:
            cmd.extend(["--d-kv-gib",str(arm["d_kv_gib"])])
        result=dict(arm=arm["name"],epoch=time.time(),runs=[])
        records.append(result)
        print("ARM_START",arm["name"],flush=True)
        gpus=[int(x) for group in arm["groups"].split(",") for x in group.split("+")]
        deadline=time.monotonic()+25
        while True:
            try:
                available(gpus)
                break
            except RuntimeError as error:
                if time.monotonic()>=deadline:
                    result["failure"]="GPUS_NOT_RELEASED"
                    result["error"]=str(error)
                    break
                time.sleep(.5)
        if result.get("failure"):
            print("ARM_FAILED",result,flush=True)
            write(folder.parent/f"{arm['name']}.receipt.json",result)
            continue
        with (folder.parent/f"{arm['name']}.controller.log").open("xb") as engine_logs:
            child=subprocess.Popen(cmd,stdout=engine_logs,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+430
            while not (folder/"ready.json").is_file() and child.poll() is None and time.monotonic()<deadline:
                time.sleep(1)
            if not (folder/"ready.json").is_file():
                result["failure"]="READINESS_FAILED"
                print("ARM_FAILED",result,flush=True)
                continue
            for case in (reversed(arm["cases"]) if args.reverse_cases else arm["cases"]):
                path=args.out/f"{arm['name']}_{case['name']}.json.gz"
                run=[python,"-B","-m",f"{BASE}.bench","--ready",str(folder/"ready.json"),
                     "--manifest",case.get("manifest",plan["manifest"]),"--out",str(path),*plan["common"],*case["args"]]
                check=subprocess.run(run)
                result["runs"].append(dict(cmd=run,exit=check.returncode,artifact=str(path)))
        finally:
            if child.poll() is None:
                if (folder/"launch.json").is_file():
                    stop(folder)
                else:
                    child.terminate()
                child.wait(timeout=25)
            write(folder.parent/f"{arm['name']}.receipt.json",result)
        print("ARM_CLOSE",arm["name"],flush=True)
    write(args.out/"series_receipt.json",dict(plan_sha256=sha(args.plan),selected_arm=args.arm,records=records,
                                              base_port=start_port,reverse_cases=args.reverse_cases,
                                              start_epoch=start,end_epoch=time.time()))


if __name__=="__main__":
    def interrupt(_signum,_frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    main()
