"""Run registered, independent serving arms inside one GPU lease."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import time


SERVERS = {
    "poc_flashvep.sd_pdv_phase2.serve",
    "poc_flashvep.sd_pdv_phase3.serve",
    "poc_flashvep.sd_pdv_phase4.serve",
}
REPLAY = "poc_flashvep.sd_pdv_phase2.interference"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--gpus", required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    devices = a.gpus.split(",")
    if (a.gpus != plan["gpus"] or len(set(devices)) != len(devices)
            or not set(devices) <= set("01234567")):
        p.error("Use the physical GPU set in the registered plan.")
    log_path = a.root/"plans"/(a.plan.stem+".results.jsonl")

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    failed = False
    with log_path.open("x") as record:
        for work in plan["runs"]:
            name, module = work["name"], work["module"]
            if (not re.fullmatch(r"[a-z0-9_]+",name) or
                    module not in SERVERS|{REPLAY} or
                    ((module==REPLAY)!=(len(devices)==1))):
                raise ValueError(f"Invalid run name or serving entry point: {name}")
            cmd = [sys.executable,"-B","-m",module,"--gpu" if module==REPLAY else "--gpus",a.gpus,
                   "--out",str(a.root/"runs"/name),*work["args"]]
            # Keep a drain reserve. An arm must release its GPUs before the next arm.
            start = time()
            if plan["cutoff_epoch"]-start < work.get("min_remaining_s",1200):
                record.write(json.dumps({"name":name,"status":"NOT_STARTED_TIME_RESERVE",
                                         "epoch":start})+"\n")
                break
            print("RUN",name,flush=True)
            with (a.root/"runs"/(name+".dispatch.log")).open("x") as out:
                process = subprocess.Popen(cmd,env=os.environ|work.get("env",{}),stdout=out,
                                           stderr=subprocess.STDOUT)
                try:
                    # The reservation includes provisioning and drain. Do not
                    # allow a blocked arm to run past the campaign deadline.
                    status=process.wait(timeout=max(1.,plan["cutoff_epoch"]-time()-120))
                except subprocess.TimeoutExpired:
                    print("RESEARCH_DEADLINE",name,flush=True)
                    status=124
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=90)
            record.write(json.dumps({"name":name,"argv":cmd,"env":work.get("env",{}),
                                     "start":start,"end":time(),"exit_status":status})+"\n")
            record.flush()
            print("EXIT",name,status,flush=True)
            failed |= status!=0
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
