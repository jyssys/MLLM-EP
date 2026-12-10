"""Launch a locked repeat plan inside one approved two-GPU reservation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import signal
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock",type=Path,required=True)
    p.add_argument("--gpus",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pools",type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    a=p.parse_args()
    plan=json.loads(a.lock.read_text())
    if plan["gpus"]!=a.gpus:
        p.error("The locked comparison must use its registered physical GPU pair")
    allowed=("agg","pd","pv_d","pd_v","pv_d2","serial_control",
             "dynamic","fixed","windowed","verify","prefill","balanced")
    port=a.port
    child=None
    print("LOCK SHA256",sha256(a.lock.read_bytes()).hexdigest(),flush=True)

    def stop(signum,_):
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM,stop)
    failures=[]
    for repeat in plan["starts"]:
        for arm in repeat["groups"]:
            layouts=arm["layouts"].split(",")
            if any(x not in allowed for x in layouts) or not 1024 <= port <= 32000-40*len(layouts):
                raise ValueError("Invalid registered layouts or port range")
            base=[sys.executable,"-B","-m","poc_flashvep.sd_pdv_phase3.serve",
                  "--gpus",a.gpus,"--pools",str(a.pools),"--port",str(port),
                  "--out",str(a.out/f'{plan["id"]}_{repeat["id"]}_{arm["id"]}'),
                  "--method",arm["method"],"--layouts",arm["layouts"],
                  "--workloads",f'{plan["workload"]}:{plan["qps"]}',
                  "--split",plan["split"],"--n",str(repeat["n"]),"--warm",str(plan["warm"]),
                  "--seed",str(repeat["seed"]),"--seqs",str(plan["seqs"]),
                  "--timeout",str(plan.get("timeout",420)),"--batch-invariant","--monitor-memory"]
            base.extend(arm.get("options",[]))
            print("LOCKED GROUP",plan["id"],repeat["id"],arm["id"],flush=True)
            child=subprocess.Popen(base)
            try:
                status=child.wait()
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
                    child.wait(timeout=45)
            if status:
                failures.append((repeat["id"],arm["id"],status))
            port+=40*len(layouts)+10
    print("FAILED GROUPS",failures,flush=True)
    if failures:
        raise SystemExit(1)


if __name__=="__main__":
    main()
