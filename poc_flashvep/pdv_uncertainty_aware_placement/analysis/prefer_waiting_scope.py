"""Give another registered GPU scope one turn without interrupting model work."""

import argparse
import json
import os
from pathlib import Path
import signal
from time import monotonic, sleep, time

from ..pause import process_state, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--preferred",required=True)
    p.add_argument("--yielding",required=True)
    p.add_argument("--wait",type=int,default=100)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.wait<=160 or a.out.exists() or a.preferred==a.yielding:
        p.error("Use a bounded handoff and fresh receipt.")
    if time()+a.wait>=json.loads((a.root/"environment.json").read_text())["cutoff_epoch"]:
        p.error("Keep the original campaign cutoff.")

    def guard(name):
        if Path(name).name!=name:
            raise ValueError("Choose an exact registered Scope ID.")
        job=a.root/"jobs"/name
        state=json.loads((job/"spawn.json").read_text())
        command=state["command"]
        pid=state["pid"]
        proc=Path("/proc")/str(pid)
        if (Path(command[2]).name!="gpu_scope.py" or proc.stat().st_uid!=os.getuid() or
                process_state(pid) in ("T","t","Z","EXITED") or
                os.getsid(pid)!=pid or (proc/"cmdline").read_bytes().rstrip(b"\0").split(b"\0")
                !=[os.fsencode(v) for v in command]):
            raise ValueError("Only our exact verified Scope guard may yield.")
        receipt=a.root/"leases"/(name+".json")
        if command[command.index("--receipt")+1]!=str(receipt):
            raise ValueError("Scope receipt does not match.")
        return pid,job,proc,command,receipt

    _,prefer,_,pc,prefer_lease=guard(a.preferred)
    pid,job,proc,command,receipt=guard(a.yielding)
    if prefer_lease.exists() or receipt.exists() or "RESERVED [" in (prefer/"transcript.log").read_text():
        raise ValueError("Both scopes must still be waiting.")
    if (pc[pc.index("--registry")+1]!=command[command.index("--registry")+1] or
            not set(pc[pc.index("--gpus")+1].split(","))&set(command[command.index("--gpus")+1].split(","))):
        raise ValueError("The scopes must contend on the same reservation registry.")

    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    fd=os.pidfd_open(pid)
    state="PREFERRED_SCOPE_NOT_RESERVED_DURING_BOUNDED_WAIT"
    try:
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        try:
            for _ in range(40):
                if process_state(pid)=="T":
                    break
                sleep(.02)
            registry=command[command.index("--registry")+1]
            if (process_state(pid)!="T" or (proc/"task"/str(pid)/"children").read_text().strip() or
                    "RESERVED [" in (job/"transcript.log").read_text() or
                    any(os.readlink(f).startswith(registry+"/") for f in (proc/"fd").iterdir())):
                raise RuntimeError("Do not defer a scope which entered reservation.")
            until=monotonic()+a.wait
            while monotonic()<until:
                if "RESERVED [" in (prefer/"transcript.log").read_text():
                    state="PREFERRED_SCOPE_RESERVED"
                    break
                if prefer_lease.is_file():
                    state="PREFERRED_SCOPE_CLOSED_WITHOUT_RESERVATION"
                    break
                sleep(min(2,max(0,until-monotonic())))
        finally:
            signal.pidfd_send_signal(fd,signal.SIGCONT)
    finally:
        os.close(fd)
    with a.out.open("x") as f:
        json.dump(dict(scope="WAITING_SCOPE_HANDOFF_ONLY",epoch=time(),preferred=a.preferred,
                       yielding=a.yielding,yielding_pid=pid,state=state,
                       preferred_spawn_sha256=sha(prefer/"spawn.json"),
                       yielding_spawn_sha256=sha(job/"spawn.json")),f,indent=2)


if __name__=="__main__":
    main()
