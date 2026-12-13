"""Detach a CPU-only experiment controller from the command-tool session."""

import argparse
import os
from pathlib import Path
import re
import signal
import subprocess
from time import monotonic, sleep, time

from ..sd_pdv_phase7.common import read, write


def own_command(command, root, scope):
    if len(command)<4 or command[1:3]!=["-B","-m"]:
        raise ValueError("Only Phase XI CPU controllers can use this launcher.")
    module=command[3].removeprefix(__package__+".")
    if module not in {"stage","confirm","loadaware"} or not command[3].startswith(__package__+"."):
        raise ValueError("The controller cannot execute another module.")
    flag=lambda op: command[command.index(op)+1]
    registered=(read(Path(flag("--contract")))["scope"] if module=="stage" else flag("--scope"))
    if registered!=scope or Path(flag("--raw")).resolve()!=root or "--ready" in command:
        raise ValueError("The controller scope or raw archive differs.")


def waiting_process(pid, command):
    process=Path("/proc")/str(pid)
    actual=os.fsdecode((process/"cmdline").read_bytes()).rstrip("\0").split("\0")
    if process.stat().st_uid!=os.getuid() or actual!=command:
        raise ValueError("The live process is not the exact waiting controller.")
    return process


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--scope",required=True)
    p.add_argument("--replace",type=int)
    p.add_argument("command",nargs=argparse.REMAINDER)
    a=p.parse_args()
    if not re.fullmatch("[a-z][a-z0-9_]*",a.scope):
        p.error("Use a registered scope name.")
    root=a.raw.resolve(strict=True)
    cmd=a.command[1:] if a.command[:1]==["--"] else a.command
    own_command(cmd,root,a.scope)
    if any((root/p).exists() for p in ("sealed_"+a.scope,"plans/"+a.scope+".json",
                                     "decision_receipts/"+a.scope)):
        raise ValueError("The controller already reached the experiment's decision boundary.")
    folder=root/"controllers"/a.scope
    folder.mkdir(parents=True)
    if a.replace is not None:
        process=waiting_process(a.replace,cmd)
        os.kill(a.replace,signal.SIGTERM)
        start=monotonic()
        while monotonic()-start<5.:
            try:
                state=(process/"cmdline").read_bytes()
            except FileNotFoundError:
                break
            if not state:
                break
            sleep(.05)
        else:
            raise RuntimeError("The original controller did not stop.")
    with (folder/"transcript.log").open("xb") as fp:
        child=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[2],stdin=subprocess.DEVNULL,
             stdout=fp,stderr=subprocess.STDOUT,start_new_session=True,
             env=os.environ|{"PYTHONDONTWRITEBYTECODE":"1"})
    write(folder/"spawn.json",dict(scope=a.scope,pid=child.pid,command=cmd,
        replaced=a.replace,started_epoch=time(),gpu_reserved=False))
    print(f"Detached {a.scope}: CPU controller PID {child.pid}",flush=True)


if __name__=="__main__":
    main()
