"""Launch an approved research scope with a durable transcript and PID receipt."""

import argparse
import json
from pathlib import Path
import subprocess
from time import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",type=Path,required=True)
    p.add_argument("--cwd",type=Path,required=True)
    p.add_argument("command",nargs=argparse.REMAINDER)
    a=p.parse_args()
    cmd=a.command[1:] if a.command[:1]==["--"] else a.command
    if not cmd or not any(Path(arg).name=="gpu_scope.py" for arg in cmd):
        p.error("Launch only a recorded research GPU scope.")
    a.job.mkdir(parents=True,exist_ok=False)
    with (a.job/"transcript.log").open("xb") as log:
        proc=subprocess.Popen(cmd,cwd=a.cwd,stdin=subprocess.DEVNULL,stdout=log,
                              stderr=subprocess.STDOUT,start_new_session=True)
    with (a.job/"spawn.json").open("x") as f:
        json.dump(dict(pid=proc.pid,requested_epoch=time(),command=cmd,cwd=str(a.cwd)),f,indent=2)
    print(f"{a.job}: pid {proc.pid}",flush=True)


if __name__=="__main__":
    main()
