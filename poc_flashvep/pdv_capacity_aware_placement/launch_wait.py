"""Keep a campaign prerequisite watcher alive outside the interactive tool session."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import time

from .optimizer import save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",type=Path,required=True)
    p.add_argument("--cwd",type=Path,required=True)
    p.add_argument("--child",action="store_true")
    p.add_argument("command",nargs=argparse.REMAINDER)
    a=p.parse_args()
    command=a.command[1:] if a.command[:1]==["--"] else a.command
    if not command:
        p.error("A recorded prerequisite command is required.")
    if a.child:
        start=time()
        rc=subprocess.run(command,cwd=a.cwd).returncode
        save(a.job/"wait_closed.json",dict(status=rc,started_epoch=start,ended_epoch=time()))
        raise SystemExit(rc)
    a.job.mkdir(parents=True,exist_ok=False)
    launched=[sys.executable,"-B","-m",__spec__.name,"--job",str(a.job),"--cwd",str(a.cwd),
              "--child","--",*command]
    with (a.job/"wait_transcript.log").open("xb") as log:
        item=subprocess.Popen(launched,cwd=a.cwd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=True)
    save(a.job/"wait_spawn.json",dict(pid=item.pid,started_epoch=time(),argv=command))
    print(f"Detached prerequisite watcher {item.pid}: {a.job}")


if __name__=="__main__":
    main()
