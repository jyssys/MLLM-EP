"""Collect closed scopes without interrupting any Native experiment."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import sleep, time

from .select import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    a = p.parse_args()
    root = a.root
    cutoff = load(root/"environment.json")["cutoff_epoch"]
    failed = set()
    while time()<cutoff and not (root/"restore_ready.json").is_file():
        for lease in sorted((root/"leases").glob("*.json")):
            name = lease.stem
            out = root/"review"/(name+".json")
            if (name in failed or out.is_file() or
                    not (root/"design"/(name+".registration.json")).is_file()):
                continue
            try:
                load(lease)
            except ValueError:
                continue
            code = subprocess.run(["nice","-n","10",sys.executable,"-B","-m",__package__+".collect",
                                    "--root",str(root),"--name",name,"--out",str(out)],check=False).returncode
            if code:
                failed.add(name)
                print("COLLECTOR_FAILED",name,code,flush=True)
        sleep(10)


if __name__=="__main__":
    main()
