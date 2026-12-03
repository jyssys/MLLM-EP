"""Run a clean/profile/clean diagnostic on one owned PD role at a time."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from .stop_owned import stop


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--groups",default="4,5")
    p.add_argument("--role",choices=("p","d"),required=True)
    p.add_argument("--external",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    a.external.mkdir(parents=True,exist_ok=True)
    module=__package__
    python=sys.executable
    folder=a.out/"serve"/a.role
    folder.parent.mkdir()
    ready=folder/"ready.json"
    with (a.out/"controller.log").open("xb") as f:
        child=subprocess.Popen([python,"-B","-m",f"{module}.serve","--python",python,"--model",str(a.model),
                                "--groups",a.groups,"--prefill","1","--port",str(a.port),"--context","40960",
                                "--profile",a.role,"--output",str(folder)],stdout=f,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+420
        while not ready.exists():
            if child.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError(f"Profile server not ready; see {a.out/'controller.log'}")
            time.sleep(1)
        lane=next(lane for lane in json.loads(ready.read_text())["lanes"] if lane["role"]==a.role)

        def rpc(path):
            with urllib.request.urlopen(urllib.request.Request(lane["url"]+path,data=b"",method="POST"),timeout=30):
                pass

        def run(label, count):
            subprocess.run([python,"-B","-m",f"{module}.bench","--ready",str(ready),"--manifest",str(a.manifest),
                            "--fixed","16","--count",str(count),"--warmups","0","--out",str(a.out/f"{label}.json.gz")],
                           check=True)

        run("warm",16)
        run("clean1",32)
        rpc("/start_profile")
        try:
            run("profile",32)
        finally:
            rpc("/stop_profile")
        run("clean2",32)
    finally:
        if child.poll() is None:
            if (folder/"launch.json").is_file():
                stop(folder)
            else:
                child.terminate()
            child.wait(timeout=25)
    rep=folder/f"lane{0 if a.role=='p' else 1}_{a.role}.nsys-rep"
    db=a.external/f"role_{a.role}.sqlite"
    subprocess.run(["nsys","export","--type","sqlite","--output",str(db),str(rep)],check=True)
    subprocess.run([python,"-B","-m",f"{module}.profile_b","--db",str(db),"--profile",str(a.out/"profile.json.gz"),
                    "--clean",str(a.out/"clean1.json.gz"),str(a.out/"clean2.json.gz"),"--ready",str(ready),
                    "--role",a.role,"--out",str(a.out/"trace.json")],check=True)


if __name__=="__main__":
    main()
