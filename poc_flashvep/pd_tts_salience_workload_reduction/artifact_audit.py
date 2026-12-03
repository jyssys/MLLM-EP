"""Record hardware, an artifact hash list and completed physical GPU reservations."""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess

from .analyze import csv_rows
from .serve import sha


def cli(*args):
    return subprocess.check_output(args,text=True).strip()


def collect(a):
    rows=[]
    start=stop=None
    for path in sorted(a.evidence.glob("**/serve/*/launch.json")):
        launch=json.loads(path.read_text())
        closed=path.with_name("closed.json")
        if not closed.exists():
            continue
        end=json.loads(closed.read_text())
        start=min(start,launch["epoch"]) if start else launch["epoch"]
        stop=max(stop,end["epoch"]) if stop else end["epoch"]
        for lane in launch["lanes"]:
            for gpu,uuid in zip(lane["gpu"],lane["uuids"],strict=True):
                rows.append(dict(launch=str(path.relative_to(a.evidence)),role=lane["role"],gpu=gpu,uuid=uuid,
                                 start_epoch=launch["epoch"],end_epoch=end["epoch"],
                                 reservation_s=end["epoch"]-launch["epoch"],
                                 result=bool(path.with_name("ready.json").exists())))
    csv_rows(a.evidence/"gpu_reservations.csv",rows)
    if not (a.evidence/"environment.json").exists():
        packages={}
        for name in ("vllm","torch","nixl","transformers"):
            packages[name]=metadata.version(name)
        config=dict(git_base=cli("git","rev-parse","HEAD"),packages=packages,
                    gpu=cli("nvidia-smi","--query-gpu=index,uuid,name,memory.total,driver_version","--format=csv,noheader"),
                    topology=cli("nvidia-smi","topo","-m"),profiler=cli("nsys","--version"),
                    benchmark_placement="0–3 and 4–7. Concurrent serve reservations are not independent host hardware.",
                    instrumentation="Before/after NVLink count and lane ownership in raw logs. "
                                    "No claim that cross-experiment interconnect or CPU contention was absent.")
        (a.evidence/"environment.json").write_text(json.dumps(config,indent=2)+"\n")
    keep=[p for p in a.evidence.glob("**/*") if p.is_file() and p.name!="artifact_sha256.csv"
          and "__pycache__" not in p.parts and p.suffix not in (".sqlite",".nsys-rep")
          and not p.name.endswith("_intervals.csv")]
    external=[p for p in a.external.glob("*.json.gz") if p.is_file()]
    external+=list(a.external.glob("*.nsys-rep"))+list(a.external.glob("*.sqlite"))
    external+=list(a.evidence.glob("**/*.nsys-rep"))
    for p in a.external.glob("workloads/**/*.json"):
        external.append(p)
    files=[dict(scope="repository",path=str(p.relative_to(a.evidence)),bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(keep)]
    files += [dict(scope="external_not_committed",path=str(p),bytes=p.stat().st_size,sha256=sha(p))
              for p in sorted(external)]
    csv_rows(a.evidence/"artifact_sha256.csv",files)
    print(f"{len(rows)} served GPU reservations; {sum(r['reservation_s'] for r in rows)/3600:.3f} GPU h; "
          f"{len(files)} artifact hashes")
    print(f"Serve ledger times: {start} to {stop}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--external",type=Path,required=True)
    collect(p.parse_args())


if __name__=="__main__":
    main()
