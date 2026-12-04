"""Run the pinned native vLLM comparator in a new evidence directory."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from ..pd_tts_salience_workload_reduction.serve import sha, write

BASE = "poc_flashvep.pd_tts_salience_workload_reduction"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--calibration",type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--group", default="4,5")
    p.add_argument("--port", type=int, default=32400)
    p.add_argument("--agg", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--natural", action="store_true")
    p.add_argument("--scales", type=float, nargs="+", default=[2, 1, .5])
    p.add_argument("--fixed", type=int, default=16)
    p.add_argument("--kv-gib",type=int,default=24)
    p.add_argument("--seqs",type=int,default=64)
    p.add_argument("--quality-arm", nargs=2, action="append", default=[], metavar=("NAME","MANIFEST"))
    a = p.parse_args()
    if a.profile and a.agg:
        p.error("This capture is for P+D roles.")
    if a.calibration:
        recovery=json.loads(a.calibration.read_text())["rows"]
        evaluation=json.loads(a.manifest.read_text())["rows"][:a.count]
        for key in ("id","prompt_sha256","context_sha256"):
            if {r[key] for r in recovery if key in r}&{r[key] for r in evaluation if key in r}:
                p.error(f"Calibration and evaluation overlap on {key}.")
    a.out.mkdir(parents=True, exist_ok=False)
    folder = a.out / "server"
    ready = folder / "ready.json"
    python = sys.executable
    cmd = [python, "-B", "-m", f"{BASE}.serve", "--python", python, "--model", a.model,
           "--groups", a.group, "--prefill", "0" if a.agg else "1", "--port", str(a.port),
           "--context", "40960", "--block", "128", "--kv-gib", str(a.kv_gib), "--seqs", str(a.seqs),
           "--output", str(folder)]
    if a.profile:
        cmd = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
               "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--cuda-graph-trace=graph",
               "-o", str(a.out / "capture"), *cmd, "--profile", "external"]
    start = time.time()
    logs = a.out / "controller.log"
    exits = {}
    with logs.open("xb") as stream:
        worker = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 480
        while not ready.exists():
            if worker.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Server failed readiness: {logs}")
            time.sleep(.5)
        lanes = json.loads(ready.read_text())["lanes"]

        def rpc(route):
            for lane in lanes:
                with urlopen(Request(lane["url"] + route, data=b"", method="POST"), timeout=30):
                    pass

        def run(label, scale, count, warmups, fixed, manifest=None):
            cmd = [python, "-B", "-m", f"{BASE}.bench", "--ready", str(ready),
                   "--manifest", str(manifest or a.manifest), "--out", str(a.out/f"{label}.json.gz"),
                   "--rate-scale", str(scale), "--count", str(count), "--warmups", str(warmups),
                   "--fixed", str(fixed)]
            exits[label] = subprocess.run(cmd, check=False).returncode
            if exits[label]:
                raise RuntimeError(f"Serving benchmark failed: {label}")

        if a.quality_arm:
            run("quality_full", .45, a.count, 1, 0)
            for label, path in a.quality_arm:
                run("quality_"+label, .45, a.count, 1, 0, path)
        elif a.profile:
            run("warm", 1, 12, 1, a.fixed)
            run("clean1", 1, a.count, 0, a.fixed)
            rpc("/start_profile")
            try:
                run("profile", 1, a.count, 0, a.fixed)
            finally:
                rpc("/stop_profile")
            run("clean2", 1, a.count, 0, a.fixed)
        else:
            warmups=0 if a.calibration else 1
            if a.calibration:
                run("calibration_warm",.15,8,0,a.fixed,a.calibration)
            for scale in a.scales:
                run(f"fixed{a.fixed}_scale{scale:g}", scale, a.count, warmups, a.fixed)
            if a.natural:
                run("natural", 1, a.count, warmups, 0)
    finally:
        if worker.poll() is None and not a.profile:
            # This is precisely the controller started above. It closes only its owned servers.
            worker.send_signal(signal.SIGTERM)
            worker.wait(timeout=25)
        elif worker.poll() is None:
            # Nsight controls the whole launched process tree. Signal our inner controller only.
            launch = folder/"launch.json"
            if not launch.exists():
                worker.terminate()
            else:
                import os
                pid = json.loads(launch.read_text())["controller"]
                from ..pd_tts_salience_workload_reduction.serve import profile_descendant
                if not profile_descendant(pid, worker.pid):
                    raise RuntimeError("Cannot prove Nsight controller ownership.")
                os.kill(pid, signal.SIGTERM)
            worker.wait(timeout=45)
        write(a.out/"receipt.json", dict(command=cmd, groups=a.group, manifest_sha256=sha(a.manifest),
                                         calibration_sha256=sha(a.calibration) if a.calibration else None,
                                         start_epoch=start, end_epoch=time.time(), exits=exits))


if __name__ == "__main__":
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    main()
