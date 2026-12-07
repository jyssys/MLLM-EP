"""Sample shared host and GPU resources until the study restores its burners."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep, time


def smi(*args):
    return subprocess.run(["nvidia-smi", *args], text=True, timeout=8, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def table(*args):
    return [[s.strip() for s in row] for row in csv.reader(smi(*args).splitlines())]


def link_counters():
    start = time()
    uid = None
    data = {}
    for line in smi("nvlink", "-gt", "d").splitlines():
        if found := re.search(r"\(UUID: (GPU-[^ )]+)\)", line):
            uid = found[1]
            data[uid] = {}
        elif uid and (found := re.search(r"Link\s+(\d+): Data (Tx|Rx): (\d+) KiB", line)):
            data[uid].setdefault(found[1], {})[found[2].lower() + "_kib"] = int(found[3])
    clean = {uid:{n:v for n,v in links.items() if set(v)=={"tx_kib","rx_kib"}}
             for uid,links in data.items()}
    return dict(time=(start+time())*.5, per_link=clean)


def snapshot(nvlink_every, i):
    rec = dict(epoch=time(), load_average=os.getloadavg(), gpu=[], compute_apps=[], nvlink=None)
    try:
        rec["gpu"] = table("--query-gpu=index,uuid,memory.used,utilization.gpu,utilization.memory,power.draw",
                           "--format=csv,noheader,nounits")
        rec["compute_apps"] = table("--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                   "--format=csv,noheader,nounits")
        if i%nvlink_every == 0:
            rec["nvlink"] = link_counters()
    except (OSError, subprocess.SubprocessError) as error:
        rec["error"] = type(error).__name__
    mem = Path("/proc/meminfo").read_text().splitlines()
    rec["host_memory_kib"] = {x.split(":")[0]:int(x.split()[1]) for x in mem
                              if x.startswith(("MemTotal:","MemAvailable:"))}
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--period", type=int, default=20)
    p.add_argument("--nvlink-every", type=int, default=3)
    p.add_argument("--hours", type=float, default=20.25)
    p.add_argument("--detach", action="store_true")
    a = p.parse_args()
    if not 5 <= a.period <= 55 or a.nvlink_every < 1 or a.hours <= 0:
        p.error("Use an explicit positive observation horizon and a 5–55 second sample period.")
    dest = a.root / "resource_watch.jsonl"
    if a.detach:
        if dest.exists() or (a.root/"resource_watch_receipt.json").exists():
            p.error("Use a new monitor destination.")
        cmd = [sys.executable, "-B", "-m", __spec__.name, "--root", str(a.root),
               "--period", str(a.period), "--nvlink-every", str(a.nvlink_every), "--hours", str(a.hours)]
        with (a.root/"resource_watch.log").open("xb") as f:
            job = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
        with (a.root/"resource_watch_receipt.json").open("x") as f:
            json.dump(dict(pid=job.pid, command=cmd, started_epoch=time()), f, indent=2)
        print(f"Detached resource sampler PID {job.pid}",flush=True)
        return
    stop = a.root / "restore_ready.json"
    deadline = monotonic() + a.hours*3600
    count = 0
    with dest.open("x") as f:
        while monotonic()<deadline and not stop.exists():
            begin = monotonic()
            f.write(json.dumps(snapshot(a.nvlink_every,count))+"\n")
            f.flush()
            count += 1
            sleep(max(.1,a.period-(monotonic()-begin)))
    with (a.root/"resource_watch_closed.json").open("x") as f:
        json.dump(dict(samples=count, ended_epoch=time(), restore_marker=stop.exists()), f)


if __name__ == "__main__":
    main()
