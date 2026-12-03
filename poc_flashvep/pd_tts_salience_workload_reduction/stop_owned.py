"""Stop a controller owned by this campaign, then wait for its closed receipt."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

MODULE="poc_flashvep.pd_tts_salience_workload_reduction.serve"


def stop(folder):
    if (folder/"closed.json").is_file():
        return
    pid=json.loads((folder/"launch.json").read_text())["controller"]
    proc=Path("/proc",str(pid))
    words=(proc/"cmdline").read_bytes().decode().split("\0")
    if proc.stat().st_uid!=os.getuid() or MODULE not in words or "--output" not in words:
        raise RuntimeError("Refuse to stop a process outside the experiment")
    working=(proc/"cwd").resolve()
    exact=(working / words[words.index("--output")+1]).resolve()
    artifact_root=Path(__file__).resolve().parent/"evidence"
    if exact!=folder.resolve() or not exact.is_relative_to(artifact_root) or exact.parent.name!="serve":
        raise RuntimeError("Refuse to stop a different experiment")
    os.kill(pid,signal.SIGTERM)
    for _ in range(90):
        if (folder/"closed.json").is_file():
            return
        time.sleep(.5)
    raise TimeoutError("Controller did not acknowledge shutdown. No escalation.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    stop(p.parse_args().folder)
