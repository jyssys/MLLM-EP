"""Execute a frozen list of native H200 cohorts with one GPU lease at a time."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


WIDTH = {"ar": 0, "eagle3": 3, "dflash": 15}


def build(trial, script):
    mode = trial.get("mode", "dp")
    devices = trial["devices"]
    method = trial["method"]
    command = ["bash", str(script), trial["name"], devices, mode, method, str(WIDTH[method]),
               str(trial.get("target_cap", 8192)), "--limit", str(trial["n"]), "--warm", str(trial.get("warm", 4))]
    if mode == "dp":
        command += ["--replicas", str(len(devices.split(",")))]
    if trial.get("mixed"):
        command += ["--mixed-chunk-cap", str(trial["mixed"])]
    if trial.get("observe"):
        command += ["--phase-pressure"]
    cohorts = []
    for case, file, qps, natural in trial["cases"]:
        path = Path(file).resolve(strict=True)
        command += ["--case", f"{case}:{path}:{qps}"]
        if natural:
            command += ["--natural-case", case]
        cohorts.append({"case": case, "path": str(path), "sha256": sha256(path.read_bytes()).hexdigest(),
                        "qps": qps, "natural": natural})
    command.extend(trial.get("options", []))
    return command, cohorts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    trials = json.loads(args.plan.read_text())
    root = args.root.resolve(strict=True)
    script = Path(__file__).with_name("run.sh").resolve()
    env = os.environ | {"PHASE_RUN_ROOT": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
    with (root / f"{args.plan.stem}-receipts.jsonl").open("a", buffering=1) as ledger:
        def record(**values):
            row = {"time": datetime.now().astimezone().isoformat()} | values
            ledger.write(json.dumps(row) + "\n")

        for trial in trials:
            cmd, cohorts = build(trial, script)
            record(event="launch", name=trial["name"], command=cmd, cohorts=cohorts)
            rc = subprocess.run(cmd, env=env, check=False).returncode
            record(event="return", name=trial["name"], exit_code=rc)


if __name__ == "__main__":
    main()
