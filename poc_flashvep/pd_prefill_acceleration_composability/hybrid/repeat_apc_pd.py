"""Repeat native hybrid PD APC on independent server starts."""

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen


def wait_for_both(process, urls, seconds):
    end = time.monotonic() + seconds
    pending = set(urls)
    while pending and time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError(f"Server pair exited with status {process.returncode}")
        for url in list(pending):
            try:
                with urlopen(f"{url}/health", timeout=.5) as response:
                    if response.status == 200:
                        pending.remove(url)
            except OSError:
                pass
        if pending:
            time.sleep(1)
    if pending:
        raise TimeoutError(f"Failed readiness: {pending}")


def one_restart(args, label, apc):
    stem = args.output / label
    cmd = [str(args.engine_python), "-B", "-m", f"{__package__}.servers",
           "--python", str(args.engine_python), "--model", str(args.model), "--cache-root", str(args.cache_root),
           "--arm", "pd", "--gpus", args.gpus, "--output", str(stem), "--port", str(args.port),
           "--side-port", str(args.side_port)]
    if apc:
        cmd.append("--apc")
    urls = [f"http://127.0.0.1:{args.port + i}" for i in range(2)]
    with stem.with_suffix(".launcher.log").open("x") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for_both(process, urls, 385)
            log.flush()
            print(f"READY independent start {label}: {process.pid}", flush=True)
            bench = [sys.executable, "-B", "-m", "poc_flashvep.pd_prefill_acceleration_composability.benchmark", "--model", "qwen35_9b",
                     "--manifest", str(args.manifest), "--prefill", urls[0], "--decode", urls[1],
                     "--timeout", "35", "--output", str(stem / "apc16k_reuse.json")]
            subprocess.run(bench, check=True, stdout=log, stderr=subprocess.STDOUT)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=40)
    print(f"CLOSED independent start {label}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-python", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--port", type=int, default=29610)
    parser.add_argument("--side-port", type=int, default=29670)
    parser.add_argument("--pair", type=int, choices=(2,3), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    order = (True, False) if args.pair == 2 else (False, True)
    for apc in order:
        one_restart(args, f"pair{args.pair}_{'on' if apc else 'off'}", apc)


if __name__ == "__main__":
    main()
