"""Run a process-owned pair of vLLM TP1 replicas for Track A."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen


def command(args, port, role):
    enable_apc = args.apc or (args.d_apc and role == "kv_consumer")
    max_seqs = args.d_max_seqs if args.d_max_seqs is not None and role == "kv_consumer" else args.max_seqs
    cmd = [str(args.python), "-B", "-m", "vllm.entrypoints.openai.api_server", "--host", "127.0.0.1",
           "--port", str(port), "--model", str(args.model), "--served-model-name", "qwen35_9b",
           "--dtype", "bfloat16", "--tensor-parallel-size", "1", "--language-model-only",
           "--max-model-len", str(args.max_length), "--max-num-batched-tokens", str(args.batch_tokens),
           "--max-num-seqs", str(max_seqs), "--gpu-memory-utilization", "0.75",
           "--enable-prefix-caching" if enable_apc else "--no-enable-prefix-caching"]
    if args.eager:
        cmd.append("--enforce-eager")
    if args.kv_bytes:
        cmd.extend(["--kv-cache-memory-bytes", str(args.kv_bytes)])
    if role != "agg":
        cmd.extend(["--kv-transfer-config", json.dumps(dict(kv_connector="NixlConnector", kv_role=role,
                    kv_load_failure_policy="fail"), separators=(",", ":"))])
    return cmd


def terminate(owned):
    for proc in owned:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    for proc in owned:
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)


def launch(args):
    gpus = args.gpus.split(",")
    if len(gpus) != 2 or any(not gpu.isdecimal() for gpu in gpus) or len(set(gpus)) != 2:
        raise ValueError("Exactly two distinct physical GPU indices are required")
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used",
                                         "--format=csv,noheader,nounits"], text=True)
    devices = {s[0]: s[1:] for line in inventory.splitlines() if (s := [v.strip() for v in line.split(",")])}
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                    "--format=csv,noheader"], text=True)
    if any(devices[gpu][0] in busy or int(devices[gpu][1]) > 16 for gpu in gpus):
        raise RuntimeError("The approved device pair is occupied. This launcher does not stop existing jobs.")
    args.output.mkdir(parents=True, exist_ok=False)
    owned = []
    configs = []
    roles = ["kv_producer", "kv_consumer"] if args.arm == "pd" else ["agg", "agg"]

    def stop(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        for n, (gpu, role) in enumerate(zip(gpus, roles, strict=True)):
            port = args.port + n
            cmd = command(args, port, role)
            env = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
                       VLLM_NIXL_SIDE_CHANNEL_PORT=str(args.side_port + n), VLLM_ENABLE_V1_MULTIPROCESSING="1",
                       UCX_TLS="cuda_ipc,cuda_copy,tcp,sm,self", OMP_NUM_THREADS="4",
                       VLLM_SSM_CONV_STATE_LAYOUT="DS", VLLM_KV_CACHE_LAYOUT="HND",
                       PATH=f"{args.python.parent}{os.pathsep}{os.environ['PATH']}")
            if args.cache_root:
                env["VLLM_CACHE_ROOT"] = str(args.cache_root)
            with (args.output / f"rank{n}.log").open("x") as logs:
                proc = subprocess.Popen(cmd, env={**os.environ, **env}, stdout=logs, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            owned.append(proc)
            configs.append(dict(gpu=gpu, uuid=devices[gpu][0], role=role, pid=proc.pid, port=port, cmd=cmd, env=env))
        (args.output / "launch.json").write_text(json.dumps(configs, indent=2) + "\n")
        start = time.monotonic()
        ready = set()
        while len(ready) < 2:
            if time.monotonic() - start > args.start_timeout:
                raise TimeoutError("Server startup timeout")
            for proc, config in zip(owned, configs, strict=True):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server {proc.pid} exit status {proc.returncode}")
                port = config["port"]
                if port not in ready:
                    try:
                        with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                            if response.status == 200:
                                ready.add(port)
                    except OSError:
                        pass
            time.sleep(1)
        print(f"READY {args.arm} {','.join(map(str,sorted(ready)))}", flush=True)
        while all(proc.poll() is None for proc in owned):
            time.sleep(1)
        raise RuntimeError("A server stopped")
    except KeyboardInterrupt:
        print("STOP Track A pair", flush=True)
    finally:
        terminate(owned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("agg", "pd"))
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--port", type=int, default=29610)
    parser.add_argument("--side-port", type=int, default=29670)
    parser.add_argument("--max-length", type=int, default=33792)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--max-seqs", type=int, default=32)
    parser.add_argument("--d-max-seqs", type=int, help="Change only D's scheduler request cap")
    parser.add_argument("--kv-bytes", type=int, default=8 * 1024**3)
    parser.add_argument("--start-timeout", type=float, default=480)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--apc", action="store_true")
    parser.add_argument("--d-apc", action="store_true", help="Enable APC only on D, for a mixed-policy native PD diagnostic")
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args()
    if args.d_apc and (args.arm != "pd" or args.apc):
        parser.error("--d-apc requires --arm pd and no --apc")
    if args.d_max_seqs is not None and (args.arm != "pd" or args.d_max_seqs <= 0):
        parser.error("--d-max-seqs requires positive value and --arm pd")
    launch(args)


if __name__ == "__main__":
    main()
