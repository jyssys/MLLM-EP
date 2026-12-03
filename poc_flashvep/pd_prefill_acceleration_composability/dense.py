"""Run native two-GPU dense control arms on an already released GPU pair."""

import argparse
from contextlib import contextmanager
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import urllib.request

from .nvlink import delta as link_delta, snapshot as link_snapshot


# Tag, architecture, APC on P and D (or Agg replicas), P/Agg and D FlashAttention versions.
ARMS = {
    "A0": ("agg", False, False, 3, 3),
    "A1": ("agg", True, True, 3, 3),
    "P0": ("pd", False, False, 3, 3),
    "P1": ("pd", True, True, 3, 3),
    "Pcache": ("pd", True, False, 3, 3),
    "Dcache": ("pd", False, True, 3, 3),
    "PB0": ("pd", False, False, 3, 3),
    "PB1": ("pd", True, True, 3, 3),
    "EA0": ("agg", False, False, 2, 3),
    "EA1": ("agg", False, False, 3, 3),
    "EP0": ("pd", False, False, 2, 3),
    "EP1": ("pd", False, False, 3, 3),
    "EFA": ("agg", False, False, 3, 3),
    "EFP": ("pd", False, False, 3, 3),
}
MODULE = "poc_flashvep.pd_prefill_acceleration_composability.benchmark"


def query_gpu(kind, columns):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={columns}", "--format=csv,noheader,nounits"], text=True)
    return [[value.strip() for value in row] for row in csv.reader(output.splitlines()) if row]


def available(devices):
    gpu = {int(idx): (uuid, int(mem)) for idx, uuid, mem in
           query_gpu("gpu", "index,uuid,memory.used")}
    pids = {uuid for uuid, _ in query_gpu("compute-apps", "gpu_uuid,pid")}
    for number in devices:
        uuid, mem = gpu[number]
        if uuid in pids or mem > 64:
            raise RuntimeError(f"GPU {number} is not released: {mem} MiB")
    return [gpu[number][0] for number in devices]


def check_ports(ports):
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))


def save_new(path, result):
    with path.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


def source_hashes():
    paths = [Path(__file__).with_name(name) for name in ("dense.py", "benchmark.py", "nvlink.py")]
    result = {}
    for path in paths:
        with path.open("rb") as source:
            result[path.name] = file_digest(source, "sha256").hexdigest()
    return result


def service_command(args, port, role, apc, version, use_flashinfer):
    attention = ({"backend": "FLASHINFER"} if use_flashinfer else
                 {"backend": "FLASH_ATTN", "flash_attn_version": version})
    cmd = [str(args.python), "-B", "-m", "vllm.entrypoints.openai.api_server",
           "--model", str(args.model), "--served-model-name", "poc-dense", "--host", "127.0.0.1",
           "--port", str(port), "--dtype", "bfloat16", "--tensor-parallel-size", "1",
           "--max-model-len", str(args.max_context), "--block-size", str(args.block_size),
           "--kv-cache-memory-bytes", str(args.kv_gib * 1024**3),
           "--max-num-batched-tokens", str(args.batch_tokens), "--max-num-seqs", str(args.seqs),
           "--attention-config", json.dumps(attention),
           "--enable-prefix-caching" if apc else "--no-enable-prefix-caching",
           "--enable-prompt-tokens-details", "--generation-config", "vllm"]
    if role in ("p", "d"):
        config = {"kv_connector": "NixlConnector", "kv_role": "kv_producer" if role == "p" else "kv_consumer",
                  "kv_load_failure_policy": "fail"}
        cmd += ["--kv-transfer-config", json.dumps(config)]
    return cmd


def launch_path(python):
    # FlashInfer JIT launches Ninja as a subprocess, not as a Python module.
    return os.pathsep.join((str(python.absolute().parent), os.environ.get("PATH", os.defpath)))


def ready(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=1) as reply:
            return reply.status == 200
    except (OSError, ValueError):
        return False


def sessions(devices, pids):
    lookup = {}
    for uuid, pid in query_gpu("compute-apps", "gpu_uuid,pid"):
        if uuid not in devices:
            continue
        owner = os.getsid(int(pid))
        if owner not in pids:
            raise RuntimeError(f"Unrelated GPU process on experiment device {uuid}, PID {pid}")
        lookup[uuid] = {"gpu_pid": int(pid), "server_session": owner}
    if set(lookup) != set(devices):
        raise RuntimeError("Native processes are not resident on both physical devices")
    return lookup


def close(owned):
    for process in owned:
        if process.poll() is None and os.getsid(process.pid) == process.pid:
            os.killpg(process.pid, signal.SIGTERM)
    for process in owned:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if os.getsid(process.pid) == process.pid:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


@contextmanager
def boot(args, arm, folder, base_port):
    architecture, first_apc, second_apc, first_version, second_version = ARMS[arm]
    roles = ["agg", "agg"] if architecture == "agg" else ["p", "d"]
    if architecture == "agg":
        second_version = first_version
    ports = [base_port, base_port + 1]
    side_ports = [base_port + 100, base_port + 101]
    check_ports(ports + side_ports)
    devices = available(args.gpus)
    urls = [f"http://127.0.0.1:{item}" for item in ports]
    owned, details = [], []
    try:
        for lane, role in enumerate(roles):
            apc = [first_apc, second_apc][lane]
            version = [first_version, second_version][lane]
            use_flashinfer = arm in ("EFA", "EFP")
            cmd = service_command(args, ports[lane], role, apc, version, use_flashinfer)
            extra = {
                "CUDA_VISIBLE_DEVICES": devices[lane], "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "VLLM_NIXL_SIDE_CHANNEL_PORT": str(side_ports[lane]), "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
                "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
                "PATH": launch_path(args.python),
                "VLLM_KV_CACHE_LAYOUT": "BLHNC" if arm in ("PB0", "PB1") else args.layout,
            }
            env = os.environ.copy()
            env.update(extra)
            with (folder / f"lane{lane}_{role}.log").open("xb") as log:
                process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
            owned.append(process)
            details.append({"cmd": cmd, "environment": extra, "pid": process.pid, "physical_index": args.gpus[lane],
                            "role": role, "attention_backend": "FLASHINFER" if use_flashinfer else "FLASH_ATTN",
                            "attention_flash_version": None if use_flashinfer else version, "prefix_cache": apc})
        save_new(folder / "launch.json", {"arm": arm, "roles": details, "host_epoch": time.time(),
                                         "source_sha256": args.source_sha256})
        deadline = time.monotonic() + args.start_timeout
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in owned):
                raise RuntimeError(f"Server exit codes before readiness: {[p.poll() for p in owned]}")
            if all(map(ready, urls)):
                session_receipt = sessions(devices, [p.pid for p in owned])
                save_new(folder / "gpu_receipt.json", session_receipt)
                endpoint_args = ["--agg", ",".join(urls)] if architecture == "agg" else [
                    "--prefill", urls[0], "--decode", urls[1]
                ]
                yield endpoint_args, devices
                return
            time.sleep(1)
        raise TimeoutError("Native serving readiness deadline")
    finally:
        close(owned)


def main():
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument("--python", type=Path, required=True)
    argp.add_argument("--model", type=Path, required=True)
    argp.add_argument("--gpus", type=int, nargs=2, required=True)
    argp.add_argument("--port", type=int, default=29710)
    argp.add_argument("--output-dir", type=Path, required=True)
    argp.add_argument("--manifest", action="append", type=Path, required=True)
    argp.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    argp.add_argument("--kv-gib", type=int, default=24)
    argp.add_argument("--block-size", type=int, default=16)
    argp.add_argument("--layout", default="HND", choices=("HND", "BLHNC"))
    argp.add_argument("--batch-tokens", type=int, default=8192)
    argp.add_argument("--seqs", type=int, default=64)
    argp.add_argument("--max-context", type=int, default=40960)
    argp.add_argument("--start-timeout", type=int, default=250)
    args = argp.parse_args()
    if len(set(args.gpus)) != 2 or len(set(args.arms)) != len(args.arms):
        argp.error("Use two distinct GPUs and distinct arms")
    if not shutil.which("ninja", path=launch_path(args.python)):
        argp.error("Ninja required for native FlashInfer JIT was not found in the launcher PATH")
    args.source_sha256 = source_hashes()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    failed = []
    for index, arm in enumerate(args.arms):
        folder = args.output_dir / arm
        folder.mkdir()
        try:
            print("ARM_START", arm, flush=True)
            with boot(args, arm, folder, args.port + index * 2) as (urls, devices):
                for manifest in args.manifest:
                    cmd = [str(args.python), "-B", "-m", MODULE, "--manifest", str(manifest),
                           "--model", "poc-dense", "--output", str(folder / f"{manifest.stem}.json"), *urls]
                    # Preserve raw failure receipts. Different cells remain independent.
                    before = link_snapshot(devices)
                    started = subprocess.run(cmd, check=False)
                    after = link_snapshot(devices)
                    save_new(folder / f"{manifest.stem}.nvlink.json", {
                        "scope": "Link payload counters include warm-ups, measured cohort and drain.",
                        "before": before, "after": after, "delta_kib": link_delta(before, after),
                    })
                    if started.returncode:
                        failed.append({"arm": arm, "manifest": manifest.name, "exit": started.returncode})
            print("ARM_CLOSED", arm, flush=True)
        except Exception as exc:
            failed.append({"arm": arm, "error": f"{type(exc).__name__}: {exc}"})
            print("ARM_FAILED", failed[-1], flush=True)
    save_new(args.output_dir / "runner_receipt.json", {"arms": args.arms, "failed": failed})


if __name__ == "__main__":
    main()
