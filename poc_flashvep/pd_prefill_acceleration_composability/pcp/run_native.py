#!/usr/bin/env python3
"""Run one four-GPU native MLA deployment and its matched HTTP manifests."""
import argparse
from contextlib import ExitStack
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


WORKLOAD_NAME = "deepseek-v2-lite-chat"
MODEL_REVISION = "85864749cd611b4353ce1decdb286193298f64c7"
MODEL_CONFIG_SHA256 = "f346286b0f1c8b044252fd54cb4fa78b9fab6472a6e8bebb9edfe03d414ea03d"
HERE = Path(__file__).resolve().parent
ARMS = {
    "A0": [("agg", [0], 1, 1), ("agg", [1], 1, 1), ("agg", [2], 1, 1), ("agg", [3], 1, 1)],
    "A1": [("agg", [0, 1], 1, 2), ("agg", [2, 3], 1, 2)],
    "P0": [("p", [0], 1, 1), ("p", [1], 1, 1), ("d", [2], 1, 1), ("d", [3], 1, 1)],
    "P1": [("p", [0, 1], 1, 2), ("d", [2], 1, 1), ("d", [3], 1, 1)],
    "P_TP2": [("p", [0, 1], 2, 1), ("d", [2], 1, 1), ("d", [3], 1, 1)],
}


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def package_versions():
    result = {}
    for package in ("vllm", "torch", "torchcodec", "triton", "nixl", "nixl-cu12", "transformers", "aiohttp"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def nvidia(query):
    output = subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True)
    return [list(map(str.strip, row.split(","))) for row in output.splitlines() if row.strip()]


def available(gpu_ids):
    selected = {index: (uuid, int(used)) for index, uuid, used in nvidia("--query-gpu=index,uuid,memory.used")
                if index in gpu_ids}
    if set(selected) != set(gpu_ids):
        raise RuntimeError("GPU lease does not match the visible hardware")
    occupied = nvidia("--query-compute-apps=gpu_uuid,pid")
    if any(used > 128 for _, used in selected.values()) or any(
            uuid in {item[0] for item in selected.values()} for uuid, _ in occupied):
        raise RuntimeError("Leased GPU already in use. No process terminated.")
    return {index: selected[index][0] for index in gpu_ids}


def server_plan(args):
    plan = []
    for index, (role, relative, tp, pcp) in enumerate(ARMS[args.arm]):
        name = f"{role}{index}"
        port = args.port + index
        sideport = args.port + 50 + index
        gpus = [args.gpus[r] for r in relative]
        command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(args.model),
                   "--host", "127.0.0.1", "--port", str(port), "--served-model-name", WORKLOAD_NAME,
                   "--dtype", "bfloat16", "--trust-remote-code", "--no-enable-prefix-caching", "--enable-chunked-prefill",
                   "--tensor-parallel-size", str(tp), "--prefill-context-parallel-size", str(pcp),
                   "--max-model-len", str(args.max_model_len), "--max-num-batched-tokens", str(args.batch_tokens),
                   "--max-num-seqs", str(args.max_sequences), "--kv-cache-memory-bytes", str(args.cache_gib << 30),
                   "--compilation-config", json.dumps({"cudagraph_mode": args.graph})]
        if args.backend:
            command.extend(["--attention-backend", args.backend])
        if role != "agg":
            config = {"kv_connector": "NixlConnector", "kv_role": "kv_producer" if role == "p" else "kv_consumer",
                      "kv_load_failure_policy": "fail"}
            if args.ack_control and role == "p":
                config["kv_connector_module_path"] = "poc_flashvep.pd_prefill_acceleration_composability.pcp.nixl_ack_control"
            command.extend(["--kv-transfer-config", json.dumps(config, sort_keys=True)])
        env = {"CUDA_VISIBLE_DEVICES": ",".join(gpus), "VLLM_USE_V2_MODEL_RUNNER": "1", "OMP_NUM_THREADS": "2",
               "TORCHINDUCTOR_COMPILE_THREADS": "2", "MAX_JOBS": "2", "VLLM_CACHE_ROOT": str(args.cache_root),
               "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "VLLM_NIXL_SIDE_CHANNEL_HOST": "127.0.0.1",
               "VLLM_NIXL_SIDE_CHANNEL_PORT": str(sideport), "VLLM_LOGGING_LEVEL": "INFO"}
        if args.moe_compute_padding:
            env["VLLM_MOE_SKIP_PADDING"] = "0"
        if args.ack_audit and role == "p":
            env["COMPOSABILITY_PCP_ACK_AUDIT"] = "1"
        if args.block_size:
            command.extend(["--block-size", str(args.block_size)])
        plan.append(dict(name=name, role=role, tp=tp, pcp=pcp, gpus=gpus, http=f"http://127.0.0.1:{port}",
                         sideport=sideport, command=command, env=env))
    return plan


def ready(processes, deadline):
    pending = dict(processes)
    while pending and time.monotonic() < deadline:
        for url, child in list(pending.items()):
            if child.poll() is not None:
                raise RuntimeError(f"{url}: startup failed (exit {child.returncode})")
            try:
                with urllib.request.urlopen(url + "/health", timeout=0.5) as response:
                    if response.status == 200:
                        del pending[url]
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
        if pending:
            time.sleep(1)
    if pending:
        raise TimeoutError(f"Startup exceeded the bounded timeout: {list(pending)}")


def stop(children):
    # Each group ID is the PID of a server created with start_new_session here.
    for child in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    end = time.monotonic() + 20
    for child in children:
        try:
            child.wait(timeout=max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--gpus", default="4,5,6,7")
    parser.add_argument("--port", type=int, default=17400)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", action="append", type=Path, default=[])
    parser.add_argument("--logprobs-manifest", type=Path, help="Run a separate sequential output diagnostic at the end")
    parser.add_argument("--nvlink", action="store_true", help="Snapshot physical link counters around each whole client run")
    parser.add_argument("--max-model-len", type=int, default=33024)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--max-sequences", type=int, default=128)
    parser.add_argument("--cache-gib", type=int, default=12)
    parser.add_argument("--block-size", type=int, choices=(16, 32, 64, 128))
    parser.add_argument("--cache-root", type=Path, default=Path(sys.prefix) / "vllm-cache")
    parser.add_argument("--startup-seconds", type=int, default=300)
    parser.add_argument("--graph", choices=("FULL_AND_PIECEWISE", "PIECEWISE", "NONE"), default="FULL_AND_PIECEWISE")
    parser.add_argument("--backend")
    parser.add_argument("--moe-compute-padding", action="store_true",
                        help="Disable the native MoE skip-padding optimization in every arm server")
    parser.add_argument("--ack-control", action="store_true", help="Use the scoped PCP2 producer ACK-count fix")
    parser.add_argument("--ack-audit", action="store_true", help="Check outstanding P blocks during a correctness run")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.gpus = args.gpus.split(",")
    if len(args.gpus) != 4 or len(set(args.gpus)) != 4 or not set(args.gpus) <= set(map(str, range(8))):
        parser.error("lease exactly four distinct physical GPUs from 0 through 7")
    if (args.ack_control and args.arm != "P1") or (args.ack_audit and not args.ack_control):
        parser.error("ACK correction applies only to P1. The audit requires the correction.")
    plan = server_plan(args)
    if args.plan_only:
        print(json.dumps(plan, indent=2))
        return
    if not (args.manifest or args.logprobs_manifest) or not args.model.is_dir():
        parser.error("run requires the pinned model directory and at least one frozen manifest")
    model_config_sha = digest(args.model / "config.json")
    if model_config_sha != MODEL_CONFIG_SHA256:
        parser.error("model config does not match the pinned checkpoint")
    if args.nvlink:
        sys.path.insert(0, str(HERE.parents[2]))
        from poc_flashvep.pd_prefill_acceleration_composability import nvlink
    gpu_uuids = available(args.gpus)
    for server in plan:
        server["env"]["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_uuids[gpu] for gpu in server["gpus"])
    args.output.mkdir(parents=True, exist_ok=False)
    checkout = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True)
    save(args.output / "plan.json", {
        "servers": plan, "gpu_uuids": gpu_uuids, "start_epoch": time.time(), "packages": package_versions(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "driver_gpu": [row for row in nvidia("--query-gpu=index,name,driver_version,memory.total")
                       if row[0] in args.gpus],
        "model_revision": MODEL_REVISION, "model_config_sha256": model_config_sha,
        "source_head": checkout.stdout.strip() if checkout.returncode == 0 else None,
        "launcher_sha256": digest(Path(__file__)), "benchmark_sha256": digest(HERE.parent / "benchmark.py"),
        "ack_control_sha256": digest(HERE / "nixl_ack_control.py") if args.ack_control else None,
        "manifests": [{"path": str(path), "sha256": digest(path)} for path in args.manifest],
        "diagnostic_manifest": {"path": str(args.logprobs_manifest), "sha256": digest(args.logprobs_manifest)}
        if args.logprobs_manifest else None,
    })
    started = time.monotonic()
    processes = {}
    try:
        with ExitStack() as stack:
            for server in plan:
                log = stack.enter_context((args.output / (server["name"] + ".log")).open("xb"))
                launch_env = os.environ | {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
                child = subprocess.Popen(server["command"], env=launch_env | server["env"],
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                processes[server["http"]] = child
            save(args.output / "owned_processes.json", {url: child.pid for url, child in processes.items()})
            ready(processes, started + args.startup_seconds)
            print(args.arm, "ready", round(time.monotonic() - started, 1), flush=True)
            endpoints = {role: ",".join(item["http"] for item in plan if item["role"] == role)
                         for role in ("agg", "p", "d")}
            route = ["--agg", endpoints["agg"]] if endpoints["agg"] else ["--prefill", endpoints["p"], "--decode", endpoints["d"]]
            for index, manifest in enumerate(args.manifest):
                command = [sys.executable, str(HERE.parent / "benchmark.py"), "--model", WORKLOAD_NAME,
                           "--manifest", str(manifest), "--output", str(args.output / f"online{index}.json"), *route]
                before_link = nvlink.snapshot(list(gpu_uuids.values())) if args.nvlink else None
                try:
                    subprocess.run(command, env=os.environ | {"CUDA_VISIBLE_DEVICES": ""}, check=True)
                finally:
                    if args.nvlink:
                        after_link = nvlink.snapshot(list(gpu_uuids.values()))
                        save(args.output / f"online{index}.nvlink.json", {
                            "scope": "Whole client process: warmup, measured cohort, and drain. Includes all device payload.",
                            "before": before_link, "after": after_link, "delta": nvlink.delta(before_link, after_link),
                        })
            if args.logprobs_manifest:
                diagnostic = [sys.executable, str(HERE / "inspect_logprobs.py"), "--model", WORKLOAD_NAME,
                              "--manifest", str(args.logprobs_manifest), "--output", str(args.output / "diagnostic_logprobs.json"), *route]
                subprocess.run(diagnostic, env=os.environ | {"CUDA_VISIBLE_DEVICES": ""}, check=True)
    finally:
        stop(list(processes.values()))
        save(args.output / "cleanup.json", {"exit_codes": {url: child.returncode for url, child in processes.items()},
                                           "leased_seconds": round(time.monotonic() - started, 3),
                                           "post_gpu_compute": nvidia("--query-compute-apps=gpu_uuid,pid")})


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
