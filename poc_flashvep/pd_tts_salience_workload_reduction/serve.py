"""Start only process-owned vLLM replicas on already released GPUs."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

from ..pd_prefill_acceleration_composability.dense import available, check_ports, close, query_gpu


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def sha(path):
    with Path(path).open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def online(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=1) as result:
            return result.status == 200
    except OSError:
        return False


def profile_descendant(pid, root):
    """Use process ancestry when Nsight places its target in a separate session."""
    checked=set()
    while pid>1 and pid not in checked:
        if pid==root:
            return True
        checked.add(pid)
        try:
            fields=dict(line.split(":",1) for line in Path(f"/proc/{pid}/status").read_text().splitlines()
                        if ":" in line)
            if int(fields["Uid"].split()[0])!=os.getuid():
                return False
            pid=int(fields["PPid"])
        except (OSError,KeyError,ValueError):
            return False
    return False


def lane_command(args, port, devices, role):
    budget=args.d_kv_gib if role=="d" and args.d_kv_gib is not None else args.kv_gib
    command = [str(args.python), "-B", "-m", "vllm.entrypoints.openai.api_server",
               "--host", "127.0.0.1", "--port", str(port), "--model", str(args.model),
               "--served-model-name", "poc", "--dtype", "bfloat16", "--generation-config", "vllm",
               "--max-model-len", str(args.context), "--max-num-batched-tokens", str(args.batch_tokens),
               "--max-num-seqs", str(args.seqs), "--block-size", str(args.block),
               "--kv-cache-memory-bytes", str(budget * 1024**3),
               "--tensor-parallel-size", str(len(devices)),
               "--enable-prompt-tokens-details", "--attention-config",
               '{"backend":"FLASH_ATTN","flash_attn_version":3}',
               "--enable-prefix-caching" if args.apc else "--no-enable-prefix-caching"]
    if role in ("p", "d"):
        config = dict(kv_connector="NixlConnector", kv_role="kv_producer" if role=="p" else "kv_consumer",
                      kv_load_failure_policy="fail")
        command += ["--kv-transfer-config", json.dumps(config)]
    if args.profile:
        command += ["--profiler-config", '{"profiler":"cuda"}']
    return command


def launch(args):
    groups = [tuple(map(int, item.split("+"))) for item in args.groups.split(",")]
    numbers = [gpu for group in groups for gpu in group]
    if len(set(numbers)) != len(numbers) or not 0 <= args.prefill < len(groups):
        raise ValueError("GPU groups must not overlap. PD needs distinct P and D replicas.")
    devmap = dict(zip(numbers, available(numbers), strict=True))
    roles = ["agg"] * len(groups) if args.prefill == 0 else (
        ["p"] * args.prefill + ["d"] * (len(groups) - args.prefill))
    ports = [args.port+i for i in range(len(groups))]
    check_ports(ports + [p+100 for p in ports])
    args.output.mkdir(parents=True, exist_ok=False)
    launched, plan = [], []
    try:
        for number, (port, group, role) in enumerate(zip(ports, groups, roles, strict=True)):
            uuids = [devmap[i] for i in group]
            command = lane_command(args, port, group, role)
            if args.profile == role:
                command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                           "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                           "--cuda-graph-trace=node", "-o", str(args.output / f"lane{number}_{role}"),
                           *command]
            settings = dict(
                CUDA_VISIBLE_DEVICES=",".join(uuids), VLLM_WORKER_MULTIPROC_METHOD="spawn",
                VLLM_NIXL_SIDE_CHANNEL_PORT=str(port+100), VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
                VLLM_KV_CACHE_LAYOUT="HND", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                VLLM_NO_USAGE_STATS="1", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
                PATH=f"{args.python.absolute().parent}{os.pathsep}{os.environ.get('PATH',os.defpath)}"
            )
            url = f"http://127.0.0.1:{port}"
            with (args.output / f"lane{number}_{role}.log").open("xb") as log:
                proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                        env={**os.environ, **settings})
            launched.append(proc)
            plan.append(dict(index=number, role=role, gpu=list(group), uuids=uuids, url=url, pid=proc.pid,
                             cmd=command, env=settings))
        write(args.output / "launch.json", dict(controller=os.getpid(), epoch=time.time(), lanes=plan,
                                                controller_sha256=sha(__file__), load=os.getloadavg()))
        deadline = time.monotonic() + args.start_timeout
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in launched):
                raise RuntimeError(f"startup process exit: {[p.poll() for p in launched]}")
            if all(online(x["url"]) for x in plan):
                break
            time.sleep(1)
        else:
            raise TimeoutError("readiness deadline")
        apps = query_gpu("compute-apps", "gpu_uuid,pid,used_memory")
        owned = [dict(uuid=uuid, pid=int(pid), session=os.getsid(int(pid)), used_mib=int(memory))
                 for uuid,pid,memory in apps if uuid in devmap.values()]
        owning_lane={uuid:row for row in plan for uuid in row["uuids"]}
        def owns(rec):
            lane=owning_lane[rec["uuid"]]
            return (rec["session"]==lane["pid"] or
                    (lane["role"]==args.profile and profile_descendant(rec["pid"],lane["pid"])))
        if {a["uuid"] for a in owned} != set(devmap.values()) or not all(owns(rec) for rec in owned):
            raise RuntimeError("GPU process ownership does not match launches")
        write(args.output / "ready.json", dict(lanes=plan, gpu_processes=owned, epoch=time.time()))
        print("READY", [x["url"] for x in plan], flush=True)
        while all(p.poll() is None for p in launched):
            time.sleep(1)
        raise RuntimeError(f"server exit: {[p.poll() for p in launched]}")
    finally:
        close(launched)
        write(args.output / "closed.json", dict(epoch=time.time(), exit_codes=[p.poll() for p in launched]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--groups", required=True, help="GPU replica groups: 0,1,2,3 or 0+1,2+3")
    parser.add_argument("--prefill", type=int, default=0)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=24576)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--seqs", type=int, default=64)
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--kv-gib", type=int, default=24)
    parser.add_argument("--d-kv-gib",type=int)
    parser.add_argument("--start-timeout", type=int, default=420)
    parser.add_argument("--apc", action="store_true")
    parser.add_argument("--profile", choices=["p","d","agg","external"])
    args = parser.parse_args()

    def finish(_number, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, finish)
    try:
        launch(args)
    except KeyboardInterrupt:
        print("CLOSED_OWNED_ENGINES", flush=True)


if __name__ == "__main__":
    main()
