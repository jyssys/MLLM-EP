"""Run Native, split-device, and paired observer arms on two leased GPUs."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
from threading import Event, Thread
from time import monotonic,time

from ..sd_pdv_motivation_discovery import serve as native
from ..sd_pdv_motivation_discovery.config import ALLOWED_K, DEFAULT_K, WORKLOADS
from .window import cohort

NATIVE_SERVERS = native.servers
NATIVE_COHORT = native.cohort


def servers(a, layout, physical, port):
    def native_plan(name):
        plan = NATIVE_SERVERS(a, name, physical, port)
        if a.profile == "cupti" and a.collector == "callbacks":
            for worker in plan:
                idx = worker["cmd"].index("--worker-cls")
                worker["cmd"][idx+1] = __package__+".trace.Worker"
        if a.round_trace:
            for worker in plan:
                worker["cmd"].extend(["--worker-cls",__package__+".rounds.Worker"])
                worker["env"]["SD2_ROUND_TRACE"] = str(
                    a.out/layout/f"rounds-{worker['gpu']}.jsonl")
        return plan

    if layout in ("pv_d","pv_d2"):
        # Replicas preserve independent queues. Both Target engines still use
        # GPU 0. The Draft engines both use GPU 1. No checkpoint sharing claim.
        plan = native_plan("agg")[:1]
        if layout == "pv_d2":
            per_replica = a.kv*(1<<30)//2
            plan[0]["cmd"][plan[0]["cmd"].index("--kv-cache-memory-bytes")+1]=str(
                per_replica)
            replica = native_plan("agg")[0]
            replica["url"] = f"http://127.0.0.1:{port+1}"
            replica["cmd"][replica["cmd"].index("--port")+1]=str(port+1)
            replica["cmd"][replica["cmd"].index("--kv-cache-memory-bytes")+1]=str(
                per_replica)
            # The runner logs by (role,gpu). Give the replica a distinct log key.
            replica["replica"] = 1
            replica["physical_gpu"] = replica["gpu"]
            replica["gpu"] = str(replica["gpu"])+"-r1"
            plan.append(replica)
        targets = plan
        draft_id = a.gpus[1]
    elif layout == "pd_v":
        plan = native_plan("pd")
        targets = [plan[1]]
        draft_id = a.gpus[0]
    else:
        return native_plan(layout)
    for target in targets:
        target["env"]["CUDA_VISIBLE_DEVICES"] += ","+physical[draft_id]
        target["env"]["SD2_DRAFT_DEVICE"] = "1"
        target["env"]["SD2_BLOCK_TRANSPORT"] = a.block_transport
        target["env"]["SD2_FEATURE_TRANSPORT"] = a.feature_transport
        target["env"]["SD2_PEER_TRANSPORT"] = a.peer_transport
        target["draft_physical_gpu"] = int(draft_id)
        target["draft_uuid"] = physical[draft_id]
        if "--worker-cls" in target["cmd"]:
            index = target["cmd"].index("--worker-cls")
            suffix=".rounds.PlacedAuditWorker" if a.round_trace else ".trace.PlacedWorker"
            target["cmd"][index+1] = __package__+suffix
        else:
            target["cmd"].extend(["--worker-cls", __package__+".placement.Worker"])
    return plan


async def split_cohort(a, plan, *args, **kwargs):
    data = await NATIVE_COHORT(a, plan, *args, **kwargs)
    data["epoch_minus_monotonic"]=time()-monotonic()
    if not any("draft_physical_gpu" in worker for worker in plan):
        return data
    data["runtime"] = "split_device_v2"
    in_flight = 0
    high_water = 0
    events = [(row["sent"], 1) for row in data["rows"]] + [(row["done"], -1) for row in data["rows"]]
    for _, change in sorted(events):
        in_flight += change
        high_water = max(high_water, in_flight)
    data["peak_concurrent_client_requests"] = high_water
    if data["status"] == "NATIVE_ONLINE_MEASURED":
        summary = data["summary"]
        data["status"] = ("CUSTOM_ONLINE_MEASURED" if summary["completed"] == summary["offered"] >= 64
                          and high_water > 1 else "CORRECTNESS_ONLY" if summary["completed"] == summary["offered"]
                          else "INCOMPLETE_ONLINE_ATTEMPT")
    return data


def run_with_memory(a,layout,port):
    if not a.monitor_memory:
        return native.run_layout(a,layout,port)
    import pynvml as nv
    nv.nvmlInit()
    handles={gpu:nv.nvmlDeviceGetHandleByIndex(int(gpu)) for gpu in a.gpus}
    rows=[]
    ended=Event()

    def monitor():
        while not ended.is_set():
            for gpu,handle in handles.items():
                mem=nv.nvmlDeviceGetMemoryInfo(handle)
                util=nv.nvmlDeviceGetUtilizationRates(handle)
                rows.append(dict(monotonic=monotonic(),gpu=int(gpu),
                                 memory_used_bytes=mem.used,nvml_util_gpu=util.gpu))
            ended.wait(1.)

    thread=Thread(target=monitor,name="physical-gpu-memory")
    thread.start()
    try:
        return native.run_layout(a,layout,port)
    finally:
        ended.set()
        thread.join()
        nv.nvmlShutdown()
        if (a.out/layout).is_dir():
            native.save(a.out/layout/"device_memory.json",dict(
                interval_s=1,rows=rows,description="Sampled device memory and NVML utilization. Not kernel-active time."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--method", choices=DEFAULT_K, required=True)
    parser.add_argument("--k", type=int)
    parser.add_argument("--layouts", default="agg,pd,pv_d,pd_v")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pools", type=Path, required=True)
    parser.add_argument("--workloads", default="w3")
    parser.add_argument("--split", default="screen")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--warm", type=int, default=8)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--cap", type=int, default=0)
    parser.add_argument("--seed", type=int, default=762198)
    parser.add_argument("--arrival", choices=("poisson", "constant"), default="poisson")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--startup", type=int, default=360)
    parser.add_argument("--context", type=int, default=18432)
    parser.add_argument("--kv", type=int, default=24)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--seqs", type=int, default=32)
    parser.add_argument("--graph", default="FULL_AND_PIECEWISE")
    parser.add_argument("--cache", type=Path, default=Path(sys.prefix)/"vllm-cache")
    parser.add_argument("--attention")
    parser.add_argument("--round-trace", action="store_true")
    parser.add_argument("--cancel-probe",action="store_true")
    parser.add_argument("--monitor-memory",action="store_true")
    parser.add_argument("--block-transport", choices=("mirror", "full"), default="mirror")
    parser.add_argument("--feature-transport", choices=("required", "full_payload"), default="required")
    parser.add_argument("--peer-transport", choices=("individual","packed"), default="individual")
    parser.add_argument("--batch-invariant", action="store_true")
    parser.add_argument("--apc", action="store_true")
    parser.add_argument("--profile", choices=("none", "cupti"), default="none")
    parser.add_argument("--activity-lib", type=Path)
    parser.add_argument("--collector", choices=("full", "callbacks"), default="callbacks")
    a = parser.parse_args()
    a.gpus = a.gpus.split(",")
    a.layouts = a.layouts.split(",")
    if len(a.gpus) != 2 or len(set(a.gpus)) != 2 or not set(a.gpus) <= set(map(str, range(8))):
        parser.error("Use two distinct leased physical GPUs")
    if not set(a.layouts) <= {"agg", "pd", "pv_d", "pd_v", "pv_d2"}:
        parser.error("Unknown placement")
    custom = bool(set(a.layouts) & {"pv_d", "pd_v", "pv_d2"})
    if custom and (a.method == "ar" or a.apc or (a.profile == "cupti" and a.collector!="callbacks")):
        parser.error("The split runner needs a native drafter, no APC and the callback collector for traces")
    if a.round_trace and (a.profile!="none" or not a.cap or a.n>32 or "pv_d2" in a.layouts):
        parser.error("Round traces require a capped correctness cohort without a second collector")
    if a.cancel_probe and (a.profile!="none" or not a.cap or not 2<=a.n<=16):
        parser.error("Use a short capped correctness run for cancellation")
    a.k = DEFAULT_K[a.method] if a.k is None else a.k
    if a.k not in ALLOWED_K[a.method]:
        parser.error("Invalid K for the selected checkpoint")
    a.workloads = [(item.split(":")[0], float(item.split(":")[1]) if ":" in item
                    else WORKLOADS[item][2]) for item in a.workloads.split(",")]
    for workload, _ in a.workloads:
        path = a.pools / f"{workload}.{a.split}.json"
        try:
            rows = json.loads(path.read_text())["rows"]
        except (OSError, ValueError, KeyError) as error:
            parser.error(f"Cannot read the requested manifest: {path}: {error}")
        need = a.warm + a.offset + a.n
        if len(rows) < need:
            parser.error(f"{path.name} has {len(rows)} rows; the registered cohort needs {need}")
    a.runner, a.detailed_spec, a.producer_spec = "v2", a.method!="ar", True
    a.out.mkdir(parents=True)
    native.servers = servers
    native.cohort = split_cohort
    if a.cancel_probe:
        from .cancel import cohort as cancel_cohort
        native.cohort=cancel_cohort
    if a.profile == "cupti":
        if not a.activity_lib or len(a.workloads) != 1:
            parser.error("CUPTI needs one workload and the collector library")
        native.cohort = cohort
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    # Receipt includes the exact command, engine logs, performance and GPU scope.
    native.save(a.out/"invocation.json", dict(
        argv=sys.argv,pid=os.getpid(),offered_n=a.n,warm_n=a.warm,batch_invariant=a.batch_invariant,
        module_sha256={name:native.sha(Path(__file__).with_name(name)) for name in
                       ("serve.py","placement.py","trace.py","window.py","rounds.py","cancel.py")},
        collector_sha256=native.sha(a.activity_lib) if a.activity_lib else None))
    for i, layout in enumerate(a.layouts):
        run_with_memory(a, layout, a.port+40*i)


if __name__ == "__main__":
    main()
