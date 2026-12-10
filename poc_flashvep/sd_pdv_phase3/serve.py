"""Use the Phase II HTTP benchmark with the Phase III single-weight worker."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from time import time

from ..sd_pdv_phase2 import serve as phase2


@dataclass(frozen=True)
class Policy:
    name: str
    limit: int


POLICIES = {
    "serial_control": Policy("dynamic", 1),
    "fixed": Policy("fixed", 2),
    "dynamic": Policy("dynamic", 2),
    "windowed": Policy("windowed", 2),
    "verify": Policy("verify", 2),
    "prefill": Policy("prefill", 2),
    "balanced": Policy("balanced", 2),
}
PREVIOUS = ("agg", "pd", "pv_d", "pd_v", "pv_d2")


def servers(a, layout, physical, port):
    if layout not in POLICIES:
        plan = phase2.servers(a, layout, physical, port)
        if a.synchronous_control:
            for child in plan:
                child["cmd"].append("--no-async-scheduling")
        if a.draft_graph:
            for child in plan:
                child["env"]["SD3_DRAFT_GRAPH_SHAPES"] = a.draft_graph
                child["cmd"].extend(["--worker-cls",__package__+".draft_graph.Worker"])
        return plan
    plan = phase2.servers(a, "pv_d", physical, port)
    for child in plan:
        cmd = child["cmd"]
        policy = POLICIES[layout]
        child["env"]["SD3_POLICY"] = policy.name
        child["env"]["SD3_PENDING_BATCHES"] = str(a.pending or policy.limit)
        child["env"]["SD3_TRANSPORT"] = a.transport
        if a.draft_graph:
            child["env"]["SD3_DRAFT_GRAPH_SHAPES"] = a.draft_graph
        worker = {"cupti":"ProfiledWorker","nsys":"TimelineWorker","none":"Worker"}[a.profile]
        cmd[cmd.index("--worker-cls") + 1] = __package__ + ".runtime." + worker
        cmd.extend(["--async-scheduling" if a.cpu_async else "--no-async-scheduling",
                    "--scheduler-cls", __package__ + ".scheduler." +
                    ("AsyncScheduler" if a.cpu_async else "Scheduler")])
    return plan


def main():
    import argparse
    import json
    import signal
    from ..sd_pdv_motivation_discovery.config import ALLOWED_K, DEFAULT_K, WORKLOADS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", required=True)
    p.add_argument("--method", choices=DEFAULT_K, required=True)
    p.add_argument("--k", type=int)
    p.add_argument("--layouts", default="agg,pd,pv_d,fixed,dynamic")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pools", type=Path, required=True)
    p.add_argument("--workloads", default="w3")
    p.add_argument("--split", default="screen")
    p.add_argument("--arrival", choices=("poisson", "constant"), default="poisson")
    p.add_argument("--graph", default="FULL_AND_PIECEWISE")
    p.add_argument("--cache", type=Path, default=Path(sys.prefix)/"vllm-cache")
    p.add_argument("--attention")
    p.add_argument("--peer-transport", choices=("individual", "packed"), default="packed")
    p.add_argument("--transport", choices=("snapshot", "ring", "threaded"), default="snapshot")
    p.add_argument("--draft-graph", help="Warm capture for these Independent Draft batch sizes")
    p.add_argument("--feature-transport", choices=("required", "full_payload"), default="required")
    p.add_argument("--profile", choices=("none", "cupti", "nsys"), default="none")
    p.add_argument("--activity-lib", type=Path)
    for option, default in {
        "n": 64, "warm": 8, "offset": 0, "cap": 0, "seed": 762198, "timeout": 300,
        "startup": 420, "context": 18432, "kv": 24, "batch": 8192, "seqs": 32, "pending": 0,
    }.items():
        p.add_argument("--" + option, type=int, default=default)
    for option in ("batch-invariant", "apc", "monitor-memory", "synchronous-control",
                   "cancel-probe", "cpu-async"):
        p.add_argument("--" + option, action="store_true")
    a = p.parse_args()
    a.gpus = a.gpus.split(",")
    a.layouts = a.layouts.split(",")
    a.k = DEFAULT_K[a.method] if a.k is None else a.k
    a.workloads = [(name, float(rate) if sep else WORKLOADS[name][2])
                   for name, sep, rate in (item.partition(":") for item in a.workloads.split(","))]
    if (len(a.gpus) != 2 or len(set(a.gpus)) != 2 or not set(a.gpus) <= set("01234567")
            or not set(a.layouts) <= set(PREVIOUS) | set(POLICIES) or a.k not in ALLOWED_K[a.method]):
        p.error("Invalid GPU pair, layout or speculative length")
    if set(a.layouts) & (set(POLICIES) | {"pv_d", "pd_v", "pv_d2"}) and (a.method == "ar" or a.apc):
        p.error("The split runner needs a Native drafter and no automatic prefix caching")
    if a.pending < 0 or (a.pending and "serial_control" in a.layouts):
        p.error("The serial control keeps one outstanding batch")
    if a.draft_graph and (a.method != "draft_model" or a.transport == "threaded"
                          or (set(a.layouts)-set(POLICIES)-{"agg","pd"})
                          or a.profile != "none"):
        p.error("Qualify the opt-in graph on supported Independent Draft layouts without an observer")
    if a.profile == "cupti" and (not a.activity_lib or len(a.workloads) != 1):
        p.error("CUPTI needs one workload and the collector library")
    if a.cancel_probe and (a.profile != "none" or not a.cap or not 2 <= a.n <= 16):
        p.error("Use a short capped correctness run for cancellation")
    for name, _ in a.workloads:
        path = a.pools / f"{name}.{a.split}.json"
        if len(json.loads(path.read_text())["rows"]) < a.n + a.warm + a.offset:
            p.error(f"{path} does not cover the requested prompt cohort")

    a.runner, a.producer_spec = "v2", True
    a.detailed_spec = a.method != "ar"
    a.collector, a.round_trace, a.block_transport = "callbacks", False, "mirror"
    a.out.mkdir(parents=True)
    native = phase2.native
    native.servers = servers
    native.cohort = phase2.cohort if a.profile == "cupti" else phase2.split_cohort
    if a.cancel_probe:
        from ..sd_pdv_phase2.cancel import cohort
        native.cohort = cohort
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    native.save(a.out/"invocation.json", dict(
        argv=sys.argv, pid=os.getpid(), start_epoch=time(),
        source_sha256={p.name:native.sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        profiles={name:os.environ.get(name) for name in (
            "SD2_CUPTI_KERNEL_ONLY", "SD2_CUPTI_DRIVER_ONLY", "SD2_WINDOW_OFFSET",
            "SD2_WINDOW_LENGTH", "SD2_WARM_MAX_TOKENS")},
        manifest_sha256={name:native.sha(a.pools/f"{name}.{a.split}.json") for name, _ in a.workloads},
    ))
    for i, layout in enumerate(a.layouts):
        phase2.run_with_memory(a, layout, a.port+40*i)


if __name__ == "__main__":
    main()
