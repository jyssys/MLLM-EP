"""Read-only Hopper device counters. These are not kernel traces."""

from contextlib import contextmanager
import gzip
import json
import math
from statistics import median
from threading import Event, Thread
from time import monotonic


METRICS = {
    "graphics_active_pct": "GRAPHICS_UTIL",
    "sm_busy_pct": "SM_UTIL",
    "tensor_active_pct": "ANY_TENSOR_UTIL",
    "dram_bw_pct": "DRAM_BW_UTIL",
}
PERIOD_S = .15  # NVML requires an interval greater than 100 ms.
MAX_INTERVAL_S = .5
MIN_COVERAGE = .98


@contextmanager
def sample(ready, path, period_s=PERIOD_S):
    """Sample each exclusive worker's GPU without changing GPM stream state."""
    import pynvml as nv

    nv.nvmlInit()
    handles, buffers = {}, {}
    ids = {name: getattr(nv, "NVML_GPM_METRIC_" + value) for name, value in METRICS.items()}
    state = {"observer": "NVML_GPM", "period_s": period_s, "devices": {}, "rows": [], "errors": []}
    stop = Event()
    thread = None
    try:
        for lane in ready["lanes"]:
            role = lane["role"]
            if role in handles:
                raise ValueError("One exclusive device per phase is needed for attribution.")
            uuid, = lane["uuids"]
            if any(d["uuid"] == uuid for d in state["devices"].values()):
                raise ValueError("Do not assign shared-device counters to separate phases.")
            h = nv.nvmlDeviceGetHandleByUUID(uuid)
            if not nv.nvmlGpmQueryDeviceSupport(h).isSupportedDevice:
                raise RuntimeError(f"GPM is unsupported on {uuid}.")
            expected, = sorted({p["pid"] for p in ready["active_gpu_processes"] if p["uuid"] == uuid})
            state["devices"][role] = dict(uuid=uuid, expected_pid=expected,
                                           gpm_stream_state=nv.nvmlGpmQueryIfStreamingEnabled(h))
            handles[role] = h
            buffers[role] = []
            for _ in range(2):
                buffers[role].append(nv.nvmlGpmSampleAlloc())

        def read():
            which, starts, next_owners = 0, {}, 0.
            try:
                while not stop.is_set():
                    for role, h in handles.items():
                        first = monotonic()
                        prev, cur = buffers[role][1 - which], buffers[role][which]
                        nv.nvmlGpmSampleGet(h, cur)
                        last = monotonic()
                        mid = (first + last) / 2
                        if role in starts:
                            request = nv.c_nvmlGpmMetricsGet_t()
                            request.version = nv.NVML_GPM_METRICS_GET_VERSION
                            request.numMetrics = len(ids)
                            request.sample1 = prev
                            request.sample2 = cur
                            for i, metric in enumerate(ids.values()):
                                request.metrics[i].metricId = metric
                            rv = nv.nvmlGpmMetricsGet(request)
                            values = {}
                            for i, key in enumerate(ids):
                                m = rv.metrics[i]
                                valid = m.nvmlReturn == 0 and math.isfinite(m.value) and 0 <= m.value <= 100
                                values[key] = float(m.value) if valid else None
                            state["rows"].append(dict(role=role, start=starts[role], end=mid,
                                                      sample_api_s=last-first, **values))
                        starts[role] = mid
                    if next_owners <= monotonic():
                        for role, h in handles.items():
                            pids = sorted(row.pid for row in nv.nvmlDeviceGetComputeRunningProcesses(h))
                            if pids != [state["devices"][role]["expected_pid"]]:
                                state["errors"].append(dict(monotonic=monotonic(), role=role, observed_pids=pids))
                        next_owners = monotonic() + 2.
                    which = 1 - which
                    stop.wait(period_s)
            except Exception as exc:
                state["errors"].append(dict(monotonic=monotonic(), error=repr(exc)))

        thread = Thread(target=read, name="native-gpm-observer", daemon=True)
        thread.start()
        yield
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=10)
        if thread is None or not thread.is_alive():
            for pair in buffers.values():
                for buf in pair:
                    nv.nvmlGpmSampleFree(buf)
            nv.nvmlShutdown()
        else:
            state["errors"].append(dict(error="GPM observer thread did not stop in 10 s"))
        with gzip.open(path, "xt") as f:
            json.dump(state, f, allow_nan=False)


def integrals(rows, role, left, right, offered, period_s=PERIOD_S):
    """Compute a weighted duty cycle on whole sampled windows only."""
    if left >= right or offered <= 0:
        raise ValueError("Expected a positive observation window and cohort.")
    max_interval=max(MAX_INTERVAL_S,2*period_s)
    valid = [x for x in rows if x["role"] == role and left <= x["start"] < x["end"] <= right
             and .1 < x["end"] - x["start"] <= max_interval]
    out = {"valid_windows": len(valid), "interval_median_s": (
        median(x["end"] - x["start"] for x in valid) if valid else None)}
    for m in METRICS:
        supported = [x for x in valid if x[m] is not None]
        width = sum(x["end"] - x["start"] for x in supported)
        weighted = sum((x["end"] - x["start"]) * x[m] / 100. for x in supported)
        out[m] = dict(coverage=width / (right-left), value_pct=100 * weighted / width if width else None,
                      observed_weighted_s=weighted, covered_s=width)
    graphics = out["graphics_active_pct"]
    out["qualified_coverage"] = graphics["coverage"] >= MIN_COVERAGE
    out["graphics_active_gpu_s_per_offered"] = (
        graphics["observed_weighted_s"] / offered if out["qualified_coverage"] else None)
    return out
