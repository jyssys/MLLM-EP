"""Device-wide resource counts during isolated continuous stage replay."""

from time import monotonic


def collect(gpu, stages, *, windows=3, min_window_s=.23):
    import pynvml as n
    import torch

    n.nvmlInit()
    h = n.nvmlDeviceGetHandleByIndex(gpu)
    if not n.nvmlGpmQueryDeviceSupport(h).isSupportedDevice:
        return [], 'GPM_UNSUPPORTED'
    keys = {'device_active_pct':n.NVML_GPM_METRIC_GRAPHICS_UTIL,
            'sm_active_pct':n.NVML_GPM_METRIC_SM_UTIL,
            'sm_occupancy_pct':n.NVML_GPM_METRIC_SM_OCCUPANCY,
            'tensor_active_pct':n.NVML_GPM_METRIC_ANY_TENSOR_UTIL,
            'hbm_bw_pct':n.NVML_GPM_METRIC_DRAM_BW_UTIL}
    a, b = n.nvmlGpmSampleAlloc(), n.nvmlGpmSampleAlloc()
    rows = []
    try:
        for index in range(windows):
            for side in (('D','V') if index % 2 == 0 else ('V','D')):
                stage = stages[side]
                for _ in range(6):
                    stage()
                torch.cuda.current_stream().synchronize()
                begin = monotonic()
                n.nvmlGpmSampleGet(h,a)
                count = 0
                while monotonic() - begin < min_window_s:
                    for _ in range(8):
                        stage()
                    count += 8
                    torch.cuda.current_stream().synchronize()
                n.nvmlGpmSampleGet(h,b)
                end = monotonic()
                record = n.c_nvmlGpmMetricsGet_t(version=1, numMetrics=len(keys), sample1=a,sample2=b)
                for i, metric in enumerate(keys.values()):
                    record.metrics[i].metricId = metric
                n.nvmlGpmMetricsGet(record)
                rows.append(dict(role=side, window=index, elapsed_s=end-begin, stage_invocations=count,
                         sm_clock_mhz=n.nvmlDeviceGetClockInfo(h,n.NVML_CLOCK_SM),
                         memory_clock_mhz=n.nvmlDeviceGetClockInfo(h,n.NVML_CLOCK_MEM),
                         **{key:record.metrics[i].value if record.metrics[i].nvmlReturn==0 else None
                            for i,key in enumerate(keys)},
                         errors={key:record.metrics[i].nvmlReturn for i,key in enumerate(keys)
                                 if record.metrics[i].nvmlReturn!=0}))
    finally:
        n.nvmlGpmSampleFree(a)
        n.nvmlGpmSampleFree(b)
    return rows, 'ISOLATED_STAGE_WINDOW'
