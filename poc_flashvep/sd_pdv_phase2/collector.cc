// Pair activity records with only the launch callbacks needed for attribution.
#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_driver_cbid.h>
#include <cupti_runtime_cbid.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {
constexpr size_t host_buffer_bytes = 8 << 20;
constexpr size_t retained_limit = 8'000'000;
struct Record {
    char type;
    uint64_t start, end, extra;
    uint32_t corr, stream, device, graph;
};
std::vector<Record> activities, correlations;
std::mutex activity_mu, correlation_mu;
std::atomic<bool> recording{false};
thread_local std::vector<uint64_t> scopes;
CUpti_SubscriberHandle subscriber{};
size_t dropped = 0, invalid = 0, dropped_correlations = 0;
bool prepared = false;
bool paused = true;
bool driver_only = false;
bool kernel_only = false;
const CUpti_ActivityKind kinds[] = {
    CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
    CUPTI_ACTIVITY_KIND_MEMCPY2};
const CUpti_CallbackId driver_ids[] = {
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
    CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyAsync_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyHtoDAsync_v2_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoHAsync_v2_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyDtoDAsync_v2_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeerAsync,
    CUPTI_DRIVER_TRACE_CBID_cuMemcpyPeerAsync_ptsz};
const CUpti_CallbackId runtime_ids[] = {
    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000,
    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000,
    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060,
    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060,
    CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000,
    CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000,
    CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_v3020,
    CUPTI_RUNTIME_TRACE_CBID_cudaMemcpyAsync_ptsz_v7000};

void CUPTIAPI launch_callback(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *data) {
    auto cb = static_cast<const CUpti_CallbackData *>(data);
    if (!recording.load(std::memory_order_relaxed) || scopes.empty()
        || cb->callbackSite != CUPTI_API_ENTER) return;
    std::lock_guard<std::mutex> lock(correlation_mu);
    if (correlations.size() == retained_limit) {
        ++dropped_correlations;
    } else {
        correlations.push_back({'E', 0, 0, scopes.back(), cb->correlationId, 0, 0, 0});
    }
}

void CUPTIAPI request(uint8_t **buf, size_t *size, size_t *max_records) {
    void *memory = nullptr;
    if (posix_memalign(&memory, 64, host_buffer_bytes)) {
        *buf = nullptr;
        *size = *max_records = 0;
        return;
    }
    *buf = static_cast<uint8_t *>(memory);
    *size = host_buffer_bytes;
    *max_records = 0;
}

void CUPTIAPI finish(CUcontext context, uint32_t stream, uint8_t *buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> lock(activity_mu);
    if (valid) {
        CUpti_Activity *record = nullptr;
        CUptiResult rc;
        while ((rc = cuptiActivityGetNextRecord(buf, valid, &record)) == CUPTI_SUCCESS) {
            if (activities.size() == retained_limit) {
                ++dropped;
            } else if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
                const auto &r = *reinterpret_cast<CUpti_ActivityKernel9 *>(record);
                activities.push_back({'K',r.start,r.end,r.graphNodeId,
                                      r.correlationId,r.streamId,r.deviceId,r.graphId});
            } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
                const auto &r = *reinterpret_cast<CUpti_ActivityMemcpy5 *>(record);
                activities.push_back({'M',r.start,r.end,r.bytes,
                                      r.correlationId,r.streamId,r.deviceId,r.copyKind});
            } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY2) {
                const auto &r=*reinterpret_cast<CUpti_ActivityMemcpyPtoP4 *>(record);
                // Pack source and destination logical IDs only for peer-copy records.
                uint32_t endpoints=(r.srcDeviceId<<16)|(r.dstDeviceId&0xffff);
                activities.push_back({'X',r.start,r.end,r.bytes,r.correlationId,
                                      r.streamId,r.deviceId,endpoints});
            }
        }
        if (rc != CUPTI_ERROR_MAX_LIMIT_REACHED) ++invalid;
    }
    size_t n = 0;
    if (cuptiActivityGetNumDroppedRecords(context,stream,&n) == CUPTI_SUCCESS) dropped += n;
    free(buf);
}

int toggle(uint32_t flag) {
    for (size_t i = 0; i < sizeof(driver_ids)/sizeof(*driver_ids); ++i) {
        if (kernel_only && i >= 6) break;  // Launch and graph IDs precede copies.
        auto id = driver_ids[i];
        const auto rc = cuptiEnableCallback(flag,subscriber,CUPTI_CB_DOMAIN_DRIVER_API,id);
        if (rc != CUPTI_SUCCESS) return rc;
    }
    for (size_t i = 0; i < sizeof(runtime_ids)/sizeof(*runtime_ids); ++i) {
        if (driver_only || (kernel_only && i >= 6)) break;
        auto id = runtime_ids[i];
        const auto rc = cuptiEnableCallback(flag,subscriber,CUPTI_CB_DOMAIN_RUNTIME_API,id);
        if (rc != CUPTI_SUCCESS) return rc;
    }
    return 0;
}
}  // namespace

extern "C" int sd_prepare() {
    if (prepared) return 0;
    size_t device_buffer_bytes = 16 << 20;
    size_t size = sizeof(device_buffer_bytes);
    auto rc = cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE,
                                        &size,&device_buffer_bytes);
    if (rc != CUPTI_SUCCESS) return rc;
    size_t preallocated = 8;
    size = sizeof(preallocated);
    rc = cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_PRE_ALLOCATE_VALUE,
                                  &size,&preallocated);
    if (rc != CUPTI_SUCCESS) return rc;
    rc = cuptiActivityRegisterCallbacks(request,finish);
    if (rc != CUPTI_SUCCESS) return rc;
    rc = cuptiSubscribe(&subscriber,launch_callback,nullptr);
    if (rc != CUPTI_SUCCESS) return rc;
    activities.reserve(2'000'000);
    correlations.reserve(1'000'000);
    driver_only = std::getenv("SD2_CUPTI_DRIVER_ONLY") != nullptr;
    kernel_only = std::getenv("SD2_CUPTI_KERNEL_ONLY") != nullptr;
    prepared = true;
    return 0;
}

extern "C" int sd_start() {
    if (const auto rc = sd_prepare()) return rc;
    activities.clear();
    correlations.clear();
    dropped = invalid = dropped_correlations = 0;
    for (auto kind: kinds) {
        if (kernel_only && kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto rc = cuptiActivityEnable(kind);
        if (rc != CUPTI_SUCCESS) return rc;
    }
    const auto rc = toggle(1);
    if (!rc) {
        recording.store(true);
        paused = false;
    }
    return rc;
}

extern "C" int sd_mark(uint64_t id) {
    scopes.push_back(id);
    return 0;
}

extern "C" int sd_pop() {
    if (scopes.empty()) return -1;
    scopes.pop_back();
    return 0;
}

extern "C" uint64_t sd_timestamp() {
    uint64_t now = 0;
    return cuptiGetTimestamp(&now) == CUPTI_SUCCESS ? now : 0;
}

extern "C" int sd_context_device_id() {
    CUcontext context = nullptr;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) return -1;
    uint32_t device = 0;
    if (cuptiGetDeviceId(context,&device) != CUPTI_SUCCESS) return -2;
    return static_cast<int>(device);
}

extern "C" int sd_pause() {
    if (paused) return 0;
    recording.store(false);
    const auto callback_status = toggle(0);
    for (auto kind: kinds) {
        if (kernel_only && kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const auto rc = cuptiActivityDisable(kind);
        if (rc != CUPTI_SUCCESS) return rc;
    }
    paused = true;
    return callback_status;
}

extern "C" int sd_stop(const char *path) {
    const auto callback_status = sd_pause();
    const auto flush_status = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    const int status = callback_status ? callback_status : flush_status;
    std::scoped_lock lock(activity_mu,correlation_mu);
    FILE *out = fopen(path,"wx");
    if (!out) return -1;
    fprintf(out,"type,start,end,extra,corr,stream,device,graph\n");
    for (const auto *rows: {&activities,&correlations}) {
        for (const auto &e: *rows) {
            fprintf(out,"%c,%llu,%llu,%llu,%u,%u,%u,%u\n",e.type,
                    static_cast<unsigned long long>(e.start),
                    static_cast<unsigned long long>(e.end),
                    static_cast<unsigned long long>(e.extra),e.corr,e.stream,e.device,e.graph);
        }
    }
    fprintf(out,"Z,%zu,%zu,%d,0,0,0,0\n",dropped+dropped_correlations,invalid,status);
    return fclose(out) == 0 ? status : -2;
}
