// Collect bounded CUPTI activity after warm-up. Keep kernel times on the device clock.
#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_driver_cbid.h>
#include <cupti_runtime_cbid.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {
constexpr size_t buffer_size = 2 << 20;
constexpr size_t record_cap = 6'000'000;
struct Event {
  char type;
  uint64_t start, end, extra;
  uint32_t id, stream, device, graph;
};
std::mutex mu;
std::vector<Event> events;
size_t dropped = 0, invalid = 0;
bool registered = false;
const CUpti_ActivityKind kinds[] = {
    CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
    CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION};
const CUpti_CallbackId runtime_ids[] = {
    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000,
    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000,
    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060,
    CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060,
    CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000,
    CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000};
const CUpti_CallbackId driver_ids[] = {
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz};

void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *max_records) {
  void *mem = nullptr;
  if (posix_memalign(&mem, 64, buffer_size)) {
    *buffer = nullptr;
    *size = *max_records = 0;
    return;
  }
  *buffer = static_cast<uint8_t *>(mem);
  *size = buffer_size;
  *max_records = 0;
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *buffer,
                       size_t, size_t valid) {
  std::lock_guard<std::mutex> lock(mu);
  if (valid) {
    CUpti_Activity *record = nullptr;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
      if (events.size() >= record_cap) {
        ++dropped;
        continue;
      }
      if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
        const auto &k = *reinterpret_cast<CUpti_ActivityKernel9 *>(record);
        events.push_back({'K', k.start, k.end, k.graphNodeId,
                          k.correlationId, k.streamId, k.deviceId, k.graphId});
      } else if (record->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
        const auto &e = *reinterpret_cast<CUpti_ActivityExternalCorrelation *>(record);
        if (e.externalKind == CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0)
          events.push_back({'E', 0, 0, e.externalId, e.correlationId, 0, 0, 0});
      } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
        const auto &m = *reinterpret_cast<CUpti_ActivityMemcpy5 *>(record);
        events.push_back({'M', m.start, m.end, m.bytes,
                          m.correlationId, m.streamId, m.deviceId, m.copyKind});
      }
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) ++invalid;
  }
  size_t n = 0;
  if (cuptiActivityGetNumDroppedRecords(context, stream, &n) == CUPTI_SUCCESS)
    dropped += n;
  free(buffer);
}
}

extern "C" int sd_start() {
  events.clear();
  events.reserve(1'000'000);
  dropped = invalid = 0;
  if (!registered) {
    auto status = cuptiActivityRegisterCallbacks(request, complete);
    if (status != CUPTI_SUCCESS) return status;
    registered = true;
  }
  for (auto kind : kinds) {
    auto status = cuptiActivityEnable(kind);
    if (status != CUPTI_SUCCESS) {
      for (auto reset : kinds) cuptiActivityDisable(reset);
      return status;
    }
  }
  for (auto id : runtime_ids) {
    auto result = cuptiActivityEnableRuntimeApi(id, 1);
    if (result != CUPTI_SUCCESS) return result;
  }
  for (auto id : driver_ids) {
    auto result = cuptiActivityEnableDriverApi(id, 1);
    if (result != CUPTI_SUCCESS) return result;
  }
  return 0;
}

extern "C" int sd_mark(uint64_t id) {
  return cuptiActivityPushExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, id);
}

extern "C" int sd_pop() {
  return cuptiActivityPopExternalCorrelationId(CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, nullptr);
}

extern "C" uint64_t sd_timestamp() {
  uint64_t now = 0;
  cuptiGetTimestamp(&now);
  return now;
}

extern "C" int sd_stop(const char *path) {
  for (auto id : runtime_ids) cuptiActivityEnableRuntimeApi(id, 0);
  for (auto id : driver_ids) cuptiActivityEnableDriverApi(id, 0);
  for (auto kind : kinds) cuptiActivityDisable(kind);
  const auto rc = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  std::lock_guard<std::mutex> lock(mu);
  FILE *out = fopen(path, "wx");
  if (!out) return -1;
  fprintf(out, "type,start,end,extra,corr,stream,device,graph\n");
  for (const auto &e : events)
    fprintf(out, "%c,%llu,%llu,%llu,%u,%u,%u,%u\n", e.type,
            static_cast<unsigned long long>(e.start), static_cast<unsigned long long>(e.end),
            static_cast<unsigned long long>(e.extra), e.id, e.stream, e.device, e.graph);
  fprintf(out, "Z,%zu,%zu,%d,0,0,0,0\n", dropped, invalid, rc);
  return fclose(out) == 0 ? rc : -2;
}
