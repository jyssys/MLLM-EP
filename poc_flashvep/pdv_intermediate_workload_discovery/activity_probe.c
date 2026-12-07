/* Optional kernel-only CUPTI observer for owned Native serving workers.
 * No CUDA API tracing, NVTX tracing, PC sampling or device synchronization.
 * Capture is off until the experiment creates a scoped switch file.
 */
#define _GNU_SOURCE
#include <cupti.h>
#include <cupti_activity.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { BUFFER_BYTES = 4 * 1024 * 1024, CHUNK = 1024 };

/* Little-endian, 32 bytes per record on the pinned x86_64 host. */
typedef struct {
    uint64_t start, end;
    uint32_t device, context, stream, graph;
} row;

_Static_assert(sizeof(row) == 32, "Unexpected probe ABI");
static FILE *out;
static int meta = -1;
static const char *control;
static pthread_mutex_t data_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t samples, dropped, invalid;
static const uint64_t limit = 8000000;

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static void note(const char *event, int status) {
    uint64_t t = 0;
    uint64_t before = now();
    CUptiResult clock_status = cuptiGetTimestamp(&t);
    uint64_t after = now();
    if (meta >= 0) {
        dprintf(meta, "%s,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu\n",
                event, status, (int)clock_status,
                (unsigned long long)before, (unsigned long long)after, (unsigned long long)t,
                (unsigned long long)atomic_load(&samples),
                (unsigned long long)atomic_load(&dropped),
                (unsigned long long)atomic_load(&invalid));
    }
}

static void CUPTIAPI request(uint8_t **buf, size_t *bytes, size_t *records) {
    *buf = malloc(BUFFER_BYTES);
    *bytes = *buf ? BUFFER_BYTES : 0;
    *records = 0;
    if (!*buf) atomic_fetch_add(&invalid, 1);
}

static void CUPTIAPI consume(CUcontext ctx, uint32_t stream, uint8_t *buf,
                             size_t bytes, size_t valid) {
    (void)bytes;
    row batch[CHUNK];
    size_t n = 0, lost = 0;
    CUpti_Activity *record = NULL;
    if (valid) {
        CUptiResult rc;
        while ((rc = cuptiActivityGetNextRecord(buf, valid, &record)) == CUPTI_SUCCESS) {
            if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
            const CUpti_ActivityKernel9 *k = (const CUpti_ActivityKernel9 *)record;
            if (!k->start || k->end < k->start) {
                atomic_fetch_add(&invalid, 1);
                continue;
            }
            if (atomic_fetch_add(&samples, 1) >= limit) {
                atomic_fetch_add(&dropped, 1);
                continue;
            }
            batch[n++] = (row){k->start, k->end, k->deviceId, k->contextId, k->streamId, k->graphId};
            if (n == CHUNK) {
                pthread_mutex_lock(&data_lock);
                if (fwrite(batch, sizeof(row), n, out) != n) atomic_fetch_add(&invalid, n);
                pthread_mutex_unlock(&data_lock);
                n = 0;
            }
        }
        if (rc != CUPTI_ERROR_MAX_LIMIT_REACHED) atomic_fetch_add(&invalid, 1);
    }
    if (n) {
        pthread_mutex_lock(&data_lock);
        if (fwrite(batch, sizeof(row), n, out) != n) atomic_fetch_add(&invalid, n);
        pthread_mutex_unlock(&data_lock);
    }
    if (cuptiActivityGetNumDroppedRecords(ctx, stream, &lost) == CUPTI_SUCCESS)
        atomic_fetch_add(&dropped, lost);
    else
        atomic_fetch_add(&invalid, 1);
    free(buf);
}

static void *monitor(void *ignored) {
    (void)ignored;
    int on = 0;
    for (;;) {
        int want = access(control, F_OK) == 0;
        if (want && !on) {
            CUptiResult a = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
            note("enabled", (int)a);
            if (a == CUPTI_SUCCESS) on = 1;
            else break;
        } else if (!want && on) {
            CUptiResult a = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
            CUptiResult b = cuptiActivityFlushAll(0);
            pthread_mutex_lock(&data_lock);
            fflush(out);
            pthread_mutex_unlock(&data_lock);
            note("disabled", (int)(a == CUPTI_SUCCESS ? b : a));
            on = 0;
        }
        struct timespec interval = {0, 80000000};
        nanosleep(&interval, NULL);
    }
    return NULL;
}

__attribute__((constructor))
static void setup(void) {
    const char *dir = getenv("PDVI_CUPTI_DIR");
    const char *role = getenv("PDVI_CUPTI_ROLE");
    const char *visible = getenv("PDVI_CUPTI_GPU");
    control = getenv("PDVI_CUPTI_SWITCH");
    if (!dir || !role || !visible || !control) return;
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.gpu%s.pid%ld.kernels", dir, role, visible, (long)getpid());
    int raw = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (raw < 0) return;
    out = fdopen(raw, "wb");
    if (!out) { close(raw); return; }
    snprintf(path, sizeof path, "%s/%s.gpu%s.pid%ld.meta", dir, role, visible, (long)getpid());
    meta = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (meta < 0) return;
    CUptiResult rc = cuptiActivityRegisterCallbacks(request, consume);
    note("registered", (int)rc);
    if (rc != CUPTI_SUCCESS) return;
    pthread_t thread;
    if (pthread_create(&thread, NULL, monitor, NULL) == 0)
        pthread_detach(thread);
}
