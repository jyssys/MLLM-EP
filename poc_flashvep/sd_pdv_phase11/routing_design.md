# Routing and state ownership

The HTTP client selects Prefill by round robin. It waits for the Native
completion response. It then selects one compatible DV worker. The
client submits the original descriptor and original output contract
to that worker. Each DV worker loads the same target and draft weights.
Its own runtime allocates KV and applies speculative rejection.

H6 uses random or round-robin assignment. H7 uses in-flight requests
and the latest queue observation. H8 estimates the reserved service
time of active requests and the new request. H9 adds a soft preference
for lower predicted TPOT and burst-gap risk. The preference cannot
move an active request to a different worker.

A route uses only prompt length, the output cap, task class, the model
fit, and current worker state. For Natural EOS it estimates output
length from historical requests. It cannot read future tokens or
future acceptance. It prefers a worker below the KV pressure threshold.
If all workers report pressure, Native KV admission still controls
memory. A stale gauge is recorded, not treated as proof that a GPU is idle.

Feedback uses completed requests only. It updates a worker and class
after at least 12 completions. The update interval is at least 5 seconds.
The relative correction is bounded to 0.80–1.25. A change below 0.08
does not alter the current value. Preserve the decision and update
durations. Leave the arrival trace and offered request count unchanged.
