# Measurement contract

## Scope and matching

Measure an entire request from scheduled open-loop arrival to normal completion.
Join the user request with the physical worker records by request alias. Compare the
same prompt hash and arrival ordinal. Take the intersection of the physical
capture windows before computing a multi-arm statistic. Report request count and
unique documents separately. Bootstrap by document, not by repeated request.

Keep general serving and batch-invariant Greedy profiles separate. A profile must
pass Clean/Profile/Clean on p95 TTFT, p95 TPOT, p95 E2E and token throughput.
Maximum observer effect and maximum clean drift are each 5%. Client/engine
partition closure is at most 2% median and 5% p95. The accounting sum is not an
independent measurement of its causes. Report output correctness separately.

Use the same TP1 Target AR run on the same Target GPU when available. Otherwise
use the frozen Phase VIII bank, with exact prompt hash and output contract.
A fixed-length prefix is permitted only when the reference used a longer
fixed-output contract. A conflicting reference is not proof of exactness.
Preserve failures and all tested placements. Never select a case by the sign of
its latency difference.

## Expanded boundaries

**Optimized Native P/DV.** Take the interval union of KV export to P response
readiness, external KV demand to scheduler-ready, and scheduler-ready to DV
dispatch. Remove the same request's ordinary GPU work where it overlaps.
Keep the original Phase VIII interval rule alongside the result. Treat the
NIXL post API and poll-to-dispatch spans as observed coordination or readiness.
NIXL READ service time is a separate backend statistic. It is not proof of the
GPU copy time or an exclusive critical-path component. Where the trace resolves
physical copies, first assign their interval union inside the Expanded boundary.
Keep the separate full copy union and backend READ duration for comparison.

**Graph PV/D.** Use the GPU completion of a Target stage, then the GPU start
and completion of the linked Draft stage, then the next Target start.
Start the initial P→D interval after the corresponding P or mixed Target stage.
Remove the request's ordinary Target, Draft, sampling, bookkeeping and
context-preparation kernels. Include named remote-only work beyond the recurrent
intervals. The resulting interval union is the expanded scope. Keep a
pure-Verify subset with Phase VIII's position-chain rule, separately from the
new direct-path definition that also admits linked mixed batches.

The directions partition the expanded scope once. Lookup and staging for the
additional embedding take precedence over the containing V→D interval.
The cost types partition the same scope again. They first identify
endpoint-resolved copy activity, then marked packing or staging,
embedding computation, the observed host API span, and receiver readiness.
Retain unidentified time as residual. An observed host span can overlap GPU
work. Other-request activity can overlap a wait without causing it.
Do not add the two partitions. A zero attributed value does not prove a zero
physical cost. Startup and synchronization are unmeasured unless an event
identifies them independently.

Phase VIII's PV/D actor is a different transport and execution implementation.
Do not splice its measured series into the direct Graph PV/D curves.

## Bytes and counts

- **Logical payload.** The PV/D observer records every packed field, shape,
  dtype, aligned frame length, and proposal length. Each request owns its
  actual feature rows and bonus embedding row. Allocate shared controls and
  padding evenly to frame members so that the total is counted once.
- **Backend volume.** NIXL reports READ bytes and descriptor count. If the
  registered backing layout proves a uniform layer split, allocate volume
  by measured layer count. Do not split one READ into layer-sized submissions.
- **Logical count.** Count each observed directional frame once for each
  participating request. It is the number of exchanges that a request
  experiences. The embedding field in an existing ON/OFF frame is not a new
  exchange. Same-message send and receive are not two separate exchanges.
- **Transport count.** Report NIXL READ and peer-copy submissions separately.
  For device-service modeling, also give each request a fractional share of each
  shared submission. Summed shares recover the number of unique submissions.
- **Physical count.** Join PV/D device copies to the directional packed frames.
  For Native P/DV, require a peer copy in the receiving process, a unique
  request's READ-to-ready window and an exact byte match to NIXL for that
  window. The one-to-one P/DV plan identifies the sole remote producer.
  Exclude local staging and unrelated transfers. If this join fails, leave
  request-level copy count and DMA time unmeasured. Physical link bytes are
  separate: the NVLink counters here cover GPU pairs, not individual requests.

The isolated model is `T ≈ N × α + S / B`. Fit each transport from independent
microbenchmark data. A one-READ, single-descriptor fit does not model a
multi-descriptor request. Reject invalid or unidentifiable fits.
The amortized model divides shared transfers across requests. The
full-packet-incidence model uses each of the actual frames containing a
request. It does not measure how long that request blocked. Neither model
predicts the entire expanded boundary or causal latency difference.

## Status labels

`MEASURED_QUALIFIED` passes both physical and correctness gates. Diagnostic
rows contain real measurements but do not pass all comparison gates.
`CALCULATED` is accounting, unit conversion or an independent model fit.
`UNMEASURED` marks a missing event or unsupported attribution. `HOLD_RUNTIME`
marks the required arm that was unavailable. `NOT_RUN_OR_UNMATCHED` does not
create a plotted value. Prior reports remain unchanged.
