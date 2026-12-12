# Phase VIII accounting contract

## Observed and identified cost

- Level 1 keeps the two Phase VI host message intervals. The intervals do
  not measure raw DMA service.
- Level 2 counts identified extra remote actions between recurrent compute
  boundaries. It excludes observed common GPU work for the request.
- Level 3 keeps the Phase VII position rule. It joins pure Verify end,
  pure Draft start and end, and the next pure Verify start. It subtracts
  overlapping common GPU work. It does not impute missing or mixed edges.
  The legacy field is `remote_only_noncommon_gap_ceiling_ms`.
  Cycle coverage uses the count of scheduler-visible candidate-bearing
  Verify frames minus one per request. This denominator includes mixed
  frames that the numerator does not use. Report the Engine's committed
  round counter separately. Do not subtract one from that counter to
  define coverage. The counter and scheduler-frame count can differ.
- Level 4 records the union of the Level 3 intervals and observable added
  boundaries. Add initial preparation and external markers only outside
  already counted intervals. Subtract observed common GPU work. Report
  identified remote-only work separately from the larger observed bounds.
- Level 5 needs a controlled intervention. An end-to-end gap or an
  observed queue interval alone does not establish a separation effect.

The blue curve measures exposed initial KV dependency. An extended KV
view also records linked descriptor delivery and receiver resume.
The READ service receipt is a separate backend statistic.
The extra resume interval can contain worker queueing.

The red curve measures a gross remote transition. It is not a net
latency penalty or a measurement of transport throughput.
The matched transition difference uses the same request and physical
batch shapes. It can contain different queueing and resume behavior.
Use the two directional boundary columns for Verify-to-Draft and
Draft-to-Verify. They sum to the legacy recurrent boundary on a
qualified request. They do not give the direction of a DMA operation.
Remote-only protocol operations have a stronger source-level basis.
Neither quantity is a causal estimate of the whole serving gap.

The Phase VIII request CSV uses one wide row per pair. It retains
`remote_only_noncommon_gap_ceiling_ms` and its generation share. It also
retains `kv_backend_ms` and `narrow_messages_ms` as aliases. The new
coverage denominator uses scheduler frames, not the old relative round
index. Matched raw gaps are not aliases for matched non-compute gaps.

Compute time belongs to the request only when the trace supplies a link.
Other-request GPU activity during blocking remains a separate category.
Normal Draft initialization remains common algorithm work.
Its remote communication and packing can be extra work.
Tag a dedicated operation before assigning its physical GPU time.

The mapped-host capture can mark the extra write to an exportable Target
feature buffer. The peer-control capture can mark the staged feature and
control tensors together. An actor-side copy tag is a source association.
It identifies a peer endpoint only if the activity record resolves both
physical devices. A sender-event wait is an observed interval, not an
additional cost by itself. It can cover normal Target work.

Use temporal interval unions. Do not add raw device time to a host
blocking interval that already covers it. A missing endpoint or marker
means unmeasured, not zero. Preserve Level 3 even when Level 4 is available.

## Comparison and qualification

Use the same GPU set, arrival schedule, and prompt bank for both arms.
Use separate records for exact output and matching batch shape.
Keep all unmatched positions and output differences in the receipt.
Apply the existing 5% observer and drift gates. Require full output
equality, complete lifecycle links, and no unexplained record loss.
Require median closure error at most 2% and p95 at most 5%.
An accounting identity can close with a residual. Report that residual.

Use the same qualified request set for numerator and denominator.
Use means for the main blue and red comparison.
Report median, p95, p99, and document-bootstrap 95% intervals.
Separate bootstrap uncertainty from independent server-start variation.
For latency-gap attribution, use sums on the same paired request set.
Report signed differences on all pairs. Restrict per-request gap ratios
to positive denominators. Do not cap ratios at 100%.
Compare per-token contributions only if both arms return the same
number of tokens and have at least two output tokens. Normalize by the
number of intervals between tokens. Use only the KV part inside the
generation window when subtracting KV from a generation-only account.

## Selection before confirmation

The discovery crossover must have at least eight distinct documents.
It must use a qualified physical comparison and a sustainable offered
rate. Prefer observations with common physical shapes.
Rank by the mean Level 3 to mean KV ratio. Record the absolute mean
and generation share with the ratio. Do not rank diagnostic captures.
If no condition meets the gate, report no qualified discovery winner.
Do not replace it with a lower-quality maximum.

The confirmation uses separate source documents and an independent
server start. The sustained QPS 6.4 LongBench reference is fixed before
discovery. Keep ordinary serving and batch-invariant profiling separate.
