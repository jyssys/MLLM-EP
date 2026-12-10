# SD-PDV Phase V evaluation contract

Phase IV's request SLO and goodput denominator apply. TTFT must be at most
5 s, TPOT at most 33 ms/token, and request-level positive burst-gap p95 at
most 150 ms. E2E must be at most 5 s plus 33 ms per allowed output token.
Require normal completion. Keep every offered request in the denominator.
Require at least 90% SLO attainment before ranking a deployment as eligible.

Measure TTS-PDV neither as a baseline nor as part of this campaign. Leave its
pending checkpoint stopped. Reserve only the physical GPUs named in each
Phase V plan. Include initialization and drain in the GPU reservation ledger.

## Gates

- Use the pinned Qwen3-8B, EAGLE3 and DFlash snapshots. The Native stack is
  vLLM 0.32.0+cu129 V2, BF16, chunked prefill and CUDA graphs. Keep APC off
  for the core comparison. Record exceptions.
- Report Target TP and the actual Draft placement separately. TP2×DP2
  uses four physical GPUs. TP4 plus one remote Draft uses five. Do not
  launch uniform TP3, TP5 or TP7 for Qwen3-8B.
- Compare a new configuration with the full output IDs from batch-invariant
  Target AR at the same TP degree. Use an N16 gate first. Extend main paths
  to at least N48 interleaved requests with long outputs. Verify cancellation
  and cache ownership separately. Greedy correctness does not prove
  stochastic exactness.
- Run normal serving without batch-invariant mode. Keep its output and
  failure receipts separate from the correctness gate.
- Use actual open-loop arrivals and an identical prompt order within each
  comparison. Distinguish a load screen from a sustained run. Use at least
  180 seconds of arrivals for sustained confirmation. Report time sections
  and queue slopes even when all requests eventually complete.
- A Clean/Profile/Clean capture requires complete and token-identical cohorts
  with no lost trace records. Use the same 5% gates for observer change and
  clean drift that Phase IV used. Track only physical kernel overlap between
  different request IDs. Host submission and ready work are not device overlap.

## Runtime contrasts

- The pinned Phase III pipeline is an implemented two-batch baseline.
  The Phase V threaded path moves Native Draft submission off the Target
  host thread. It preserves Native proposal and KV state handling.
- The TP external-Draft control uses one logical Target and one Draft.
  Only TP rank zero sends features. It broadcasts proposals to the other
  ranks. It does not claim overlap. The asynchronous variant uses bounded
  replies from the Draft to the Target scheduler. Report the measured
  status of each separately.
- The pinned StarSD repository uses a global FIFO with one client's work at
  a time. The matched FIFO shared-Draft control represents that queue
  mechanism, not a reimplementation of StarSD's adaptive tree depth.
  Merging multiple ready Target batches is a separate Phase V extension.
  Change the collection window, peer transport and single-frame copies in
  separate controls when possible.
- Reproduce Phase IV's DFlash K15 QPS 9.5 failure with 1,792 requests on
  GPUs 0–3. Reuse that trace for prespecified PD/V changes. Test general
  adjustments to Prefill on both Native P/DV and PD/V.
- Official runtime probes use the papers' compatible model and runtime
  stacks when available. They are reference evidence. Do not compare
  unrelated models or a local single-sequence demo with main online goodput.

## Selection

Use Phase IV manifests for development, fixed-trace replication and
comparisons with historical data. Identify those scopes as reused. If a
new candidate is eligible, freeze its settings before selecting a fresh
held-out subset. Require independent starts before claiming a region.
Report absent arms as unmeasured or unsupported. A correctness failure is
not a performance result. Distinguish a fixed-placement runtime gain
from a placement gain against the strongest feasible matched control.

## Independent placement confirmation

Choose the leading eligible configuration in the development cell. If
there is no eligible new configuration, choose the best measured new
configuration for a negative control. Do not change its settings after
viewing the confirmation bank outputs. Keep a separate long-output
Greedy gate for the chosen execution path.

Prefer a reproducible 15% SLO-goodput improvement. A latency-specific
win requires an eligible deployment, no more than a 5% goodput loss,
and at least a 15% reduction in TTFT p95 or TPOT p95. Neither of the
other core latency metrics can regress by more than 10%. Report large
TTFT and TPOT trade-offs separately. A one-start screen never promotes
a placement.

Keep the fresh confirmation manifests separate from the Phase IV
pressure trace. Check both source IDs and prompt fingerprints against
the prior catalog before serving. A sustained trace may repeat the
registered bank. Repetitions do not increase the unique problem count.

### Locked test cells

- The 3-GPU development decision uses DFlash K15, Natural EOS LongBench,
  6.4 req/s, N64. Compare each variant on GPUs 0–2 with the same offered
  trace. Require all requests to complete. Require an independent N48
  full-output match before using a variant in the formal comparison.
- Order passing variants by SLO eligibility, then measured SLO goodput,
  then E2E p95. If no new variant is eligible, keep the leading new arm
  as the negative control. Keep Native DP3 and both registered Native
  worker ratios in the main comparison. A legal heterogeneous-TP arm
  can enter only if it passes its matching AR gate and its development
  measurements support it.
- Use the fresh `confirm` bank at 6.4 req/s for three N128 starts with
  arrival seeds 571201, 571312 and 571423. Include 1K/512 at 14 req/s
  as a fixed-output sensitivity under the same frozen configuration.
  Score it separately from Natural EOS.
- Use the separate registered Natural EOS `pressure` bank at 6.4 req/s
  for N1280 with seed 571534. Measure the actual arrival interval and
  compare against the 180-second threshold.
- Use the Phase IV trace, seed 465491, and 9.5 req/s for the 4-GPU PD/V
  recovery test. Select the Prefill cap on the N128 prefix by eligibility,
  then goodput, then TTFT p95. After the long Greedy gate, run N1792
  with that cap. Keep the original-cap replay as a matched control.
  This scope tests recovery on a reused workload, not held-out
  generalization. Keep matched Native TP2×DP2 and, if correct, the
  Stage TP2 P/DV control at the same physical GPU budget.
