# Phase VI measurement contract

The base source is Phase V commit `589da794f3d0b23798087cb9f40580ab3cddd7df`.
The models and settings remain pinned. The core comparison disables APC.
TP1 observers do not replace the scheduler, proposal algorithm, or
transport. Phase VI does not modify the frozen source or request banks.

## Separate clocks and cost boundaries

- Host markers use `CLOCK_MONOTONIC` on one host. Join worker events to
  HTTP completion IDs. Join actor events by Target lane and message
  sequence. A matching batch contains the same ordered request IDs.
- NIXL READ service duration and bytes come from the backend transfer
  receipt. Exposed handoff starts when Native requests external KV.
  It ends when the decoder scheduler receives completion. This interval
  includes post, transfer, and completion handling. Decoder queueing
  before the allocation request is not KV wait.
- The Prefill HTTP call returns one internal token and a KV descriptor.
  It does not emit a user-visible token in this harness. The client
  records the first user-visible token from the generator SSE stream.
- The remote transport lower boundary counts send entry to actor enqueue
  and actor reply ready to Target receive. These intervals block the
  synchronous Target. Actor queue wait, input staging, output
  materialization, and Target packing remain separate. GPU feature
  copies and implicit device waits cannot be assigned to the two host
  message intervals without independent observations.
- Keep initial Draft preparation separate. Define the streaming interval
  as first visible token to last visible token. Keep E2E through client
  completion. Report exact committed progress and the actual number of
  rounds. Do not estimate them from acceptance alone.
- A host partition cannot prove a device execution time. Classify
  overlapping or missing intervals as unresolved. Closure includes
  residual time. Report the size of that residual independently.
  Do not promote a low closure error to proof of a complete causal DAG.
- Keep raw transfer service, physical kernel demand, and exposed
  per-request intervals in separate tables. A delay sensitivity check
  measures the injected perturbation. It is not an observed natural
  communication cost.

## Qualification

- Compare Clean/Profile/Clean with the same prompts, arrivals, GPU set,
  model revision, output policy and startup. Require complete cohorts
  and identical full output tokens. Use the Phase V 5% gate for TTFT p95,
  TPOT p95, E2E p95 and committed-token throughput.
- Require monotonic message boundaries, full ID coverage, and a
  completed-token count that matches the client stream. Pair requests
  by scheduled ordinal and verify prompt and arrival fingerprints.
  Check both E2E and TTFT closure. Median relative error must be at most
  2%. p95 must be at most 5%.
- Run the separate batch-invariant Target AR gate for changed paths.
  Record mode and sample count. Exclude failed paths from performance
  rankings. Do not call the check stochastic exactness.
- Use the existing client SLO: TTFT 5 s, TPOT 33 ms/token, per-request
  positive burst-gap p95 150 ms, and E2E at most 5 s plus 33 ms per
  allowed output token. Require normal completion and 90% attainment.
  Retain all offered requests in the denominator.

## Study order

1. Validate the observer on TP1 Agg, Native P/DV and the synchronous
   Shared Drafter. Preserve failed runs.
2. Cross fixed output length at 1K input. Cross fixed 64-token output
   from 1K to 16K input on the same original Prompt IDs. The 32K source
   uses a smaller, separate prior bank. Report its scope separately.
3. Measure the original Natural EOS pressure trace. Label it a
   reproduction. Use distinct restarts when testing replication.
4. Qualify physical captures and measure Draft kernel idle and actor
   ready queues. Keep unobserved readiness distinct from dependency
   idle. Only then expand GPU budgets and controlled K sweeps.

A single-start screen does not establish a region. Keep contrary cells
and observer failures in the published table. Mark missing arms and
pure network time as unmeasured. Study selection does not implement a
new optimizer or resume TTS-PDV.
