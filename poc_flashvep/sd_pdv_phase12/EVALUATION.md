# Phase XII evaluation contract

## Physical tests

- Fix Qwen3-8B and the Phase XI drafter snapshots. Use BF16, Native V2 graphs,
  chunked Prefill, and APC off. Fix the admission budget at 8192 per worker.
- Give Draft and Verify separate request state, KV storage, mutable graph buffers,
  and workspace. Reject a stage pair if the sum of its scheduled query counts
  exceeds 8192. The two runners only initialize the offline fixtures.
- Randomize the order of standalone Draft, standalone Verify, serial D→V,
  serial V→D, and both concurrent submission orders. Run the start gate outside
  the measured window. Count a pair only when CPU submission finishes before
  the gate opens. Compare with both the standalone sum and measured serial work.
- Hash every proposed draft token. Hash every committed Verify token and the
  rejection and commit counts. Exclude the uninitialized sampler storage after
  each request's valid prefix. This storage does not reach the request state.
- Pair CUPTI launch IDs with GPU kernel records. Form a time union for each
  role. Intersect the unions on the same physical device and distinct streams.
  Do not use CUDA events, NVTX ranges, or simultaneous CPU dispatch alone as
  proof of physical overlap.
- Require complete CUPTI role attribution, no invalid or lost records, at least
  eight complete timing blocks, and exact stage outputs. Allow at most 5% observer
  change and 5% clean median drift for the compared modes. Report a timing point
  with deficient physical evidence separately.
- Block bootstrap the timed repetitions for replay intervals. These intervals do
  not represent independent documents or restarts. Compare priority and GPU
  restarts separately. Do not pool the batch-invariant and throughput modes.
- Collect GPM statistics over continuous isolated stage replay. The counters
  describe device windows, not individual kernels. Include host gaps in their
  denominator. Use Nsight Systems for launch metadata when available.

## Native reference and promotion

Native observation uses matching Clean/Profile/Clean cohorts. Require full prompt
and output matches, all requests complete, and at most 5% observer change and
clean-to-clean drift on TTFT p95, TPOT p95, E2E p95, and token throughput.
Keep diagnostic shape counts labeled. A captured Native batch with at least
`nD + nV` full Verify requests is a necessary condition for splitting that batch.
It does not measure independent ready queues or forecast SLO-goodput.

G1 requires a measured reduction of at least 10% against both serial references,
actual kernel overlap, exact output, and evidence that the shape occurs often
enough in serving to matter. Check any apparent winner in an independent start.
The 10% threshold is a promotion rule. It is not a claim that smaller effects
are zero. Changes within 2% count as practical ties on the plots.

Only start B1–B5 online evaluation after G1 and G2. Compare both arms on identical
model snapshots, K, GPU count, P:DV allocation, admission budget, prompts, arrivals,
and GPU graph mode. An exact frozen-stage replay does not satisfy the online gate.
Online validation needs independent same-TP Target AR, rollback, EOS, cancel,
block reuse, and repeated CUDA graphs under concurrent requests.

Use TTFT ≤2 s, TPOT ≤10 ms/token, positive delivery gap p95 ≤100 ms, and E2E ≤5 s
plus 33 ms per allowed output token. The mixed workload uses the registered 5 s
TTFT limit. Score normally completed requests only. Require 90% joint attainment
and the Phase XI stability gate. Score conventional SLOs separately. Do not call a
short Native-only run a sustainable capacity measurement.
