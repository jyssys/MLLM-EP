# SD-PDV Phase III

This campaign tests cross-request Draft/Verify overlap with one Target model
and one Target KV allocator. It preserves the pinned Phase II implementation at
`7d5c804ac68cb0eb124e9cb2aa6456f0f6da1667` and uses a separate worktree.

## Runtime contract

The Native V2 Target runner, models, greedy rejection sampler, cache allocator,
and HTTP server are unchanged. The Phase II split KV implementation allocates
the Target cache on GPU 0 and the Draft cache on GPU 1. Device ordinals here are
relative to the selected physical pair. The runtime snapshots fields used by
the Draft before the next Target step overwrites them.

The Draft uses a separate stream. A Target-side transfer stream receives the
proposals. The Target compute stream does not wait for these proposals unless
it needs the corresponding request. Each running request has at most one
unreleased proposal. The scheduler does not reschedule that request before its
event completes. Cancelled requests keep their KV blocks out of the free pool
until the Draft event completes. Prefix caching, structured outputs, and
stochastic sampling are outside this implementation contract.

Fixed scheduling alternates two cohorts. A request stays in its assigned cohort
until it finishes. Dynamic scheduling forms each batch from ready requests.
Windowed scheduling retains some ready verification work when a batch would
otherwise consume all of it. It does not split batches with fewer than four
ready verification requests.
Both policies use Native chunked prefill. Native mixed P/V batches are not a new
optimization. Verify-priority and prefill-priority policies allow up to three
priority steps before a normal Native scheduling step. The balanced policy uses
the same bound and prioritizes an aged prefill above 100 ms. The one-batch
serial control uses the same P2P implementation with overlap disabled.

The direct transport snapshots Native input tensors. The ring transport packs
inputs on the Target compute stream into a free buffer. It copies them on a
separate transfer stream. The optional Independent Draft thread waits on the
exact producer event before it launches Draft work. It isolates the pinned
Native forward context and workspace on each host thread. Native host-side
asynchronous scheduling is a separate switch. It does not prove device overlap.

## Evidence gates

- Token-by-token agreement with batch-invariant Target AR measures greedy
  correctness. It does not verify stochastic exactness.
- Clean/Profile/Clean uses the same prompts and arrival trace. Keep a capture
  only if the full-cohort observer delta and clean-to-clean drift are at most
  5% for TTFT p95, TPOT p95, E2E p95, and committed-token throughput. Also
  require identical outputs, complete cohorts, and no dropped records.
- Report pure D/V overlap on distinct physical UUIDs for disjoint request
  groups. Keep mixed P/V kernels separate. Do not infer overlap from host
  submission times.
- The phase-cost bound holds measured work fixed. It omits queueing, memory
  residency effects, batching changes, and bubble costs. It cannot predict
  capacity or qualify a placement. On two GPUs, max(Target service, Draft
  service) cannot be less than half their sum. The ideal pipeline does not
  exceed two perfectly balanced replicas under this fixed-work model.
- Keep the Phase II SLO unchanged. Compare each workload at the same physical
  GPU pair, configured K, arrival trace, offered load, and manifest.

## Entry points

- `python -m poc_flashvep.sd_pdv_phase3.serve --help`: Native HTTP profiles
  and matched online runs. Supply the pinned vLLM interpreter and lease the
  declared physical pair with the project GPU-scope helper.
- `python -m poc_flashvep.sd_pdv_phase3.overlap --help`: classify physical
  captures and calculate cross-request overlap.
- `python -m poc_flashvep.sd_pdv_phase3.headroom --help`: conditional fixed-work
  bounds from Phase II or Phase III physical profiles.

The raw root is `/home/esjung/external/sd-pdv-phase3-20261210`. Each arm stores
its launch command, model snapshot paths, assigned UUIDs, prompt manifest,
queue samples, and per-request token receipts. The lease ledger is separate
from elapsed request timing.
