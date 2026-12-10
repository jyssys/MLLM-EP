# Phase IV evaluation contract

Use the pinned Qwen3-8B Target and the two pinned speculative checkpoints.
Use H100 SXM devices and the same physical GPUs within a comparison cell.
Do not use Independent Draft results in a Phase IV region.

The primary objective is SLO goodput for the same offered trace and GPU
budget. Use the Phase III request SLO. A deployment with fewer than 90% of
offered requests meeting the SLO is below the operating threshold. A cell in
which all measured, runnable candidates are below this threshold is
SLO-infeasible only if each registered candidate has an outcome. Keep measured
goodput and raw leaders even in infeasible cells. A missing candidate does
not establish that it would fail. Compare SD families separately from the
strongest external AR control.

Use a relative 5% band for candidates with effectively similar goodput.
Keep the TTFT, TPOT, E2E, and committed-token throughput leaders separate.
Use E2E p95 as the goodput tie-breaker. Use three independent starts to
confirm a clear region. Show development leaders as screening evidence.
Retain all offered requests in the SLO denominator.
Use `slo_count` and `slo_req_s` in the serving receipts. The inherited
benchmark also emits `joint_success` and `joint_goodput_req_s` under
a different contract. Do not use those fields for a Phase IV result.

Core fixed-shape comparisons use BF16, TP1, V2, chunked prefill, and APC
off. Keep the Native algorithm, rejection sampler, and checkpoint revisions.
Record actual memory occupancy. Do not equate the same engine cache limit
with the same total cache capacity. A capacity-matched cache control and a
same-device deployment comparison answer different questions.

The previous Phase I–III cohorts are development data in this campaign.
The initial loads are screening anchors based on the previous experiments.
Do not claim that these loads are measured fractions of sustainable capacity.
Register new held-out prompts and arrival seeds before confirming a region.

Use Clean/Profile/Clean and the existing 5% gate for physical measurements.
Exclude warm-up from the capture. Require the same outputs and complete
cohorts. Check device UUIDs and dropped records. Preserve mixed and
unclassified ranges. Never label host dispatch time as GPU active time.

Do not require a two-GPU Hybrid win before testing three or four GPUs.
Before a new placement enters the performance comparison, check device
allocation, request affinity, Greedy output, KV state, and concurrent serving.
Report unknown or unsupported placements separately.
