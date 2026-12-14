# Evaluation contract

Each serving test reserves exactly two H100 GPUs. The target is Qwen3-8B. The retained checkpoint revisions are DFlash K15 and EAGLE3 K5. Use BF16, CUDA Graphs, chunked prefill, and 8192 batch tokens. Disable APC except in the explicit prefix reuse control.

## Evidence categories

- **Serving:** Measure open-loop requests. Label developmental screens and sustained held-out runs separately.
- **Physical accounting:** Read transfer bytes and layout from NIXL. Use CUDA event timings only inside bounded observations. Qualify the observer against two clean runs. The absolute observer delta and clean drift must each stay within 5% for TTFT p95, TPOT p95, E2E p95, and token throughput. Compare complete outputs.
- **Diagnostics:** Label any window that fails the observer contract. Label representation replay and KV shadow replay separately. Do not use these times as an online speedup.
- **Structural accounting:** Calculate bounds from a byte count, shape, or observed work. Do not infer system or user latency from the bound.

Use a 2 s TTFT limit and a 10 ms/token TPOT limit. Use a 100 ms limit for each request's p95 positive delivery gap. The E2E deadline is 5 s plus 33 ms per allowed output token. A request must complete normally and satisfy all four limits. An undefined metric does not count as a pass. Require 90% joint attainment.

The conventional reference uses 5 s, 33 ms/token, and 150 ms. It keeps the same E2E deadline. Divide requests that meet every configured limit by the time from first scheduled arrival to drain. Score backlog stability on the middle 20–85% of arrivals. Require at least 93% of the scheduled request rate and queue growth no larger than the greater of 0.10 req/s and 5% of the scheduled rate. Report the maximum tested feasible load. Do not interpolate an untested limit.

## Held-out protection

Freeze the workload, QPS grid, both independent starts, candidate, strongest available control, metrics, and request hashes before launch. Use the separate document bank at `inputs/i16k128.phase13hold.json`. The prefill-heavy output is fixed at 128 tokens. The warmup uses separate documents. The sustained test repeats measured documents to cover at least 180 seconds per point. Use source documents as clusters for paired bootstrap intervals. Report both starts separately.

Rotate identical H100 pairs between the two starts. Use the same prompt order and constant arrival schedule across arms. Keep the prefill state gate separate from the clean cohort label. A candidate with an unresolved Draft KV mismatch remains diagnostic, even if it completes every measured request.

Report the frozen 5% safeguard separately from SLO feasibility. For each matched start and baseline, check TTFT, TPOT, and E2E p95 for increases. Check committed-token throughput for a decrease. Do not use the average across starts to hide a violation.
