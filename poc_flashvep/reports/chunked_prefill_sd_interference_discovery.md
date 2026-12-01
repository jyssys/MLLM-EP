# Chunked-prefill and speculation interference

## Fixed-cap screening

Qwen3-8B BF16 ran on two independent H200 replicas using vLLM 0.26.0, FlashAttention 3, CUDA graphs and matched target KV capacity. Both workloads used the first 64 requests from the existing frozen trace and APC off. The tables report the resolved total target-row limit. Actual prefill rows share the limit with AR and verification rows.

Every measured arm completed all 64 offered requests. Decode requires TPOT ≤33 ms and every observed interval ≤34 ms. The goodput numerator further requires TTFT ≤5 s. The positive p99 column uses intervals between SSE deliveries that carry tokens and have a nonzero gap. It can stay below 34 ms while several individual requests miss on their maximum.

Evidence for both tables is MEASURED_ONLINE. See the [fixed-cohort figures](../chunked_prefill_sd_coexecution/results/figures/02_chunk_sweep.png) and the [goodput heatmap](../chunked_prefill_sd_coexecution/results/figures/03_goodput_heatmap.png).


### 16,384 input, 128 output, 1.85 req/s

| Actual cap | Decoder | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode SLO | Joint goodput (req/s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | AR | 4.665 | 8.195 | 10.781 | 5.702 | 64/64 | 1.640 |
| 128 | EAGLE3 | 6.948 | 5.383 | 11.879 | 7.308 | 64/64 | 0.952 |
| 128 | DFlash | 8.440 | 5.501 | 10.947 | 8.811 | 64/64 | 0.611 |
| 256 | AR | 2.313 | 12.603 | 18.866 | 3.876 | 56/64 | 1.564 |
| 256 | EAGLE3 | 2.855 | 7.660 | 17.564 | 3.521 | 60/64 | 1.688 |
| 256 | DFlash | 2.712 | 8.423 | 18.051 | 3.487 | 60/64 | 1.689 |
| 512 | AR | 2.015 | 22.184 | 34.627 | 4.212 | 26/64 | 0.741 |
| 512 | EAGLE3 | 1.849 | 11.863 | 30.317 | 2.900 | 43/64 | 1.219 |
| 512 | DFlash | 1.957 | 12.321 | 29.509 | 2.823 | 48/64 | 1.363 |
| 1,024 | AR | 1.415 | 23.722 | 46.689 | 3.762 | 17/64 | 0.479 |
| 1,024 | EAGLE3 | 1.278 | 15.551 | 49.343 | 2.977 | 33/64 | 0.952 |
| 1,024 | DFlash | 1.499 | 15.448 | 55.994 | 2.813 | 34/64 | 0.982 |
| 2,048 | AR | 1.178 | 25.457 | 81.138 | 3.889 | 18/64 | 0.509 |
| 2,048 | EAGLE3 | 1.223 | 15.890 | 84.640 | 2.948 | 33/64 | 0.952 |
| 2,048 | DFlash | 1.165 | 14.223 | 84.711 | 2.783 | 34/64 | 0.982 |
| 4,096 | AR | 1.189 | 29.122 | 151.034 | 4.370 | 20/64 | 0.566 |
| 4,096 | EAGLE3 | 1.060 | 16.061 | 156.851 | 3.033 | 33/64 | 0.953 |
| 4,096 | DFlash | 1.134 | 18.187 | 154.270 | 3.000 | 36/64 | 1.040 |
| 8,192 | AR | 1.186 | 29.545 | 278.537 | 4.400 | 20/64 | 0.566 |
| 8,192 | EAGLE3 | 1.246 | 16.392 | 292.162 | 3.062 | 34/64 | 0.982 |
| 8,192 | DFlash | 1.519 | 21.150 | 297.018 | 3.614 | 38/64 | 1.098 |

### 4,096 input, 256 output, 5.912 req/s

| Actual cap | Decoder | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode SLO | Joint goodput (req/s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | AR | 0.799 | 8.041 | 13.630 | 2.712 | 64/64 | 5.147 |
| 128 | EAGLE3 | 1.015 | 3.773 | 13.056 | 1.782 | 64/64 | 5.555 |
| 128 | DFlash | 1.366 | 3.127 | 13.256 | 1.877 | 61/64 | 5.060 |
| 256 | AR | 0.382 | 8.973 | 15.697 | 2.554 | 64/64 | 5.182 |
| 256 | EAGLE3 | 0.416 | 4.199 | 15.867 | 1.318 | 64/64 | 5.693 |
| 256 | DFlash | 0.560 | 3.606 | 16.111 | 1.199 | 61/64 | 5.531 |
| 512 | AR | 0.294 | 10.213 | 31.944 | 2.828 | 15/64 | 1.215 |
| 512 | EAGLE3 | 0.315 | 4.741 | 20.461 | 1.385 | 49/64 | 4.343 |
| 512 | DFlash | 0.317 | 4.015 | 22.564 | 1.224 | 54/64 | 4.881 |
| 1,024 | AR | 0.243 | 10.138 | 32.472 | 2.736 | 36/64 | 2.926 |
| 1,024 | EAGLE3 | 0.290 | 5.132 | 31.994 | 1.544 | 48/64 | 4.282 |
| 1,024 | DFlash | 0.253 | 4.250 | 40.002 | 1.252 | 45/64 | 4.068 |
| 2,048 | AR | 0.221 | 10.253 | 53.614 | 2.753 | 2/64 | 0.164 |
| 2,048 | EAGLE3 | 0.269 | 5.162 | 56.728 | 1.500 | 11/64 | 0.984 |
| 2,048 | DFlash | 0.248 | 4.550 | 55.791 | 1.332 | 18/64 | 1.629 |
| 4,096 | AR | 0.231 | 10.389 | 69.119 | 2.780 | 3/64 | 0.245 |
| 4,096 | EAGLE3 | 0.283 | 5.392 | 92.749 | 1.527 | 11/64 | 0.984 |
| 4,096 | DFlash | 0.242 | 4.643 | 91.762 | 1.334 | 21/64 | 1.897 |
| 8,192 | AR | 0.208 | 10.362 | 76.313 | 2.773 | 2/64 | 0.163 |
| 8,192 | EAGLE3 | 0.288 | 5.462 | 96.851 | 1.517 | 11/64 | 0.983 |
| 8,192 | DFlash | 0.201 | 4.452 | 101.748 | 1.286 | 22/64 | 2.009 |

## What the intervention isolates

With 16K/128, C8192 produced 279–297 ms positive gap p99 across the three decoders. At C128 all 64 requests met the decode SLO in every arm. EAGLE3 and DFlash reduced TPOT compared with C128 AR, yet TTFT increased to 6.948 s and 8.440 s from 4.665 s. Joint goodput fell from 1.640 to 0.952 and 0.611 req/s. Fixed short chunks spend more iterations in prefill, making additional per-iteration work visible.

With 4K/256, C256 EAGLE3 passed 64/64 and DFlash 61/64. C256 AR also passed 64/64. EAGLE3 reduced E2E p95 by 48.4% relative to that AR arm, and DFlash by 53.1%. This is a change in the fixed-cap operating region. Comparing that narrow region with tuned PD and repeated workloads requires the N128 comparisons.

In C256 DFlash, the 288.27 ms long-workload client gap coincided with a 287.67 ms gap for a second request on the same worker. The corresponding logged Triton JIT warnings end about 14 seconds earlier. This client observation leaves the exact cause open. Engine step joins and device timing give a stronger attribution than the marginal difference of cohort percentile values.

## Request-level attribution

The guarded N40 runs join scheduler outputs, target/draft CUDA events and engine commits by batch identity. At C8192 with AR, the long cohort passed the observer guard at 1.9% and joined all 2,812 logged target steps. Its largest R1 inter-commit gap was 303.00 ms. The specific target forward took 302.47 ms and shared 8,191 prefill rows with one live AR row. For R0 the 299.43 ms maximum similarly included a 298.89 ms target forward. A same-worker AR-only p99 of 10.93 ms provides the local comparison. The target forward during the mixed iteration explains the large stalls in these requests.

At C512 with EAGLE3 the long cohort passed the guard at 2.2% and joined all 2,702 target steps. R0's median target time was 5.50 ms for verification alone and 20.12 ms for mixed prefill plus verification. Median draft scopes were 0.91 and 1.45 ms. The inter-commit p99 for these classes was 10.08 and 29.78 ms. The short cohort passed the guard at 1.9% and exhibited the same difference, with R0 verification-only and mixed inter-commit p99 of 8.12 and 19.37 ms.

The long C512 trace also shows where the average-token benefit comes from. R0 committed a median of two tokens per request at each nonempty commit for both EAGLE3 and DFlash, in both verification-only and mixed batches. The median per-request acceptance was one token from three eligible proposals for EAGLE3 and one from 15 for DFlash. EAGLE3's target, draft and sampler total divided by actual commits was 3.00 ms per token for verification-only batches and 7.03 ms for mixed batches. DFlash's corresponding costs were 2.84 and 6.49 ms. The mixed costs include prefill work. This accounts for multiple delivered tokens per forward and the simultaneous increase in time between commits.

Graph selection varied with the native execution shape. All R0 verification-only forwards at C512 used full graphs. All 397 R0 mixed EAGLE3 forwards and 369 of 371 mixed DFlash forwards used piecewise graphs. At C8192, 32 of 45 R0 mixed AR forwards and 20 of 27 mixed DFlash forwards ran without graphs. The graph changes and larger scheduled prefill rows co-occur. The matched cap intervention identifies the effect of the serving configuration as a whole.

The joined traces support TRACE_ANALYSIS for these configurations. In the C512 AR profiles, some metrics shifted 8.5–10.0% from the bracketed controls, so their trace statistics are DIAGNOSTIC. The clean cap intervention and the physical paired forwards give separate evidence for how smaller prefill rounds and commit amortization affect latency.

## Controlled DFlash query ablation

The V1 DFlash runner constructs a speculative query block on non-final prefill iterations even when every sampled output of that iteration will be discarded. Its context KV projection is still required. The producer intervention was reused as a same-runtime control for aggregated execution. It preserves the context write and bypasses the query only when the native worker marks every row discardable. Eligible decode batches still execute the full trained block.

In the matched N64 long run at C128, TTFT p95 fell from 8.196 s to 6.167 s. E2E p95 fell from 8.547 s to 6.479 s, and joint goodput rose from 0.701 to 1.294 req/s. Both arms passed decode for 64/64 requests. TPOT p95 was 5.65 and 5.64 ms. The block-bootstrap interval for paired mean E2E change was −1.534 to −0.665 s. At 4K/256, E2E p95 was 1.908 and 1.905 s. The repeated startup and the causal ablation explain a material part of the long-workload penalty.

Across the intervention epoch including warmup, the two workers skipped 6,120 query passes and kept the original context writes for 783,360 target rows. Exact greedy sequence agreement with the native epoch was 52/64 on the long trace and 41/64 on the short trace. The paired task and logits checks are relevant to any performance qualification of this control.

The v0.34.0 scheduler already combines this skip with native execution. In the qualified long C512 DFlash trace, the exclusive draft scopes for mixed iterations with unfinished prefills accounted for at most 2.44% of target, draft and sampler GPU work across the full cohort. This bound removes the entire remaining draft scope in those mixed iterations. A physically legal row filter would save less because the ready decode requests still require their proposals. Queueing effects under a changed workload require a separate serving comparison.

## Current runtime execution

Both v0.34.0 probes used the original 16K/128 trace at 1.85 req/s with a resolved 128-row target cap and N32. Observer shifts were 1.34% for EAGLE3 and 1.57% for DFlash. Across two replicas, the observer recorded 2,593 EAGLE3 and 2,874 DFlash zero-proposal calls. The DFlash context-only call had a median CUDA scope of 0.143 ms on both replicas. Calls in mixed batches with a nonzero proposal budget had medians of 1.376–1.377 ms. EAGLE3's corresponding medians were 0.286–0.289 and 0.922–0.931 ms. These are per-class scopes with their native batch geometry. They verify that the public runtime actually uses its zero-query path under load.

## Why the phase-aware control benefits from speculation

The long input stays fixed at 16K and the offered rate at 1.85 req/s. The probe changes only the decoder or the controlled output length while using the same phase-aware budget. All 655,360 prompt rows in each N40 case were matched to completed target rounds. A large pure-prefill step here has more than 128 prefill rows and zero decode rows.

| Decoder and output budget | Observer | Rows in large pure-prefill steps | Share | Target steps | Max shift | Evidence |
|---|---|---:|---:|---:|---:|---|
| AR / 128 | CUDA and scheduler | 171,800 | 26.2% | 5,132 | 19.51% | DIAGNOSTIC |
| AR / 128 | Scheduler retirements | 172,056 | 26.3% | 5,132 | 4.17% | TRACE_ANALYSIS |
| AR / 64 | CUDA and scheduler | 498,056 | 76.0% | 2,610 | 4.98% | TRACE_ANALYSIS |
| EAGLE3 / 128 | CUDA and scheduler | 481,020 | 73.4% | 2,546 | 13.03% | DIAGNOSTIC |
| EAGLE3 / 128 | Scheduler retirements | 481,404 | 73.5% | 2,542 | 6.15% | DIAGNOSTIC |
| DFlash / 128 | CUDA and scheduler | 524,672 | 80.1% | 2,318 | 19.25% | DIAGNOSTIC |

Reducing AR decode demand at unchanged prompts and arrivals raised the share of prompt rows in large pure-prefill steps by 49.7 percentage points. The intervention changes the output contract for attribution. EAGLE3's full and scheduler-only captures show a matching direction with the original 128 outputs. Both EAGLE3 observers missed the 5% guard, so this part of the explanation remains conditional. Same-output EAGLE3 latency and SLO improvements were measured on separate clean cohorts.
