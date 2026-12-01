# Multi-GPU chunked prefill and speculative decoding

The study records 322 completed clean online cohorts with 35,752 offered requests and 35,743 strict request completions. The analysis also retains 33 observer series, 469 matched physical configurations, seven startup or controller failures and separate task scoring. Latency distributions use completed requests, with the full offered count used for SLO attainment.

Speculation increases the number of committed tokens per mixed iteration. In the tested aggregated serving path, a long prefill chunk can still delay the next commit. At 16K input and 128 output, a qualified trace recorded a 303.00 ms AR inter-commit gap with 302.47 ms spent in the target forward of a batch containing 8,191 prefill rows. The DFlash trace recorded a 329.19 ms gap with 288.69 ms in the target and 6.05 ms in the drafter. These are within-request measurements from real H200 execution.

At 4K/256 and 5.912 offered req/s, the matched C256 DP2 EAGLE3 and DFlash cohorts reduced E2E p95 by 47.1% and 50.7% relative to AR. All 128 requests passed the absolute decode SLO in each arm. The respective positive delivery-gap p99 values were 14.978 and 15.442 ms. The stronger PD DFlash reference with a matched P budget and context-only producer yielded 12.736 ms, with E2E p95 of 1.043 s. The short-workload result supports interference amortization under the absolute SLO.

The long small-chunk result reversed the E2E gain on the original runtime. At 16K/128, C128, and 1.85 offered req/s, all three DP2 arms passed the absolute decode SLO for 128/128 requests. TTFT p95 was 4.793 s for AR, 7.171 s for EAGLE3 and 10.582 s for DFlash. Removing unused DFlash query passes from non-final prefill-only steps reduced TTFT p95 from 8.196 to 6.167 s on a separate controlled N64 restart. Context KV writes were retained and both arms passed the decode SLO for 64/64. The current vLLM release already supports this whole-step optimization. [Interference observations and ablation](chunked_prefill_sd_interference_discovery.md)

## Best observed operating point

On 16K/128 at 1.85 offered req/s, combining DFlash or EAGLE3 with an existing phase-aware prefill cap produced substantially better E2E at the absolute decode SLO than a uniformly small cap. In vLLM 0.34.0, EAGLE3 with the 8,192 pure cap and 128 mixed prefill allowance recorded 128/128 decode passes, TTFT p95 1.935 s, and E2E p95 2.474 s. The same policy with AR recorded 4.967 s and 6.011 s. The strongest packed PD DFlash control reached 3.588 s and 3.934 s. EAGLE3 in that aggregated configuration traded this E2E gain for a 28.0% higher TPOT p95 and 30.6% higher positive delivery-gap p99 than packed PD DFlash.

Three independent v0.26.0 repetitions of this EAGLE3 phase-aware cell reached 2.449–2.553 s E2E p95 with 127/128 decode passes each. Positive gap p99 stayed within a 5% increase of the same-runtime packed PD DFlash reference. TPOT p95 was still 23.8–25.8% higher. The longer cohort completed 512/512 requests with 507 decode passes, 2.691 s E2E p95 and 13.358 ms positive gap p99. It realized 1.737 req/s. Median TTFT fell by 29 ms from the first arrival quartile to the last. The phase-aware chunk cap and native adaptive verification provide strong existing references. [Online evidence and PD connector controls](chunked_prefill_sd_online_pareto.md)

Under the matched N512 packed PD DFlash control, E2E p95 was 4.186 s, TTFT p95 3.778 s, and 509/512 requests passed the absolute decode SLO. Phase-aware EAGLE3 reduced E2E p95 by 35.7% and TTFT p95 by 42.7%, with a 1.8% increase in positive gap p99 and a 30.7% increase in TPOT p95. Joint goodput was 1.718 versus 1.720 req/s. In the separate 4K/256 N512 trace, all four selected arms passed 512/512. The fastest aggregated E2E p95 was 1.263 s with C256 DFlash. The packed PD DFlash result was 1.107 s. [Long and short N512 controls](chunked_prefill_sd_online_pareto.md)

## Physical mechanism

The native mixed target forward reused work. Adding verification to a fixed prefill cost less than standalone verification in 99/105 tested full-width EAGLE3 shapes and 93/105 DFlash shapes. At a fixed total row budget, replacing prefill rows with verification increased the target and sampler time in 98/104 and 87/95 feasible shapes. Native verification outputs matched in all 6,104 paired cases for each drafter under this matched resident-KV test. The different results for adding and replacing rows explain why the physical reuse does not automatically raise prefill throughput at the serving SLO. [Matched physical measurements](speculative_verification_piggybacking.md)

## Multi-GPU result

At DP4 and 6 offered req/s on the mixed 2K–32K workload, generic least-outstanding-token routing lowered fixed-C128 E2E p95 by about one third for both drafters and restored absolute decode attainment to 122/128. Independent phase-aware EAGLE3 reached 5.308 s E2E p95 and 4.122 joint req/s with 114/128 decode passes. Independent phase-aware AR delivered the highest qualified joint goodput, 3.528 req/s with 125/128 decode passes. The worker profiles missed the 5% guard. The observed workload mix and different costs on individual replicas guide attribution, and the clean placement controls supply the serving evidence.

On the separate four-GPU 16K/128 trace at 3.70 offered req/s, independent phase-aware DP4 EAGLE3 and DFlash reached 2.029 and 2.000 s E2E p95 with 124/128 passes each. The 2P2D DFlash control reached 2.443 s with 127/128 passes and lower TPOT. Context-only 3P1D DFlash reached 1.475 s with 126/128 passes, at a positive gap p99 of 28.099 ms versus 13.703 ms on the 2P2D DFlash arm. The measured controls supplied no promotion evidence for a new cooperative path. [Multi-GPU results and source limits](multi_gpu_speculative_coexecution.md)

## Correctness

Independent native AR restarts at the same C256 and 4K/256 agreed on 87/128 and 77/128 complete greedy sequences with the first run. EAGLE3 and DFlash each agreed with that first AR run on 74/128. In the 16K/128 cohorts, changing the chunk policy at a fixed drafter yielded 89/128 exact agreements for EAGLE3 and 90/128 for DFlash. The long N512 EAGLE3 versus packed PD DFlash comparison matched 367 of the 511 jointly completed sequences.

The teacher-forced diagnosis reconstructed the common prefix at eight first disagreements for each drafter. Native AR, verification and mixed verification returned the same top-1 within each of the 16 replays. In every replay, the two originally observed tokens were in the top two, with top-two margins of 0–0.5. This supports sensitivity near a decision boundary. The replays used fresh resident KV for the common prefix and left the original online branch disagreements unresolved. [Raw replay and paired control records](../chunked_prefill_sd_coexecution/results/raw.manifest.json)

## Heldout and natural generation

The same phase-aware EAGLE3 policy served heldout natural traces on the same two H200s. The E2E columns show aggregate AR, phase-aware EAGLE3 and the fastest packed PD arm with at least 95% decode attainment for the same trace. Decode counts cover every offered request.

| Workload | Offered req/s | Phase-aware decode passes | AR E2E p95 (s) | Phase-aware E2E p95 (s) | Packed PD E2E p95 (s) |
|---|---:|---:|---:|---:|---:|
| LongBench | 1.10 | 63/64 | 3.583 | 2.127 | 2.509 |
| GovReport | 1.10 | 25/32 | 7.216 | 6.049 | 4.627 |
| GSM8K | 4.00 | 64/64 | 2.505 | 1.050 | 0.573 |
| HumanEval | 4.00 | 32/32 | 0.695 | 0.432 | 0.270 |
| ShareGPT with a 512-token cap | 4.00 | 128/128 | 2.990 | 1.620 | 1.557 |

LongBench retained an absolute-SLO E2E advantage of 15.2% against the fastest passing packed PD. GovReport exposed the workload limit with 25/32 passes and longer E2E. The heldout ShareGPT cohort allowed EOS and reached its 512-token cap in 78/128 phase-aware requests. Median output lengths were 8.5, 515, 222 and 50.5 tokens for LongBench, GovReport, GSM8K and HumanEval respectively.

Official scoring on the four supported tasks produced phase-aware minus aggregate AR differences of +0.55 LongBench points, +0.76 GovReport ROUGE-L points, 0.00 GSM8K accuracy points and 0.00 HumanEval pass@1 points. The paired bootstrap intervals were [−1.33, 2.59], [0.04, 1.53], [−4.69, 4.69] and [0.00, 0.00]. The measured point estimates support similar task quality in these samples. The study establishes no formal noninferiority margin for the wider workload. [Per-request scores and coverage](../chunked_prefill_sd_coexecution/results/raw.manifest.json)

## MoE generality screen

Qwen3-30B-A3B used its pinned EAGLE3 K1 and trained DFlash block of eight. The practical DP2 screen fixed the realized target cap at C512 with 48 GiB total allocated KV per worker. Measured effective target capacity ranged from 496,365 to 524,288 tokens across the three decoder configurations. All six N64 cohorts completed. The full secondary model grid was outside the remaining experimental window.

| Workload | Decoder | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Decode pass | Accepted proposals |
|---|---|---:|---:|---:|---:|---:|
| 16K/128 at 1.85 req/s | AR | 32.512 | 52.018 | 8.449 | 7/64 | — |
| 16K/128 at 1.85 req/s | EAGLE3 | 25.812 | 44.465 | 6.101 | 10/64 | 7.08% |
| 16K/128 at 1.85 req/s | DFlash | 17.094 | 49.781 | 4.830 | 17/64 | 13.03% |
| 4K/256 at 5.912 req/s | AR | 32.686 | 48.766 | 8.927 | 4/64 | — |
| 4K/256 at 5.912 req/s | EAGLE3 | 11.833 | 27.851 | 3.230 | 37/64 | 55.90% |
| 4K/256 at 5.912 req/s | DFlash | 14.041 | 45.945 | 3.955 | 15/64 | 14.86% |

Both native drafters lowered TPOT and E2E relative to MoE AR. Every MoE cell missed the 95% decode gate at C512. For the Dense C512 long screen, the accepted proposal rates were 36.92% for EAGLE3 and 9.00% for DFlash. The models use different trained drafters, proposal widths and effective KV capacity. The results show different measured operating points under the same workloads.

## Cross-runtime screen

SGLang 0.5.23 with SMG 1.15 served the first 32 frozen requests of each primary workload on two H200s. Each worker reported FA3, 306,896 target slots, mixed chunking and a configured 512-row chunk. The EAGLE3 arm used a compatible DCore checkpoint. The SGLang comparison controls the configured settings within that runtime. Actual scheduled target rows across the two runtimes remain unverified.

| Workload | Decoder | Instrumented completion | Decode pass | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) |
|---|---|---:|---:|---:|---:|---:|
| 16K/128 | AR | 32/32 | 27/32 | 22.971 | 29.202 | 6.183 |
| 16K/128 | EAGLE3 | 28/32 | 21/32 | 19.854 | 30.565 | 3.947 |
| 16K/128 | DFlash | 28/32 | 16/32 | 19.941 | 29.830 | 3.787 |
| 4K/256 | AR | 32/32 | 32/32 | 9.578 | 17.988 | 2.628 |
| 4K/256 | EAGLE3 | 32/32 | 28/32 | 5.867 | 19.674 | 1.663 |
| 4K/256 | DFlash | 32/32 | 32/32 | 5.119 | 20.439 | 1.471 |

For both long speculative arms the same four requests delivered 128 tokens and lacked native verification metadata. The strict harness marked them as failures. Their exclusion from the latency distribution leaves the long comparison inconclusive for verified speculation. Short DFlash reproduced the absolute-SLO TPOT and E2E improvement on the alternate runtime. Its positive gap p99 increased by 13.6%. The study established cross-runtime evidence at that operating point. [Raw requests and runtime receipts](../chunked_prefill_sd_coexecution/results/raw.manifest.json)

## Bounded EAGLE3 PD residual

On the isolated producer, EAGLE3 K3 spent 9.708 ms in its median draft scope per 8,192 rows and materialized 192 MiB of auxiliary tensors. K1 saved 0.54 ms and kept the same feature payload. The clean isolated prefill service increase was about 3.6% versus AR. The prior direct online K1 producer control moved E2E p95 by 1.48%. The evidence supports holding this direction without a new PD execution mechanism. [Producer scope and observer checks](pd_eagle3_residual_attribution.md)

## Decisions and evidence

| Track | Verdict | Required next evidence |
|---|---|---|
| A · interference | GO_INTERFERENCE_AMORTIZATION | Strict parity with optimized PD requires lower TPOT and robustness on long natural outputs. |
| B · piggybacking | NO_GO_EXISTING_OPTIMIZATION_SUFFICIENT | The native shared forward already achieves marginal reuse. A new scheduling or kernel path needs additional end-to-end headroom against that control. |
| C · cooperation | NO_GO_MULTI_GPU_INCREMENTAL | The tested worker-state differences have no measured communication-inclusive mechanism beyond independent policy and generic placement. |
| D · producer residual | HOLD_PD_RESIDUAL | The measured width intervention falls below the requested improvement gate. |

The experiments establish a workload-dependent way to combine prefill efficiency and absolute decode protection on an aggregated server. The generic phase-aware control and native speculation explain the observed gains. The incremental benefit and decode protection gates yielded no candidate for further method development.

APC-on confirmation, the extended offered-load boundary, the full secondary-model and alternate-runtime grids, and the full heldout restart matrix are NOT_RUN within the 10-hour campaign. Cooperative execution and pipeline-parallel SD are NOT_RUN after the incremental benefit gate. HBM transaction bytes are unavailable on this host under the installed performance-counter permissions. The 5% observer checks are preserved beside each trace. The rate ladder reports finite offered-load outcomes and leaves the maximum sustainable SLO capacity open.

Reproduction commands are in the [experiment README](../chunked_prefill_sd_coexecution/README.md). The [raw manifest](../chunked_prefill_sd_coexecution/results/raw.manifest.json) indexes hashed request, GPU, launch and failure records. The [figures](../chunked_prefill_sd_coexecution/results/figures) include the [verdict matrix](../chunked_prefill_sd_coexecution/results/figures/15_verdicts.png), [matched serving Pareto](../chunked_prefill_sd_coexecution/results/figures/11_ttft_stall_pareto.png), [qualified and diagnostic phase probes](../chunked_prefill_sd_coexecution/results/figures/18_phase_budget_activation.png), and [current released runtime controls](../chunked_prefill_sd_coexecution/results/figures/17_current_native_controls.png).
