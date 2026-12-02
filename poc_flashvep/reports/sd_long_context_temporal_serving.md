# Long-context natural EOS replay

The earlier ShareGPT run covers a median input of 613 tokens and lasts about 174 s on two GPUs or 87 s on four. Its results characterize a short-context offer. Long contexts affect replica prefill time, remote-KV volume, the duration of decode residency, and the number of requests sharing a decode rank. The fixed-width rank question needs evidence in that different capacity region. [Earlier natural trace](sd_fixed_k_temporal_motivation.md)

The held-out GovReport replay keeps the published report order within its frozen split. The WildChat replay keeps historical conversation prefixes and orders eligible requests by the published completion timestamps of the withheld next replies. This preserves recorded conversational chronology at the selected source. Reported offers use separate Poisson draws, so historical completion clocks provide order rather than time of arrival.

| Frozen source-ordered pool | Requests | Input p50 | Input p95 | Generation |
|---|---:|---:|---:|---|
| WildChat expanded held-out | 3,500 | 12,588 | 30,596 | Natural EOS, 1,024-token cap |
| GovReport held-out | 3,500 | 12,285 | 23,345 | Natural EOS, 1,024-token cap |

The longer WildChat preparation audits all 14 source shard fingerprints, retains up to 15,000 eligible prompt histories, and splits by conversation hash. Its full held-out pool has 9,342 prompts from 2,186 conversations. Original prompt lengths start above 8K. A separate 256-request case uses the calibration documents or conversations for each source at 1.90 offered req/s.

The first calibration cases completed all requests but failed the absolute decode gate for many long generations. The campaign added a slower calibration arm before opening the held-out replay. When fewer than two architecture families qualify at 1.90 req/s, the best calibrated DP and PD representatives receive a 128-request replay at 0.95 req/s on the same independent source. The held-out replay selects the lower rate only if it increases the number of eligible architecture families. The alternative uses the first 1,750 source-ordered requests to retain approximately 31 minutes of offers. The clock and request cohort remain matched within every comparison.

The first seven four-GPU placements each finished 256 calibration requests per source at 1.90 offered req/s. Their absolute decode ranges are 30–230 passes for GovReport and 93–226 for WildChat. Per-request maximum delivery gaps explain almost all misses. The best decode attainment comes from 1P3D in both cohorts. On WildChat, its single prefill worker raises TTFT p95 to 14.205 s and reduces joint goodput to 0.847 req/s. DP4 C256 gives 1.172 joint req/s despite a lower 168/256 decode pass count. End-to-end leaders under an absolute 95% decode gate are undefined among these seven placements. This motivates the additional phase-aware 64-row cap at the same rate and the independent lower-rate calibration. WildChat hits the 1,024-token generation cap in 161–171 requests per arm, while GovReport hits it in two to five.

The additional DP4 phase64 arm reaches 233/256 decode passes on GovReport and 227/256 on WildChat at 1.90 offered req/s. At the lower 0.95 offered req/s, the N128 calibration seed realizes 0.813 req/s. Both DP4 phase64 and packed 1P3D reach the absolute decode gate on both sources.

| Calibration source | DP4 phase64 passes and E2E p95 | 1P3D passes and E2E p95 |
|---|---:|---:|
| WildChat | 122/128 and 5.655 s | 124/128 and 4.555 s |
| GovReport | 124/128 and 4.562 s | 126/128 and 4.280 s |

This selects both placements and the 0.95 offered req/s contract for the held-out traces. Their first 1,750 requests preserve 30.05 minutes of scheduled offers and realize about 0.971 req/s. The held-out WildChat input p50/p95 is 12,571/27,353. It contains 528 prompts at least 16K, including 30 at least 32K. GovReport p50/p95 is 12,254/22,987, with 378 prompts at least 16K and 17 at least 32K. The 1P3D placement is the fixed reference selected before seeing either held-out run.

The aligned analysis uses 1, 5, 10, 30, 60, 120 and 300 s windows. Wall-clock speculation estimates use retired verification events. Request-level winners use cohorts grouped by scheduled arrival. The eligibility denominator includes every offered request. Each window retains the previous in-flight work of its static arm. Its outcome describes that history. Claims of timing differences from the retirement observer require the paired clean run to meet the 5% guard.

## Measured natural temporal variation

The WildChat DP4 phase64 observer reconciles emitted token counts for all 1,750 client requests and records 512,822 verification rounds. The largest measurement shift from its clean replay is 3.34%. The round-weighted mean is 2.343 committed tokens. Among 30 complete 60 s windows, yield has p5/p95 of 1.998/2.899 and a standard deviation of 0.318. Relative to the median of those windows, five excursions at least 10% above or below it persist for up to 240 s. The largest pure-prefill forwards account for 78.95% of prefill rows in that replay. All 33 observed decode misses cross 34 ms at the client. The matching engine intervals for these gaps remain within 34 ms. Across all DP4 engine inter-commit intervals the maximum is 28.14 ms.

The earlier short-context ShareGPT DFlash DP2 trace had a 60 s yield standard deviation of 0.087 and no 30 or 60 s excursion beyond 10%. The current WildChat trace supplies longer contexts, a larger GPU placement, different prompts, and more observation windows. It establishes that the smoothing observed on ShareGPT does not describe all natural fixed-width serving traces. The time-varying input shape and requests that reach the 1,024-token cap also vary across the current WildChat sequence. [Earlier held-out trace](sd_fixed_k_temporal_motivation.md)

Packed 1P3D's observed replay records 514,486 verification rounds with a mean of 2.335 committed tokens. Its 60 s yield standard deviation is 0.306, with p5/p95 of 1.990/2.917. The observer changes the guarded timing metrics by at most 3.40%, and it completes 1,750 requests, compared with 1,749 in the clean replay. The timing trace is `DIAGNOSTIC` under the completion-matching guard. The exact retirement counts remain valid. The paired forecast evaluation uses the two uninstrumented ledgers and completed native reporting intervals.

## Clean WildChat replay

| Configuration | Completion | TTFT p95 | TPOT p95 | Positive gap p99 | E2E p95 | Output tok/s | Decode / joint passes | Joint req/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DP4 phase64 | 1,750/1,750 | 2.824 s | 5.051 ms | 11.755 ms | 7.023 s | 666.1 | 1,713 / 1,692 | 0.937 |
| Packed 1P3D | 1,749/1,750 | 5.001 s | 4.864 ms | 11.117 ms | 8.093 s | 666.6 | 1,682 / 1,606 | 0.889 |

Both meet the 95% absolute decode requirement. DP4 leads in aggregate E2E and joint goodput, with a 13.2% lower E2E p95 point estimate and 5.36% more joint goodput. The paired arrival-block interval for PD minus DP E2E p95 is −252 to +2,390 ms. DP4's 5.74% larger positive gap p99 crosses the strict relative protection limit. The 1P3D failure is a connection reset, included in the 1,750-request denominator. The two placements reach the output cap in 706 and 710 requests, respectively. Identical greedy sequences occur on 286 of 1,749 jointly completed requests. The median first differing index is 97 among divergent pairs, counting from zero. WildChat has no adjudicated answer quality comparison in this campaign.

At 60 s resolution, DP4 is the fastest feasible E2E placement in 16 windows and 1P3D in 11. Three windows have no eligible placement. With full relative decode and joint protection and a minimum 10% E2E reduction, 1P3D improves on the overall strongest DP4 in two separate 60 s windows. No 120 or 300 s window qualifies in either direction.

Of the measured 60 s windows, the PD minus DP E2E p95 gap has Pearson correlation 0.64 with offered input tokens/s and −0.12 with observed DP4 round yield. Its correlation with the TTFT p95 gap is 0.96. On the same 88 requests in the PD E2E upper 5%, the median paired PD minus DP change is +3.87 s to the first token and −0.12 s after it. Long-input arrival pressure and prefill-side latency explain more of the measured ranking than the raw yield signal. These are descriptive contrasts between aligned static logs and exclude live switching effects.

## Clean GovReport replay

| Configuration | Completion | TTFT p95 | TPOT p95 | Positive gap p99 | E2E p95 | Output tok/s | Decode / joint passes | Joint req/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DP4 phase64 | 1,750/1,750 | 2.306 s | 4.971 ms | 10.241 ms | 5.844 s | 658.2 | 1,730 / 1,730 | 0.957 |
| Packed 1P3D | 1,750/1,750 | 1.596 s | 4.835 ms | 10.082 ms | 5.183 s | 656.0 | 1,709 / 1,709 | 0.946 |

Both clear the absolute decode requirement. The latency advantage belongs to 1P3D on GovReport. The paired DP minus PD E2E p95 interval is +488 to +853 ms. DP4 has 21 more joint SLO successes and 1.17% more joint goodput. It meets the relative TPOT and gap bounds against 1P3D. Moving in the other direction loses 1.20 percentage points of absolute attainment, outside the strict noninferiority condition. For 60 s offered windows 1P3D leads in 23, DP4 in six, and neither qualifies in one. No 60, 120, or 300 s alternate placement meets the strict protected-gain screen.

The native accepted-plus-seed counter is 1.887 on both architectures. GovReport and WildChat differ in input shape, output length, and temporal request mix. The E2E preference changes across these natural workloads at fixed width. Those differences leave the effect of speculation independent of workload unisolated. Within the GovReport trace only 15 of 1,750 original greedy sequences match exactly across the two placements. Divergence has median index 118. There are 53 pairs with the same output length and their descriptive E2E p95 interval crosses zero. This outcome-matched subset adds a shape diagnostic to the full-cohort results.

## Constructed shifts with original EOS

The constructed replay alternates original GovReport and WildChat requests in 30 s strata at 1.90 offered req/s. It retains natural EOS and the 1,024-token generation cap, and both layouts preserve existing requests across the phase boundaries. The experiment builds the domain order. The source-ordered N1750 experiments above provide the natural-shift evidence.

| Order | Offered per layout | 1P3D E2E p95 and decode passes | DP4 phase64 E2E p95 and decode passes | Joint req/s PD / DP |
|---|---:|---:|---:|---:|
| Documents first | 220 | 5.195 s and 212/220 | 6.879 s and 211/220 | 1.743 / 1.716 |
| Conversations first | 220 | 5.678 s and 220/220 | 6.704 s and 220/220 | 1.819 / 1.798 |

Every request completes. Packed 1P3D leads the absolute-feasible E2E result in all seven qualifying phases across both orders. Both layouts miss the gate in the first forward phase. The replay adds a constructed domain-shift stress test with a fixed architecture leader.

## Generation and task-quality controls

Two separate native 1P3D restarts finish the same 64 offered GovReport requests. Their exact greedy agreement is 35/64 and the median first differing index is 344. A one-H200 BF16 teacher-forced replay examines the first differing position of eight cross-placement requests. For all eight, the two observed tokens are the top two logits under the tested native target, verification, and mixed verification shapes. The margins range from zero to 0.25, and one winner changes in the mixed verification shape. The experiment establishes sensitivity to numerical ties and batch shape in the sampled prefixes. It covers eight divergences and leaves broad sequence equivalence unqualified.

On an evenly spaced sample of 256 held-out GovReport requests, mean ROUGE-L F-measure is 0.21164 for 1P3D and 0.21097 for DP4. The paired DP minus PD mean change is −0.00067, with a 95% arrival-block bootstrap interval of −0.00251 to +0.00061. ROUGE-1 changes by +0.00058 and ROUGE-2 by +0.00001, with both intervals including zero. The observed original-reference task scores are close. A pre-registered noninferiority margin and a separate WildChat quality evaluation are absent.
