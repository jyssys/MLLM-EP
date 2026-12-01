# Fixed-width speculation and time-varying serving performance

The primary fixed-width tests retain the same Qwen3-8B BF16 target and drafter weights in all windows. EAGLE3 uses three proposals. DFlash uses the checkpoint's trained 16-token block and 15 proposals. The AR and EAGLE3 K1/K3 interventions in the parent discovery are controls for the service response to changing speculation. The fixed-width study evaluates the narrower question of whether variation in a resident speculator's actual efficiency provides a useful architecture decision signal.

## Ordered and controlled arrivals

The natural trace preserves the source-page and conversation-turn order of 704 original ShareGPT turns. Independent Poisson timestamps supply the arrival process. Prompts retain their original lengths, with a median of 613 and p95 of 1,802 tokens. All four long two-GPU arms allow EOS and retain a 512-output cap. Their median output length reaches that cap. The monitored DP2 retirement traces record actual EOS for 249 EAGLE3 and 248 DFlash requests. This captures naturally ordered content under a fixed generation budget. The separate fixed-shape controls test longer contexts. Post-hoc grouping is confined to measured result analysis.

The controlled tests use balanced prompt groups from an independent fixed-width PD calibration. Four scheduled 60-second epochs alternate lower and higher round yield while retaining a fixed input/output shape and offered rate in each test. The two-GPU EAGLE3 case uses 8K/128 at 4.30 req/s. The DFlash case uses 16K/128 at 1.85 req/s. Each architecture receives the same tokens and Poisson offsets for the full trace. A four-GPU placement comparison doubles the respective offered rates and shares the same request order. Neither the proposed planner inputs nor the natural trace use controlled group labels.

The full clean trace runs continuously in each placement. Queue and in-flight state at the end of an arrival window carry into later windows. Request latency distributions are assigned by scheduled arrival. Output-token throughput and joint goodput use actual deliveries and completions in the wall-clock window. An independent monitored replay uses the same arrival contract and stream path. The guard compares TTFT p95, TPOT p95, positive delivery gap p99, E2E p95 and elapsed time to the uninstrumented replay. Performance shifts over 5% or invalid retirement coverage make that observer trace diagnostic. The clean request measurements retain their own evidence status.

## Round accounting

The scheduler records valid proposals, invalid/padded proposal slots, accepted prefix length and the exact number of tokens emitted at retirement. These fields are distinct from SSE event counts. The output accounting excludes PD producer probes and checks per-request decoder output against the client ledger. Final EOS or output-limit retirement, shortened proposals and padding are retained in separate counts. The ordinary histogram and position-wise probabilities use full, nonterminal, padding-free rounds. Position `j` is eligible only if the preceding `j−1` proposals were accepted. Model generation configuration identifies the original EOS tokens. The instrumented per-dataset results measure ShareGPT, LongBench, GSM8K, HumanEval and GovReport.

### EAGLE3 at fixed K3

| Dataset | Requests | Ordinary rounds | 1 token | 2 tokens | 3 tokens | 4 tokens | Conditional positions 1 / 2 / 3 | Request yield mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| ShareGPT | 128 | 21,773 | 35.6% | 22.7% | 17.4% | 24.3% | 64.4 / 64.8 / 58.3% | 2.379 ± 0.362 |
| LongBench | 64 | 3,578 | 41.2% | 28.6% | 19.3% | 10.9% | 58.8 / 51.3 / 36.1% | 1.826 ± 0.641 |
| GSM8K | 64 | 5,830 | 27.7% | 20.7% | 19.1% | 32.5% | 72.3 / 71.4 / 63.0% | 2.563 ± 0.171 |
| HumanEval | 32 | 716 | 23.5% | 20.3% | 18.7% | 37.6% | 76.5 / 73.5 / 66.7% | 2.629 ± 0.505 |
| GovReport | 32 | 8,574 | 42.2% | 29.1% | 19.0% | 9.6% | 57.8 / 49.6 / 33.6% | 1.985 ± 0.182 |

These are actual GPU-engine retirement counts. ShareGPT's 128 terminal verification rounds contain 52 EOS and 76 output-limit events, including 73 truncated emissions. Exact per-request quantiles, denominators, graph padding and the distinct terminal distributions are preserved in the results. Counts are supported by request-level output accounting. The separate performance observer guard passes on ShareGPT and GSM8K and flags LongBench, HumanEval and GovReport timings as diagnostic.

### DFlash at fixed block size 16

| Dataset | Requests | Ordinary rounds | 1 token | 16 tokens | First proposal accepted | Request yield mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| ShareGPT | 128 | 16,075 | 29.9% | 0.75% | 70.1% | 3.338 ± 1.254 |
| LongBench | 64 | 3,557 | 44.3% | 0.00% | 55.7% | 2.007 ± 0.995 |
| GSM8K | 64 | 2,478 | 13.8% | 8.15% | 86.2% | 5.983 ± 1.146 |
| HumanEval | 32 | 301 | 13.6% | 7.97% | 86.4% | 5.958 ± 2.392 |
| GovReport | 32 | 8,536 | 44.6% | 0.00% | 55.4% | 2.054 ± 0.255 |

The full sixteen-bin distribution and all fifteen conditional probabilities are in the [result JSON](../speculation_aware_elastic_serving/results/temporal.json) and the [histogram](../speculation_aware_elastic_serving/results/figures/15_fixed_k_dataset_round_histograms.png). Late draft positions can have very few eligible prefixes. The JSON includes the exact count at each position as well as request p5/p25/p50/p75/p95 and within-request standard deviation. ShareGPT's terminal verification rounds include 48 EOS, 80 output-limit events and 107 truncated emissions. The measured per-dataset retirements have zero invalid logical proposal padding. CUDA graph padding remains a separate sampled row count. DFlash performance captures pass the guard on ShareGPT and GovReport and are diagnostic on LongBench, GSM8K and HumanEval. The retirement histograms reconcile all included requests.

Each entry below gives p5 / p25 / p50 / p75 / p95 across per-request mean yield. The result file also carries each request's complete distribution and separate histograms for EOS, output limit, truncated output, and shortened or padded proposals. Terminal classifications and truncation flags may refer to the same round.

| Dataset | EAGLE3 K3 | DFlash K15 |
|---|---|---|
| ShareGPT | 2.000 / 2.147 / 2.324 / 2.481 / 3.000 | 2.150 / 2.651 / 3.036 / 3.593 / 5.790 |
| LongBench | 1.000 / 1.333 / 1.909 / 2.108 / 2.980 | 1.000 / 1.333 / 1.787 / 2.253 / 3.975 |
| GSM8K | 2.275 / 2.433 / 2.572 / 2.679 / 2.803 | 4.386 / 5.153 / 5.965 / 6.553 / 8.138 |
| HumanEval | 1.630 / 2.442 / 2.701 / 3.003 / 3.250 | 2.032 / 4.656 / 5.812 / 7.392 / 10.521 |
| GovReport | 1.668 / 1.900 / 2.026 / 2.102 / 2.230 | 1.708 / 1.868 / 2.048 / 2.224 / 2.462 |

## Time dependence and causal comparison

Analysis aligns host-monotonic event clocks with the submitted schedule. It retains both one-second-stride rolling series and nonoverlapping 1/5/10/30/60-second samples. Each contains round yield, acceptance, engine token commits per second, active client decode spans, scheduler-side active decoder counts, retired large-pure prompt share and sampled draft and verifier-containing target durations. CUDA events are sampled every 32 iterations. A verifier-containing target interval may include mixed prefill rows. Request-level engine inter-commit gaps are distinct from GPU durations and client delivery stalls.

Lag-1 autocorrelation uses nonoverlapping windows, and level excursions are contiguous windows at least 10% above or below the median yield for that trace. A descriptive architecture rank requires at least 20 offered requests in each matching window and at least 95% absolute decode attainment. Relative promotion additionally requires at least 10% lower E2E p95, within 5% on TPOT and positive gap tails, and noninferior decode and joint attainment against the fixed PD reference. Both arrival-conditioned rankings and completion-rate rankings are available. The complete curves include unqualified windows.

The historical service control reads completions and real delivery tokens per active decode second through each decision time. The augmented control receives the same history plus the observed committed tokens per verification and sampled cost per round. It compares recent five-second cost with the selected trailing window and adjusts the decode-time estimate. A one-second reporting lag applies to engine samples before they can affect a decision. Both controls use the histories of measured static arms, so their agreement with the next window is a paired forecasting test. The retrospective best choice uses fully realized future-window data and is a ranking oracle. Architecture switches and their queueing effects require separate physical evidence.

## Independent fast and slow cohorts

Before the continuous trace replay, we served balanced 8K/128 prompt groups independently within EAGLE3 K3. At 4.30 offered req/s, the lower- and higher-yield groups have native estimated committed yield of 2.303 and 2.841 in Agg and 2.275 and 2.801 in PD. Agg p95 E2E improves from 3.304 to 2.521 s. Packed PD improves from 4.320 to 4.246 s. Both groups on both architectures pass the absolute decode gate. Both groups favor Agg on E2E. At 3.70 offered req/s the lower-yield comparison is inconclusive and the higher-yield group favors Agg. Saturated P-only throughput differs by 0.4% between the groups, 4.359 versus 4.376 req/s. The cohort result establishes that fixed-width efficiency matters to the magnitude of the architecture advantage. Its scope is two known prompt strata served with fresh queues.

## Ordered natural trace variability

In EAGLE3 K3 DP2, the 704-turn ordered trace realizes 4.054 req/s and records 126,624 verification rounds. Its observer shifts each guarded metric by under 0.9%. The uninstrumented trace reaches 1.754 s E2E p95, 134 ms TTFT p95, 3.409 ms TPOT p95, 8.342 ms positive gap p99 and 1,676 delivered output tokens/s. The absolute decode attainment is 704/704. The 5-second sampled mean draft and verifier-containing target durations are 0.891 and 5.098 ms, respectively.

| Nonoverlapping window | Yield samples | Committed tokens per round mean ± SD | Lag-1 yield autocorrelation | ±10% yield excursions at least 5 s |
|---:|---:|---:|---:|---|
| 1 s | 174 | 2.322 ± 0.224 | 0.415 | None |
| 5 s | 34 | 2.316 ± 0.134 | 0.261 | Two 5 s intervals |
| 10 s | 17 | 2.312 ± 0.124 | 0.123 | One 10 s interval |
| 30 s | 5 | 2.305 ± 0.067 | 0.050 | None |
| 60 s | 2 | 2.281 ± 0.016 | — | None |

Long-window estimates are limited by the trace duration. The per-round histogram shows substantial within-domain spread. In this ordered replay the average yield has much smaller 30- and 60-second variation.

The same EAGLE3 K3 natural trace on 1P1D records 127,338 verification rounds, and the largest guarded shift is 4.41%. The clean PD run records E2E p95 1.783 s, TTFT p95 154 ms, TPOT p95 3.389 ms, positive gap p99 8.566 ms, 1,679 delivered output tokens/s and decode attainment 696/704. Joint goodput is 3.978 req/s in PD and 4.031 in DP2. DP2 leads E2E in 14 of 17 eligible 10-second bins. PD leads the other three. All five full 30-second windows and both full 60-second windows favor DP2. No eligible window passes the required relative protection and minimum latency gain against PD in this pair.

In the natural EAGLE3 pair, the past-service and SD-augmented forecasts agree with the future E2E rank in 12/18 and 12/18 common five-second windows, and 11/15 and 10/15 ten-second windows. The 30-second counts are 1/3 and 2/3. A fixed DP2 decision hits 11/18, 12/15 and 3/3 on the same respective windows. This small longer-window sample cannot establish an incremental gain. No comparable 60-second forecasting window is available after the history and engine reporting delay. [Forecast comparison](../speculation_aware_elastic_serving/results/figures/18_fixed_k_causal_forecasts.png)

On the same ShareGPT order, DFlash DP2 records 92,069 verification rounds and a maximum observer shift of 1.62%. The nonoverlapping 1/5/10/30/60-second yield SD is 0.720/0.412/0.384/0.179/0.087. The one-second lag-1 autocorrelation is 0.457. One high-yield excursion spans 25 s in the five-second view, and the longest is 20 s at ten-second resolution. Neither the 30- nor the 60-second views have a ±10% excursion. The DFlash trace has more short-window yield variation than EAGLE3. This signal must still coincide with a protected placement advantage to justify switching.

| Ordered ShareGPT, N704 | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Output tok/s | Decode passes | Joint goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EAGLE3 K3 DP2 | 0.134 | 3.409 | 8.342 | 1.754 | 1,676 | 704 | 4.031 |
| EAGLE3 K3 1P1D | 0.154 | 3.389 | 8.566 | 1.783 | 1,679 | 696 | 3.978 |
| DFlash K15 DP2 | 0.141 | 3.304 | 9.145 | 1.559 | 1,683 | 700 | 4.016 |
| DFlash K15 1P1D | 0.153 | 3.611 | 9.974 | 1.724 | 1,678 | 699 | 4.000 |

The clean DFlash pair favors DP2 for all five 30-second and both 60-second windows. DP2 satisfies the full relative protection and 10% E2E gain screen in the first 60-second window. In the opposite direction, 1P1D leads SLO-filtered E2E in three individual 10-second windows and none meets the symmetric protected-gain screen. The difference in aggregate E2E p95 is −165 ms for DP2 minus 1P1D, with a descriptive paired moving-block 95% interval of −213 to −76 ms. The equivalent EAGLE3 difference is −29 ms, with an interval of −61 to +24 ms. All four clean arms finish all 704 requests. [DFlash time series](../speculation_aware_elastic_serving/results/figures/16_dflash_fixed_k_timeline.png), [EAGLE3 time series](../speculation_aware_elastic_serving/results/figures/16_eagle3_fixed_k_timeline.png)

In the qualifying DFlash window, E2E p95 is 1.646 s on DP2 and 1.870 s on 1P1D, a 12.0% difference. The TPOT p95 values are 3.473 and 3.979 ms, positive gaps p99 are 9.425 and 10.395 ms, and both decode and joint attainment are 239/240 and 235/240. This window rewards an existing fixed placement. The next 60 seconds give DP2 a smaller E2E advantage and 1P1D a small joint-goodput advantage. This objective dependence is visible in the underlying retained window metrics.

The DFlash 1P1D natural capture reconciles 92,849 verification rounds. Its TTFT guard is 7.34% against the first clean replay and 5.24% against the mean of the two clean replays, after checking a maximum 4.44% clean-to-clean shift. The follow-up clean arm again favors DP2 on E2E. The monitored PD timing stays DIAGNOSTIC under both guard references. DFlash consequently has no paired qualified GPU-scope causal forecast in the natural trace. Its audited token counts and both clean PD outcomes remain available.

## Deliberately ordered yield changes

EAGLE3's 1,071-request control realizes 4.471 req/s under the 4.30 offered schedule, slightly above the isolated 8K producer reference. This is a finite-cohort pressure test. No eligibility or sustained capacity conclusion uses that rate as proof of steady state. Agg retirement counts put mean committed yield at 2.290/2.797/2.274/2.803 in the four 60-second blocks. The counts reconcile the original request ledger. The Agg temporal GPU/latency observer shifts TTFT by 8.50% and E2E by 7.60%, so its measured timing series remains diagnostic. The independently executed uninstrumented latency curves are separate evidence.

The packed 1P1D observer passes the guard and records block yields of 2.256/2.739/2.258/2.706. Both clean paths finish all 1,071 requests and meet the absolute decode SLO for every request. Phase-aware Agg records 3.738 s E2E p95 and 4.457 req/s joint goodput. Packed PD records 13.350 s and 2.114 req/s as its producer queue grows. Their clean TPOT p95 is 4.450 and 3.587 ms, respectively. Agg is the eligible E2E winner in all eight 30-second windows and all four 60-second windows of the phase-aware pair. The only five-second interval satisfying the relative guard and minimum E2E gain begins at 235 seconds. It is shorter than the available observation and admission delay. No ten-, thirty- or sixty-second interval satisfies both relative decode protection and the minimum latency gain in this pair.

The DFlash K15 controlled trace uses 437 matched 16K/128 requests and realizes 1.821 req/s. The qualified DP2 observer records four 60-second yields of 2.023/2.795/1.975/2.756. The PD retirement ledger records 1.984/2.764/2.053/2.793, with its temporal GPU scopes diagnostic after a 5.83% guarded TTFT shift. Both clean arms meet the absolute decode SLO for all requests. DP2 and 1P1D record TTFT p95 of 2.155 and 8.344 s, E2E p95 of 2.718 and 8.673 s, and joint goodput of 1.817 and 1.243 req/s. DP2 leads eligible E2E in all eight 30-second and four 60-second windows. Its full-trace TPOT is higher by 33.6% and no window passes the full relative screen. The fixed-K yield intervention is substantial in both drafters and strengthens or weakens a static advantage without reversing the protected winner.

## Conventional fixed-chunk control

On the two EAGLE3 K3 traces, the ordinary fixed C256 aggregate baseline retains the same devices, effective cache, original arrivals and decoder width. On natural ShareGPT it finishes all 704 requests inside the absolute SLO, with TTFT p95 0.093 s, E2E p95 1.745 s, TPOT p95 3.441 ms, positive gap p99 9.527 ms, 1,678 output tok/s and 4.028 joint req/s. Across the two complete 60-second windows, fixed C256 leads eligible E2E in the first and phase-aware Agg leads in the second. They both use DP2. Neither provides the minimum E2E gain with full relative decode protection against 1P1D.

On the deliberately ordered trace, fixed C256 reaches 1.533 s TTFT p95, 2.117 s E2E p95 and 4.459 joint req/s, with all 1,071 requests inside the absolute SLO. It has 5.903 ms TPOT p95 and 20.410 ms positive gap p99, which fail relative protection against the clean packed PD reference. Fixed C256 leads eligible E2E in all four 60-second windows, including both lower-yield and both higher-yield epochs. The low absolute-SLO latency of this stock baseline narrows the motivation for a switching policy.

## Fixed DFlash on four GPUs

At 16K input, 128 output and 3.70 offered req/s, the 437-request trace alternates independently calibrated yield strata in 30-second blocks. The clean four-worker layout choices respond differently across these blocks. Stock vLLM's periodic logs also report accepted and drafted token deltas and a rounded mean of accepted tokens plus the seed per verification. The analysis aligns the host timestamp to the scheduled arrivals and includes only reports wholly inside a block with a one-second boundary margin. DP4 contributes eight worker reports per block and the single 3P1D decoder contributes two. The native length is weighted by the number of drafted tokens. This metric captures actual acceptance changes and is separate from the exact emitted-token counters in the two-GPU retirements.

| Block (s) | Native DP4 / 3P1D mean accepted + seed | DP4 / 3P1D decode passes | DP4 / 3P1D E2E p95 (s) | DP4 / 3P1D positive gap p99 (ms) | Eligible E2E winner |
|---|---:|---:|---:|---:|---|
| 0–30 | 1.99 / 1.97 | 109/113 / 104/113 | 2.350 / 1.661 | 14.318 / 28.401 | DP4 |
| 30–60 | 2.90 / 2.87 | 126/126 / 126/126 | 1.744 / 1.641 | 14.851 / 27.826 | 3P1D |
| 60–90 | 2.00 / 1.97 | 106/106 / 99/106 | 1.851 / 1.546 | 13.366 / 28.277 | DP4 |
| 90–120 | 2.81 / 2.81 | 92/92 / 92/92 | 1.560 / 1.465 | 13.104 / 27.922 | 3P1D |

3P1D leads unfiltered E2E in every block. The 95% decode eligibility gate reverses the order when yield is low. In the two high-yield blocks the eligible 3P1D advantage over DP4 is 5.9% and 6.1%, with positive gap p99 higher by 87% and 113%. Its relative protection against 2P2D also fails. The realized arrival rates vary as expected for one Poisson replay. The first high-yield block offers more requests than either low-yield block and still qualifies on absolute decode. This is a controlled SLO-feasibility crossover at fixed K. The measured natural four-GPU replay gives DP4 all complete 30- and 60-second E2E rankings, with the fixed hybrid leading full-trace joint goodput. [Crossover figure](../speculation_aware_elastic_serving/results/figures/19_dflash_controlled_slo_crossover.png), [Complete four-GPU serving metrics](sd_elastic_online_serving.md#uninterrupted-fixed-width-four-gpu-runs)

All 16 controlled 3P1D decode misses have at least one client delivery gap above 34 ms. None exceeds the 33 ms TPOT limit. The two high-yield blocks have faster 3P1D TPOT tails and fewer active client decode spans on average, despite the greater number of first-block high-yield arrivals. Whole-trace output is about 463 tokens/s on both DP4 and 3P1D. The change in absolute eligibility concerns the tails of request-level delivery stalls.

### Independent replay with the yield strata reversed

The independent counterbalanced replay starts with the higher-yield stratum and alternates high/low/high/low. All 437 Poisson arrival offsets, 16K/128 shapes, offered rate, frozen models, K15 and H200 device IDs are unchanged. Both layouts are restarted, and their run order is reversed. Stock native reports verify that the yield ordering indeed reverses.

| Block (s) | Native DP4 / 3P1D mean accepted + seed | DP4 / 3P1D decode passes | DP4 / 3P1D E2E p95 (s) | DP4 / 3P1D positive gap p99 (ms) |
|---|---:|---:|---:|---:|
| 0–30 | 2.85 / 2.86 | 109/113 / 112/113 | 1.794 / 1.471 | 13.874 / 28.019 |
| 30–60 | 2.01 / 2.01 | 125/126 / 122/126 | 2.649 / 1.849 | 14.354 / 29.248 |
| 60–90 | 2.81 / 2.82 | 106/106 / 105/106 | 1.480 / 1.386 | 12.558 / 27.983 |
| 90–120 | 1.97 / 1.97 | 92/92 / 90/92 | 2.044 / 1.673 | 13.197 / 28.500 |

3P1D remains eligible and has lower E2E in all four counterbalanced blocks. Its positive gap p99 remains more than twice DP4 in every block. Over the full replay, DP4 and 3P1D achieve 432/437 and 429/437 absolute decode passes and 3.576 and 3.548 joint req/s respectively. The original eligibility rank reversal does not reproduce under the reversed strata. Fixed-width yield variation alone is insufficient to determine the architecture rank in these tests.
