# Online architecture controls and correctness

The measured two-GPU architectures use the same physical devices and independent streaming client. The four-GPU sweep uses those devices plus GPU4 and GPU7. DP4 runs four model replicas. The native PD controls use two producers and two consumers, three producers and one consumer, or one producer and three consumers. The fixed hybrid keeps one packed PD pair and two aggregated workers live. It dispatches 25%, 50% or 75% of new requests through that pair, with least-outstanding routing within the available pool.

The static sweep keeps a shared arrival trace for each workload. The long and short cases respectively offer 3.70 and 11.824 req/s. The mixed-length case offers 5.912 req/s. Target cache page counts are matched within each model and actual target scheduling cap, parameter and draft cache allocation are recorded per worker. The independently tuned PD control runs a smaller producer width where it helped. The architecture pairs that assess same-checkpoint crossover are reported separately. [Same-drafter experiment](sd_specific_architecture_crossover.md), [Resource and SLO contract](speculation_aware_elastic_poc_spec.md)

## Fixed four-GPU placement

All 60 cohorts in the placement sweep finished across the three workloads, five decoder settings and four layouts. The table selects the lowest E2E p95 PD allocation for each decoder among those passing the 95% absolute decode gate. The full ledgers preserve the individual limits and unsuccessful SLO outcomes. Independent workers use least-outstanding routing within each role.

| 16K/128, 3.70 req/s, N128 | DP4 E2E p95 (s) | DP4 decode pass | Best qualifying PD | PD E2E p95 (s) | PD decode pass | DP4 / PD joint goodput (req/s) |
|---|---:|---:|---|---:|---:|---:|
| AR | 3.971 | 128 | 2P2D | 2.692 | 128 | 3.401 / 3.496 |
| EAGLE3 K1 | 2.242 | 122 | 3P1D | 1.755 | 125 | 3.359 / 3.429 |
| EAGLE3 K3 | 2.066 | 124 | 2P2D | 2.678 | 128 | 3.414 / 3.512 |
| EAGLE3 K5 | 2.071 | 124 | 2P2D | 2.755 | 125 | 3.402 / 3.426 |
| DFlash K15 | 2.033 | 124 | 2P2D | 2.444 | 128 | 3.415 / 3.473 |

With EAGLE3 K1, 3P1D beats DP4 on E2E while passing the absolute gate. At K3, 3P1D is still faster in bare E2E at 1.702 s and its decode attainment drops to 111/128. Its positive gap p99 is 27.96 ms versus 11.96 ms for 2P2D. This is a change in the SLO-feasible ranking. 2P2D still leads K3 joint goodput. At K3 DP4's E2E advantage against 2P2D is 22.8%, alongside a 21.3% higher TPOT p95 and 6.5% higher positive gap p99. Across the PD allocations, producer and decoder balance affects the usefulness of the same speculative configuration.

At 4K/256 all five same-decoder comparisons prefer 2P2D on E2E. At K3 the E2E p95 is 1.065 s with 128/128 decode attainment, versus 1.362 s and 123/128 for DP4. DFlash 2P2D has the lowest TPOT p95, 2.923 ms, and E2E p95 of 1.093 s. The mixed trace stresses producer capacity. DP4 K3 records 4.907 s E2E p95 and 5.009 req/s joint goodput, against 8.890 s and 2.057 req/s for K3 2P2D. 1P3D overloads its single producer and records much longer request tails. The fixed-cohort results retain these queueing conditions in the measured latency and goodput.

## Resident static hybrid on four GPUs

The 50% PD share is the fastest of the three tested hybrid shares for all six workload and drafter combinations. At 16K/128 it reaches 2.317 s E2E p95 and 3.455 req/s joint goodput with EAGLE3, and 2.243 s and 3.464 req/s with DFlash. Both pass 126/128 decode requests. At 4K/256 the corresponding E2E values are 1.283 and 1.131 s with 125/128 decode passes. The fastest qualifying four-GPU architecture in these cells remains DP4 for long and mixed EAGLE3 K3 or DFlash, and 2P2D for short. The 50% hybrid cannot borrow capacity from its reserved slice when the route is mismatched to the workload. It is the fixed hybrid reference for the continuous fixed-width suite.

Fixed routing selection itself measures median 39–51 µs and p95 49–71 µs across 18 measured hybrid cohorts. That CPU timing measures the dispatch decision before the native request call. The online metrics include the independent queues and real handoffs. [Transition costs](sd_architecture_switching_cost.md)

## Uninterrupted fixed-width four-GPU runs

The fixed-width extension compares four actual placements over each complete trace. The table reports clean client measurements. Controlled EAGLE3 K3 uses 8K/128 at 8.60 offered req/s and realizes 8.942 req/s. The natural case uses the original ordered ShareGPT turns at 8.00 offered req/s. There are no engine resets at the 30-second controlled yield boundaries or within the natural replay.

| EAGLE3 K3 trace | Placement | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Output tok/s | Decode passes | Joint goodput (req/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Controlled, N1,071 | DP4 | 1.752 | 4.454 | 13.269 | 2.186 | 1,138 | 1,062 | 8.813 |
| Controlled, N1,071 | DP4 C256 | 1.035 | 5.877 | 20.408 | 1.660 | 1,136 | 1,062 | 8.801 |
| Controlled, N1,071 | 2P2D | 6.550 | 3.505 | 16.980 | 6.834 | 1,083 | 1,068 | 7.061 |
| Controlled, N1,071 | 3P1D | 0.575 | 4.278 | 19.292 | 1.043 | 1,139 | 1,067 | 8.866 |
| Controlled, N1,071 | Hybrid 50% | 5.969 | 4.362 | 17.017 | 6.285 | 1,086 | 1,065 | 7.787 |
| Natural, N704 | DP4 | 0.135 | 3.359 | 8.217 | 1.743 | 3,325 | 704 | 7.974 |
| Natural, N704 | DP4 C256 | 0.094 | 3.363 | 9.437 | 1.740 | 3,332 | 704 | 7.995 |
| Natural, N704 | 2P2D | 0.131 | 3.348 | 8.445 | 1.746 | 3,326 | 704 | 7.982 |
| Natural, N704 | 3P1D | 0.124 | 3.738 | 9.596 | 1.954 | 3,322 | 689 | 7.808 |
| Natural, N704 | Hybrid 50% | 0.134 | 3.328 | 8.390 | 1.739 | 3,322 | 704 | 7.990 |

All four controlled 30-second spans select 3P1D on eligible E2E, including both higher-yield and lower-yield spans. Across the full trace it has 52.3% lower E2E p95 than DP4 and a 45.4% higher positive gap p99. It also misses the relative TPOT and gap margins against 2P2D. A strong stage allocation makes a major difference to the EAGLE3 comparison. In the natural replay the full 60-second sample favors the fixed hybrid by 7 ms against 2P2D. The two 30-second windows favor hybrid and DP4 in sequence, with advantages against 2P2D of 1.2% and 1.2%. These rank changes are below promotion margins. [Four-GPU window comparison](../speculation_aware_elastic_serving/results/figures/17_four_gpu_fixed_k_timeline.png)

The EAGLE3 controlled producer queue is 2.119–2.179 s across 2P2D workers and 0.684–2.711 ms across 3P1D producers, measured as the per-worker engine mean. The single 3P1D decoder's mean decode phase is 393 ms. The two 2P2D decoders report 342–345 ms. The shifted bottleneck is consistent with the independently measured 8K EAGLE3 producer service of 4.356 req/s per GPU and the higher realized cohort offer. These stage means supplement the clean request-level results without subtracting unrelated p95 tails. [Producer service measurements](sd_pure_prefill_opportunity.md#independent-phase-cost)

The additional stock C256 comparison lowers controlled DP4 E2E p95 to 1.660 s and leaves the 3P1D E2E lead in every 30-second span. Relative to C256, 3P1D has 37.1% lower full-trace E2E p95, lower TPOT and positive-gap tails, and 8.866 versus 8.801 joint req/s. Phase-aware DP4 and 2P2D still give tighter relative decode references on this workload. The natural C256 arm lowers TTFT and has nearly the same E2E as the fixed hybrid. All these are stationary placement or scheduling controls.

| DFlash K15 trace | Placement | TTFT p95 (s) | TPOT p95 (ms) | Positive gap p99 (ms) | E2E p95 (s) | Output tok/s | Decode passes | Joint goodput (req/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Controlled, N437 | DP4 | 1.419 | 5.560 | 13.953 | 1.944 | 463 | 433 | 3.586 |
| Controlled, N437 | 2P2D | 4.507 | 4.559 | 13.591 | 4.827 | 463 | 436 | 3.599 |
| Controlled, N437 | 3P1D | 1.106 | 5.485 | 28.070 | 1.636 | 463 | 421 | 3.485 |
| Controlled, N437 | Hybrid 50% | 4.206 | 5.199 | 13.804 | 4.558 | 463 | 434 | 3.595 |
| Natural, N704 | DP4 | 0.143 | 3.258 | 8.873 | 1.565 | 3,326 | 695 | 7.918 |
| Natural, N704 | 2P2D | 0.131 | 3.385 | 9.307 | 1.624 | 3,329 | 696 | 7.896 |
| Natural, N704 | 3P1D | 0.145 | 5.303 | 17.961 | 2.551 | 3,323 | 660 | 7.487 |
| Natural, N704 | Hybrid 50% | 0.140 | 3.357 | 9.214 | 1.583 | 3,329 | 701 | 7.955 |

The DFlash 16K/128 controlled run holds Qwen3-8B, the same 16-token block, prompt shape and Poisson arrivals fixed across all four arms at 3.70 offered req/s. At 30-second resolution, the eligible E2E winner alternates DP4, 3P1D, DP4, 3P1D. At 60 seconds 3P1D wins eligible E2E in both blocks. Its natural 8.0 req/s arm misses the full-trace absolute decode requirement. DP4 leads natural E2E in both complete 30-second windows and the complete 60-second window. The fixed hybrid has the highest whole-trace natural joint goodput at 7.955 req/s. [Controlled crossover measurements](sd_fixed_k_temporal_motivation.md#fixed-dflash-on-four-gpus)

## Output continuity in the fixed-width traces

Exact full-sequence equality is limited in the long ordered ShareGPT generations. In the matched DP2 and 1P1D ledgers, EAGLE3 K3 agrees for 148/704 requests and DFlash K15 for 145/704. The controlled fixed-length traces agree on 770/1,071 requests for EAGLE3 and 321/437 for DFlash. A separate DFlash K15 PD restart under the same original ShareGPT trace, cache geometry and runtime produces 242/704 exact matches, with median first difference at output index 169.5 among mismatches. This A/A evidence establishes substantial native sequence variability and leaves a need to characterize the first divergences and task quality.

The clean sides of the 16K/128 geometry bracket test within-engine repeatability. Native AR DP2 agrees on 60/64 sequences, EAGLE3 K3 DP2 on 54/64, and EAGLE3 K3 PD on 123/128. In the separate 8K/128 restarts at 4.10 offered req/s, the two EAGLE3 K3 traces agree on 113/128 DP2 and 109/128 PD outputs at the same width, cache layout and scheduled arrivals. These A/A controls establish variance in the end-to-end generation contract. They leave individual cross-placement token differences unresolved. [Paired correctness ledgers and restart statistics](../speculation_aware_elastic_serving/results/summary.json)

## Separate held-out natural serving cohorts

All 30 architecture–decoder–dataset cohorts complete on the same physical GPU pair. Each dataset uses matching scheduled arrivals and the original generation cap with EOS enabled. The table gives E2E p95 in seconds and the number of requests meeting both decode limits. DP2 and 1P1D values are ordered left to right in each cell. All request-level outputs, TTFT, TPOT, delivery stalls and goodput are in the measured ledgers.

| Dataset and offer | N | EAGLE3 K3 E2E | EAGLE3 decode pass | DFlash K15 E2E | DFlash decode pass |
|---|---:|---:|---:|---:|---:|
| LongBench, 1.10 req/s | 64 | 2.118 / 2.526 | 64 / 64 | 2.452 / 2.588 | 62 / 62 |
| GovReport, 1.10 req/s | 32 | 5.919 / 4.980 | 23 / 25 | 7.224 / 5.216 | 23 / 21 |
| GSM8K, 4.00 req/s | 64 | 1.047 / 1.154 | 64 / 64 | 0.517 / 0.574 | 62 / 64 |
| HumanEval, 4.00 req/s | 32 | 0.433 / 0.361 | 32 / 32 | 0.205 / 0.258 | 32 / 32 |
| ShareGPT, 4.00 req/s | 128 | 1.645 / 1.655 | 128 / 128 | 1.464 / 1.529 | 123 / 128 |

The GovReport generation pressure leaves both architectures below 95% absolute decode attainment for each tested decoder, including AR. EAGLE3's eligible HumanEval E2E rank favors PD with a higher positive-gap p99 than DP2. DFlash favors DP2 on HumanEval. All these separate dataset cohorts expose workload and drafter dependence. The uninterrupted fixed-width traces provide the time-dependence test. [Measured held-out cohort records](../speculation_aware_elastic_serving/results/summary.json)

## Secondary MoE serving

Qwen3-30B-A3B serves 24 matched N64 cohorts on the same H200 pair with BF16 weights, an actual 8,192 target-row budget and compatible fixed EAGLE3 K1 and DFlash K7 checkpoints. All 1,536 requests complete. These widths follow the supported MoE calibration. The paired architecture comparisons hold the drafter and width fixed within each condition. The table gives DP2 and 1P1D E2E p95 in seconds, with decode pass counts in parentheses.

| MoE workload | AR DP2 / 1P1D | EAGLE3 K1 DP2 / 1P1D | DFlash K7 DP2 / 1P1D |
|---|---|---|---|
| 16K/128, 1.85 req/s | 31.959 (61) / 2.500 (64) | 23.736 (38) / 2.808 (63) | 11.622 (60) / 2.524 (34) |
| 16K/128, 1.30 req/s | 19.443 (62) / 1.882 (64) | 12.884 (43) / 2.114 (64) | 3.838 (62) / 2.182 (46) |
| 4K/256, 5.912 req/s | 8.599 (64) / 4.004 (64) | 8.810 (58) / 3.014 (49) | 8.941 (47) / 3.407 (34) |
| 4K/256, 3.00 req/s | 5.075 (64) / 3.336 (64) | 3.988 (64) / 2.456 (64) | 4.086 (56) / 2.520 (64) |

The long EAGLE3 K1 workload verifies only about 1.06 accepted-plus-seed tokens per round, and at both offers AR PD has the best eligible E2E. Under lower short-workload pressure, both SD forms improve PD E2E over AR and pass the absolute decode requirement. At 5.912 req/s those PD SD arms lose absolute decode protection. The secondary tests establish workload, model and decoder dependence across finite cohorts. Fixed-width time-series and natural switching are tested separately on the Dense target. [Model revisions and full serving records](../speculation_aware_elastic_serving/results/summary.json)

## Original-task quality

The matched held-out task runs use the original LongBench metrics and references, GSM8K answer accuracy, and HumanEval pass@1 from the official test cases in the isolated evaluator. Every arm scores all requests. Scores below use the same task units on the 0–100 scale.

| Placement and decoder | HumanEval 32 | GSM8K 64 | LongBench 64 | GovReport 32 |
|---|---:|---:|---:|---:|
| DP2 AR | 62.50 | 81.25 | 40.96 | 33.13 |
| DP2 EAGLE3 K3 | 62.50 | 81.25 | 42.30 | 33.50 |
| DP2 DFlash K15 | 62.50 | 81.25 | 41.19 | 33.34 |
| 1P1D AR | 62.50 | 82.81 | 41.45 | 33.53 |
| 1P1D EAGLE3 K3 | 62.50 | 82.81 | 41.12 | 33.78 |
| 1P1D DFlash K15 | 62.50 | 82.81 | 42.32 | 33.49 |

HumanEval pass/fail outcomes agree within each placement for the 32 tested tasks. GSM8K matches the AR aggregate accuracy for each placement, and its paired difference interval is −4.69 to +4.69 percentage points. The LongBench and GovReport paired score deltas are small and their descriptive intervals include zero. These samples characterize the observed task scores. Exact output equivalence and formal population noninferiority remain unestablished. [Paired task results and raw per-request receipts](../speculation_aware_elastic_serving/results/summary.json)

The one-H200 teacher-forced control replays the shared prefix at eight observed Agg/PD first divergences per drafter from the 16K/128 cohort. Both observed branch tokens are the top-two target logits in every sampled AR-shaped, verification-shaped and mixed-verification replay. AR-shaped top-two margins range from 0 to 0.5 for EAGLE3 and 0 to 1.0 for DFlash. Exact ties occur in three EAGLE3 and two DFlash samples. The mixed query geometry swaps the top token in two EAGLE3 samples and zero DFlash samples. The replay provides concrete shape-sensitivity evidence for some EAGLE3 divergences. The remaining cases and whole-trace output differences retain their correctness limitations. [Teacher-forced records](../speculation_aware_elastic_serving/results/summary.json)
